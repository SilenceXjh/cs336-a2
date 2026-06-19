from __future__ import annotations

import argparse
import os
import socket
from copy import deepcopy
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim

from cs336_systems.ddp import (
    FlatGradientDistributedDataParallel,
    NaiveDistributedDataParallel,
    OverlappedDistributedDataParallel,
)
from tests.common import FIXTURES_PATH, ToyModel, ToyModelWithTiedWeights


MODEL_CLASSES = {
    "toy": ToyModel,
    "toy-tied": ToyModelWithTiedWeights,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check DDP correctness against a single-process full-batch baseline.")
    parser.add_argument("--gradient-sync-mode", choices=["individual", "flat", "overlap"], default="overlap")
    parser.add_argument("--models", nargs="+", choices=sorted(MODEL_CLASSES), default=["toy", "toy-tied"])
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--backend", choices=["gloo", "nccl"], default="nccl")
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=None)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-5)
    return parser.parse_args()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_ddp(module: torch.nn.Module, gradient_sync_mode: str) -> torch.nn.Module:
    if gradient_sync_mode == "individual":
        return NaiveDistributedDataParallel(module)
    if gradient_sync_mode == "flat":
        return FlatGradientDistributedDataParallel(module)
    if gradient_sync_mode == "overlap":
        return OverlappedDistributedDataParallel(module)
    raise ValueError(f"Unsupported gradient sync mode: {gradient_sync_mode}")


def _setup_process_group(rank: int, world_size: int, backend: str, master_addr: str, master_port: int) -> torch.device:
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    if backend == "nccl":
        if not torch.cuda.is_available():
            raise RuntimeError("NCCL correctness check requires CUDA.")
        if world_size > torch.cuda.device_count():
            raise RuntimeError(f"--world-size={world_size} requires {world_size} CUDA devices, but only {torch.cuda.device_count()} are visible.")
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device("cpu")
    dist.init_process_group(backend, rank=rank, world_size=world_size)
    return device


def _check_rank(rank: int, args: argparse.Namespace, model_name: str, master_port: int, result_queue: Any) -> None:
    device = _setup_process_group(rank, args.world_size, args.backend, args.master_addr, master_port)
    success = False
    try:
        model_class = MODEL_CLASSES[model_name]
        torch.manual_seed(rank)
        non_parallel_model = model_class().to(device)
        ddp_model = _make_ddp(deepcopy(non_parallel_model), args.gradient_sync_mode)

        all_x = torch.load(FIXTURES_PATH / "ddp_test_data.pt", map_location=device)
        all_y = torch.load(FIXTURES_PATH / "ddp_test_labels.pt", map_location=device)
        if all_x.size(0) % args.world_size != 0:
            raise RuntimeError(f"Fixture batch size {all_x.size(0)} is not divisible by world size {args.world_size}.")
        local_batch_size = all_x.size(0) // args.world_size

        loss_fn = nn.MSELoss()
        ddp_optimizer = optim.SGD(ddp_model.parameters(), lr=args.lr)
        non_parallel_optimizer = optim.SGD(non_parallel_model.parameters(), lr=args.lr)

        max_diff = 0.0
        for step in range(args.steps):
            ddp_optimizer.zero_grad()
            non_parallel_optimizer.zero_grad()

            non_parallel_loss = loss_fn(non_parallel_model(all_x), all_y)
            non_parallel_loss.backward()
            non_parallel_optimizer.step()

            offset = rank * local_batch_size
            ddp_x = all_x[offset : offset + local_batch_size]
            ddp_y = all_y[offset : offset + local_batch_size]
            ddp_loss = loss_fn(ddp_model(ddp_x), ddp_y)
            ddp_loss.backward()
            ddp_model.finish_gradient_synchronization()
            ddp_optimizer.step()

            if rank == 0:
                for baseline_param, ddp_param in zip(non_parallel_model.parameters(), ddp_model.parameters(), strict=True):
                    diff = float((baseline_param - ddp_param).abs().max().item())
                    max_diff = max(max_diff, diff)
                    if not torch.allclose(baseline_param, ddp_param, atol=args.atol, rtol=args.rtol):
                        raise AssertionError(f"{model_name} step={step} parameter mismatch max_diff={diff}")

            torch.manual_seed(42 + step)
            shuffle_idxs = torch.randperm(all_x.size(0), device=device)
            all_x = all_x[shuffle_idxs]
            all_y = all_y[shuffle_idxs]

        result_queue.put({"model": model_name, "rank": rank, "status": "ok", "max_diff": max_diff})
        success = True
    except BaseException as exc:
        result_queue.put({"model": model_name, "rank": rank, "status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        raise
    finally:
        if dist.is_available() and dist.is_initialized():
            if success:
                dist.barrier()
            dist.destroy_process_group()


def _run_one_model(args: argparse.Namespace, model_name: str, run_index: int) -> list[dict[str, Any]]:
    master_port = args.master_port + run_index if args.master_port is not None else _free_port()
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    mp.spawn(_check_rank, args=(args, model_name, master_port, result_queue), nprocs=args.world_size, join=True)
    return [result_queue.get() for _ in range(args.world_size)]


def main() -> None:
    args = parse_args()
    all_results: list[dict[str, Any]] = []
    for run_index, model_name in enumerate(args.models):
        results = _run_one_model(args, model_name, run_index)
        all_results.extend(results)
        rank0 = next(result for result in results if result["rank"] == 0)
        print(
            f"ddp_correctness model={model_name} sync={args.gradient_sync_mode} status={rank0['status']} "
            f"max_diff={rank0.get('max_diff', '-')}",
            flush=True,
        )

    failed = [result for result in all_results if result["status"] != "ok"]
    if failed:
        raise SystemExit(f"DDP correctness check failed: {failed}")


if __name__ == "__main__":
    main()
