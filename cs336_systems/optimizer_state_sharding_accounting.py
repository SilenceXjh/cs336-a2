from __future__ import annotations

import argparse
import datetime
import json
import os
import queue
import socket
import statistics
import timeit
from copy import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cs336_basics.nn_utils import cross_entropy
from cs336_systems.ddp import (
    FlatGradientDistributedDataParallel,
    NaiveDistributedDataParallel,
    OverlappedDistributedDataParallel,
)
from cs336_systems.experiment_utils import (
    MODEL_SIZES,
    build_transformer_lm,
    bytes_to_gib,
    dtype_from_name,
    initialize_cuda_context,
    make_autocast_context,
    make_lm_batch,
    parameter_count,
    resolve_model_config,
    set_torch_seed,
    synchronize,
    write_csv,
)
from cs336_systems.sharded_optimizer import ShardedOptimizer


OptimizerMode = Literal["full", "sharded"]


@dataclass(frozen=True)
class TimingSummary:
    mean_s: float
    std_s: float
    min_s: float
    max_s: float


@dataclass(frozen=True)
class AccountingConfig:
    world_size: int
    backend: str
    device: str
    gradient_sync_mode: str
    optimizer_mode: OptimizerMode
    master_addr: str
    master_port: int
    model_size: str | None
    vocab_size: int
    global_batch_size: int
    context_length: int
    d_model: int
    d_ff: int
    num_layers: int
    num_heads: int
    rope_theta: float | None
    dtype: str
    autocast: bool
    learning_rate: float
    weight_decay: float
    adamw_foreach: bool | None
    warmup_steps: int
    measurement_steps: int
    seed: int
    process_group_timeout_s: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile optimizer-state sharding memory and runtime for CS336 Assignment 2 Section 6.")
    parser.add_argument("--world-size", type=int, default=2, help="Number of ranks/GPUs. The assignment setting is 2.")
    parser.add_argument("--backend", choices=["auto", "gloo", "nccl"], default="auto")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--gradient-sync-mode", choices=["individual", "flat", "overlap"], default="overlap")
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=None)
    parser.add_argument("--model-sizes", nargs="+", choices=sorted(MODEL_SIZES), default=["xl", "large", "medium"])
    parser.add_argument("--model-size", choices=sorted(MODEL_SIZES), default=None, help="Run a single model size. Overrides --model-sizes.")
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--global-batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--autocast", action="store_true", help="Keep weights in fp32 and run forward/loss under autocast using --dtype.")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--adamw-foreach", choices=["auto", "true", "false"], default="false")
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--measurement-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--process-group-timeout-s", type=int, default=300)
    parser.add_argument("--smoke-test", action="store_true", help="Use a tiny model/batch so the script can be validated quickly.")
    parser.add_argument("--output", type=Path, default=Path("results/optimizer_state_sharding_accounting/optimizer_state_sharding_accounting"))
    return parser.parse_args()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return int(sock.getsockname()[1])


def _resolve_backend(backend: str, device: str) -> str:
    if backend == "auto":
        return "nccl" if device == "cuda" else "gloo"
    if backend == "nccl" and device != "cuda":
        raise SystemExit("NCCL requires --device cuda.")
    return backend


def _adamw_foreach(value: str) -> bool | None:
    if value == "auto":
        return None
    return value == "true"


def _apply_smoke_overrides(args: argparse.Namespace) -> argparse.Namespace:
    if not args.smoke_test:
        return args
    args = copy(args)
    args.model_size = None
    args.d_model = 64
    args.d_ff = 256
    args.num_layers = 2
    args.num_heads = 4
    args.global_batch_size = args.world_size
    args.context_length = 32
    args.vocab_size = 256
    args.warmup_steps = 1
    args.measurement_steps = 1
    return args


def _args_for_model_size(args: argparse.Namespace, model_size: str | None) -> argparse.Namespace:
    model_args = copy(args)
    model_args.model_size = model_size
    return model_args


def _make_config(args: argparse.Namespace, optimizer_mode: OptimizerMode, run_index: int) -> AccountingConfig:
    args = _apply_smoke_overrides(args)
    backend = _resolve_backend(args.backend, args.device)
    if args.global_batch_size % args.world_size != 0:
        raise SystemExit("--global-batch-size must be divisible by --world-size.")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA was requested, but torch.cuda.is_available() is false.")
        if args.world_size > torch.cuda.device_count():
            raise SystemExit(f"--world-size={args.world_size} requires {args.world_size} CUDA devices, but only {torch.cuda.device_count()} are visible.")

    model_config = resolve_model_config(args)
    base_port = args.master_port if args.master_port is not None else _free_port()
    return AccountingConfig(
        world_size=args.world_size,
        backend=backend,
        device=args.device,
        gradient_sync_mode=args.gradient_sync_mode,
        optimizer_mode=optimizer_mode,
        master_addr=args.master_addr,
        master_port=base_port + run_index if args.master_port is not None else base_port,
        model_size=args.model_size,
        vocab_size=args.vocab_size,
        global_batch_size=args.global_batch_size,
        context_length=args.context_length,
        d_model=model_config["d_model"],
        d_ff=model_config["d_ff"],
        num_layers=model_config["num_layers"],
        num_heads=model_config["num_heads"],
        rope_theta=None if args.no_rope else args.rope_theta,
        dtype=args.dtype,
        autocast=args.autocast,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        adamw_foreach=_adamw_foreach(args.adamw_foreach),
        warmup_steps=args.warmup_steps,
        measurement_steps=args.measurement_steps,
        seed=args.seed,
        process_group_timeout_s=args.process_group_timeout_s,
    )


def _setup_process_group(rank: int, cfg: AccountingConfig) -> torch.device:
    os.environ["MASTER_ADDR"] = cfg.master_addr
    os.environ["MASTER_PORT"] = str(cfg.master_port)
    if cfg.device == "cuda":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device("cpu")
    dist.init_process_group(cfg.backend, rank=rank, world_size=cfg.world_size, timeout=datetime.timedelta(seconds=cfg.process_group_timeout_s))
    return device


def _wrap_ddp_model(model: torch.nn.Module, cfg: AccountingConfig) -> torch.nn.Module:
    if cfg.gradient_sync_mode == "individual":
        return NaiveDistributedDataParallel(model)
    if cfg.gradient_sync_mode == "flat":
        return FlatGradientDistributedDataParallel(model)
    if cfg.gradient_sync_mode == "overlap":
        return OverlappedDistributedDataParallel(model)
    raise ValueError(f"Unsupported gradient sync mode: {cfg.gradient_sync_mode}")


def _make_optimizer(params: Any, cfg: AccountingConfig) -> torch.optim.Optimizer:
    kwargs = {
        "lr": cfg.learning_rate,
        "weight_decay": cfg.weight_decay,
        "foreach": cfg.adamw_foreach,
    }
    if cfg.optimizer_mode == "full":
        return torch.optim.AdamW(params, **kwargs)
    if cfg.optimizer_mode == "sharded":
        return ShardedOptimizer(params, torch.optim.AdamW, **kwargs)
    raise ValueError(f"Unsupported optimizer mode: {cfg.optimizer_mode}")


def _unique_tensors(tensors: Any) -> list[torch.Tensor]:
    seen: set[int] = set()
    unique = []
    for tensor in tensors:
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        unique.append(tensor)
    return unique


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _parameter_bytes(model: torch.nn.Module) -> int:
    return sum(_tensor_bytes(param) for param in _unique_tensors(model.parameters()))


def _gradient_bytes(model: torch.nn.Module) -> int:
    grads = [param.grad for param in _unique_tensors(model.parameters()) if param.grad is not None]
    return sum(_tensor_bytes(grad) for grad in grads)


def _optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    total = 0
    for state in optimizer.state.values():
        if isinstance(state, torch.Tensor):
            total += _tensor_bytes(state)
            continue
        if not isinstance(state, dict):
            continue
        for value in state.values():
            if isinstance(value, torch.Tensor):
                total += _tensor_bytes(value)
    return total


def _owned_parameter_count(optimizer: torch.optim.Optimizer, model: torch.nn.Module) -> int:
    if isinstance(optimizer, ShardedOptimizer):
        return sum(param.numel() for param, owner in optimizer._parameter_owners if owner == optimizer.rank)
    return parameter_count(model)


def _memory_record(label: str, model: torch.nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> dict[str, Any]:
    parameter_bytes = _parameter_bytes(model)
    gradient_bytes = _gradient_bytes(model)
    optimizer_state_bytes = _optimizer_state_bytes(optimizer)

    if device.type == "cuda":
        synchronize(device)
        current_allocated = int(torch.cuda.memory_allocated(device))
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        current_reserved = int(torch.cuda.memory_reserved(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
    else:
        current_allocated = peak_allocated = current_reserved = peak_reserved = 0

    accounted_current = parameter_bytes + gradient_bytes + optimizer_state_bytes
    return {
        "label": label,
        "current_allocated_bytes": current_allocated,
        "peak_allocated_bytes": peak_allocated,
        "current_reserved_bytes": current_reserved,
        "peak_reserved_bytes": peak_reserved,
        "parameter_bytes": parameter_bytes,
        "gradient_bytes": gradient_bytes,
        "optimizer_state_bytes": optimizer_state_bytes,
        "other_current_bytes": max(current_allocated - accounted_current, 0),
        "current_allocated_gib": bytes_to_gib(current_allocated),
        "peak_allocated_gib": bytes_to_gib(peak_allocated),
        "current_reserved_gib": bytes_to_gib(current_reserved),
        "peak_reserved_gib": bytes_to_gib(peak_reserved),
        "parameter_gib": bytes_to_gib(parameter_bytes),
        "gradient_gib": bytes_to_gib(gradient_bytes),
        "optimizer_state_gib": bytes_to_gib(optimizer_state_bytes),
        "other_current_gib": bytes_to_gib(max(current_allocated - accounted_current, 0)),
    }


def _summarize(samples: list[float]) -> TimingSummary:
    return TimingSummary(
        mean_s=statistics.fmean(samples),
        std_s=statistics.stdev(samples) if len(samples) > 1 else 0.0,
        min_s=min(samples),
        max_s=max(samples),
    )


def _benchmark_rank(rank: int, cfg: AccountingConfig, device: torch.device) -> dict[str, Any]:
    local_batch_size = cfg.global_batch_size // cfg.world_size
    dtype = dtype_from_name(cfg.dtype)
    set_torch_seed(cfg.seed + rank, device)
    initialize_cuda_context(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = build_transformer_lm(
        config={
            "d_model": cfg.d_model,
            "d_ff": cfg.d_ff,
            "num_layers": cfg.num_layers,
            "num_heads": cfg.num_heads,
        },
        vocab_size=cfg.vocab_size,
        context_length=cfg.context_length,
        rope_theta=cfg.rope_theta,
        device=device,
        dtype=None if cfg.autocast else dtype,
    )
    ddp_model = _wrap_ddp_model(model, cfg)
    ddp_model.train()
    optimizer = _make_optimizer(ddp_model.parameters(), cfg)

    memory_records = [_memory_record("after_model_init", model, optimizer, device)]

    set_torch_seed(cfg.seed + 10_000 + rank, device)
    inputs, targets = make_lm_batch(
        vocab_size=cfg.vocab_size,
        batch_size=local_batch_size,
        context_length=cfg.context_length,
        device=device,
    )

    timings: dict[str, list[float]] = {name: [] for name in ("total", "forward_loss", "backward", "communication", "optimizer")}

    def run_step(record_timing: bool, record_memory: bool = False) -> None:
        optimizer.zero_grad(set_to_none=True)
        synchronize(device)
        dist.barrier()
        total_start = timeit.default_timer()

        forward_start = total_start
        with make_autocast_context(device, dtype, cfg.autocast):
            logits = ddp_model(inputs)
            loss = cross_entropy(logits, targets)
        synchronize(device)
        forward_end = timeit.default_timer()

        backward_start = forward_end
        loss.backward()
        synchronize(device)
        backward_end = timeit.default_timer()

        communication_start = backward_end
        ddp_model.finish_gradient_synchronization()
        synchronize(device)
        communication_end = timeit.default_timer()

        if record_memory:
            memory_records.append(_memory_record("before_optimizer_step", model, optimizer, device))

        optimizer_start = communication_end
        optimizer.step()
        synchronize(device)
        optimizer_end = timeit.default_timer()

        if record_memory:
            memory_records.append(_memory_record("after_optimizer_step", model, optimizer, device))

        if record_timing:
            timings["total"].append(optimizer_end - total_start)
            timings["forward_loss"].append(forward_end - forward_start)
            timings["backward"].append(backward_end - backward_start)
            timings["communication"].append(communication_end - communication_start)
            timings["optimizer"].append(optimizer_end - optimizer_start)

        del logits, loss

    run_step(record_timing=False, record_memory=True)
    for _ in range(cfg.warmup_steps):
        run_step(record_timing=False)
    for _ in range(cfg.measurement_steps):
        run_step(record_timing=True)

    return {
        "rank": rank,
        "parameter_count": parameter_count(model),
        "owned_parameter_count": _owned_parameter_count(optimizer, model),
        "memory_records": memory_records,
        "samples": timings,
        "summaries": {name: asdict(_summarize(samples)) for name, samples in timings.items()},
    }


def _per_step_max(rank_results: list[dict[str, Any]], component: str, step: int) -> float:
    return max(float(result["samples"][component][step]) for result in rank_results)


def _distributed_memory_records(rank_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = [record["label"] for record in rank_results[0]["memory_records"]]
    distributed = []
    for index, label in enumerate(labels):
        records = [rank_result["memory_records"][index] for rank_result in rank_results]
        row: dict[str, Any] = {"label": label}
        for key, value in records[0].items():
            if key == "label" or not isinstance(value, int | float):
                continue
            row[key] = max(float(record[key]) for record in records)
        distributed.append(row)
    return distributed


def _summarize_results(cfg: AccountingConfig, rank_results: list[dict[str, Any]]) -> dict[str, Any]:
    distributed_samples = {
        component: [_per_step_max(rank_results, component, step) for step in range(cfg.measurement_steps)]
        for component in ("total", "forward_loss", "backward", "communication", "optimizer")
    }
    distributed_summaries = {name: asdict(_summarize(samples)) for name, samples in distributed_samples.items()}
    total_mean = distributed_summaries["total"]["mean_s"]
    optimizer_mean = distributed_summaries["optimizer"]["mean_s"]
    return {
        "status": "ok",
        **asdict(cfg),
        "local_batch_size": cfg.global_batch_size // cfg.world_size,
        "parameter_count": int(rank_results[0]["parameter_count"]),
        "owned_parameter_count_max": max(int(result["owned_parameter_count"]) for result in rank_results),
        "owned_parameter_count_min": min(int(result["owned_parameter_count"]) for result in rank_results),
        "distributed_memory_records": _distributed_memory_records(rank_results),
        "distributed_summaries": distributed_summaries,
        "optimizer_fraction": optimizer_mean / total_mean if total_mean > 0 else 0.0,
        "rank_results": rank_results,
    }


def _is_cuda_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA out of memory" in str(exc)


def _failed_result(cfg: AccountingConfig, rank: int, exc: BaseException) -> dict[str, Any]:
    return {
        "status": "oom" if _is_cuda_oom(exc) else "error",
        **asdict(cfg),
        "local_batch_size": cfg.global_batch_size // cfg.world_size,
        "parameter_count": "",
        "owned_parameter_count_max": "",
        "owned_parameter_count_min": "",
        "distributed_memory_records": [],
        "distributed_summaries": {},
        "optimizer_fraction": "",
        "rank_results": [],
        "rank_errors": [
            {
                "rank": rank,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        ],
    }


def _worker(rank: int, cfg: AccountingConfig, result_queue: Any) -> None:
    try:
        device = _setup_process_group(rank, cfg)
        local_result = _benchmark_rank(rank, cfg, device)
        gathered: list[dict[str, Any] | None] = [None for _ in range(cfg.world_size)]
        dist.all_gather_object(gathered, local_result)
        if rank == 0:
            result = _summarize_results(cfg, [item for item in gathered if item is not None])
            _print_result(result)
            result_queue.put(result)
    except BaseException as exc:
        failed = _failed_result(cfg, rank, exc)
        print(
            f"optimizer_state_sharding_accounting failed mode={cfg.optimizer_mode} rank={rank} "
            f"status={failed['status']} error_type={type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else exc}",
            flush=True,
        )
        result_queue.put(failed)
        if cfg.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def run_accounting_mode(cfg: AccountingConfig) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    mp.spawn(_worker, args=(cfg, result_queue), nprocs=cfg.world_size, join=True)
    try:
        results = [result_queue.get(timeout=5)]
    except queue.Empty:
        results = []
    while True:
        try:
            results.append(result_queue.get_nowait())
        except queue.Empty:
            break
    if not results:
        return {
            "status": "error",
            **asdict(cfg),
            "local_batch_size": cfg.global_batch_size // cfg.world_size,
            "rank_errors": [{"rank": "", "error_type": "RuntimeError", "error": "Workers exited without producing a result."}],
        }
    ok_results = [result for result in results if result.get("status") == "ok"]
    if ok_results:
        return ok_results[0]
    status = "oom" if any(result.get("status") == "oom" for result in results) else "error"
    combined = dict(results[0])
    combined["status"] = status
    combined["rank_errors"] = [error for result in results for error in result.get("rank_errors", [])]
    return combined


def run_accounting(args: argparse.Namespace) -> list[dict[str, Any]]:
    results = []
    model_sizes: list[str | None]
    if args.smoke_test:
        model_sizes = [None]
    elif args.model_size is not None:
        model_sizes = [args.model_size]
    else:
        model_sizes = list(args.model_sizes)

    run_index = 0
    for model_size in model_sizes:
        model_args = _args_for_model_size(args, model_size)
        for optimizer_mode in ("full", "sharded"):
            cfg = _make_config(model_args, optimizer_mode=optimizer_mode, run_index=run_index)
            run_index += 1
            print(f"Running optimizer accounting mode={optimizer_mode} model_size={cfg.model_size or 'custom'}", flush=True)
            results.append(run_accounting_mode(cfg))
    return results


def _format_float(value: Any, digits: int = 3) -> str:
    if value == "" or value is None:
        return ""
    return f"{float(value):.{digits}f}"


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _memory_row(result: dict[str, Any], label: str) -> dict[str, Any] | None:
    for record in result.get("distributed_memory_records", []):
        if record.get("label") == label:
            return record
    return None


def _format_markdown(results: list[dict[str, Any]]) -> str:
    lines = ["# Optimizer State Sharding Accounting", ""]
    ok_results = [result for result in results if result.get("status") == "ok"]
    if ok_results:
        lines.extend(
            [
                "## Configuration",
                "",
                _markdown_table(
                    ["Model", "World size", "Backend", "Gradient sync", "Global batch", "Context", "Dtype", "Autocast", "AdamW foreach"],
                    [
                        [
                            str(result["model_size"] or "custom"),
                            str(result["world_size"]),
                            str(result["backend"]),
                            str(result["gradient_sync_mode"]),
                            str(result["global_batch_size"]),
                            str(result["context_length"]),
                            str(result["dtype"]),
                            str(result["autocast"]),
                            str(result["adamw_foreach"]),
                        ]
                        for result in ok_results
                        if result["optimizer_mode"] == "full"
                    ],
                ),
                "",
                "## Memory",
                "",
                _markdown_table(
                    [
                        "Mode",
                        "Model",
                        "Milestone",
                        "Peak allocated (GiB)",
                        "Current allocated (GiB)",
                        "Params (GiB)",
                        "Grads (GiB)",
                        "Optimizer state (GiB)",
                        "Other current (GiB)",
                    ],
                    [
                        [
                            str(result["optimizer_mode"]),
                            str(result["model_size"] or "custom"),
                            str(record["label"]),
                            _format_float(record["peak_allocated_gib"]),
                            _format_float(record["current_allocated_gib"]),
                            _format_float(record["parameter_gib"]),
                            _format_float(record["gradient_gib"]),
                            _format_float(record["optimizer_state_gib"]),
                            _format_float(record["other_current_gib"]),
                        ]
                        for result in ok_results
                        for record in result["distributed_memory_records"]
                    ],
                ),
                "",
                "## Runtime",
                "",
                _markdown_table(
                    ["Mode", "Model", "Total mean (ms)", "Forward+loss (ms)", "Backward (ms)", "Gradient comm (ms)", "Optimizer (ms)", "Optimizer fraction"],
                    [
                        [
                            str(result["optimizer_mode"]),
                            str(result["model_size"] or "custom"),
                            _format_float(result["distributed_summaries"]["total"]["mean_s"] * 1e3),
                            _format_float(result["distributed_summaries"]["forward_loss"]["mean_s"] * 1e3),
                            _format_float(result["distributed_summaries"]["backward"]["mean_s"] * 1e3),
                            _format_float(result["distributed_summaries"]["communication"]["mean_s"] * 1e3),
                            _format_float(result["distributed_summaries"]["optimizer"]["mean_s"] * 1e3),
                            _format_float(result["optimizer_fraction"] * 100, 2) + "%",
                        ]
                        for result in ok_results
                    ],
                ),
                "",
            ]
        )

        notes = []
        model_names = []
        for result in ok_results:
            model_name = str(result["model_size"] or "custom")
            if model_name not in model_names:
                model_names.append(model_name)
        for model_name in model_names:
            model_results = {result["optimizer_mode"]: result for result in ok_results if str(result["model_size"] or "custom") == model_name}
            if "full" not in model_results or "sharded" not in model_results:
                continue
            full_after = _memory_row(model_results["full"], "after_optimizer_step")
            sharded_after = _memory_row(model_results["sharded"], "after_optimizer_step")
            if full_after is None or sharded_after is None:
                continue
            saved_gib = float(full_after["optimizer_state_gib"]) - float(sharded_after["optimizer_state_gib"])
            total_full_ms = model_results["full"]["distributed_summaries"]["total"]["mean_s"] * 1e3
            total_sharded_ms = model_results["sharded"]["distributed_summaries"]["total"]["mean_s"] * 1e3
            notes.extend(
                [
                    (
                        f"{model_name}: after the first optimizer step, sharding reduced measured per-rank optimizer state "
                        f"from {_format_float(full_after['optimizer_state_gib'])} GiB to "
                        f"{_format_float(sharded_after['optimizer_state_gib'])} GiB, saving "
                        f"{_format_float(saved_gib)} GiB per rank."
                    ),
                    (
                        f"{model_name}: measured distributed step time changed from {_format_float(total_full_ms)} ms "
                        f"with full AdamW state to {_format_float(total_sharded_ms)} ms with sharded state."
                    ),
                ]
            )
        if notes:
            lines.extend(["## Writeup Notes", "", *notes])
            lines.extend(
                [
                    (
                        "This implementation differs from ZeRO stage 1 because it broadcasts every updated parameter "
                        "from its owning rank after the optimizer step; ZeRO stage 1 partitions optimizer states but "
                        "uses reduce-scatter/all-gather style communication to avoid this simple full-parameter broadcast pattern."
                    ),
                    "",
                ]
            )

    failed_rows = [result for result in results if result.get("status") != "ok"]
    if failed_rows:
        lines.extend(
            [
                "## Failed Runs",
                "",
                _markdown_table(
                    ["Mode", "Status", "Rank", "Error type", "Error"],
                    [
                        [
                            str(result.get("optimizer_mode", "")),
                            str(result.get("status", "")),
                            str(error.get("rank", "")),
                            str(error.get("error_type", "")),
                            str(error.get("error", "")).replace("\n", " "),
                        ]
                        for result in failed_rows
                        for error in result.get("rank_errors", [])
                    ],
                ),
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _flatten_csv_result(result: dict[str, Any]) -> list[dict[str, Any]]:
    base = {
        key: value
        for key, value in result.items()
        if key not in {"distributed_memory_records", "distributed_summaries", "rank_results", "rank_errors"}
    }
    if result.get("status") != "ok":
        return [
            {
                **base,
                "row_type": "error",
                "rank": error.get("rank", ""),
                "label": "",
                "component": "",
                "mean_s": "",
                "error_type": error.get("error_type", ""),
                "error": error.get("error", ""),
            }
            for error in result.get("rank_errors", [])
        ]

    rows: list[dict[str, Any]] = []
    for record in result["distributed_memory_records"]:
        rows.append({**base, "row_type": "memory", "rank": "", **record})
    for component, summary in result["distributed_summaries"].items():
        rows.append({**base, "row_type": "timing", "rank": "", "component": component, **summary})
    for rank_result in result["rank_results"]:
        for record in rank_result["memory_records"]:
            rows.append({**base, "row_type": "rank_memory", "rank": rank_result["rank"], **record})
        for component, summary in rank_result["summaries"].items():
            rows.append({**base, "row_type": "rank_timing", "rank": rank_result["rank"], "component": component, **summary})
    return rows


def _write_outputs(output_prefix: Path, results: list[dict[str, Any]]) -> None:
    if output_prefix.suffix.lower() in {".md", ".markdown", ".csv", ".json"}:
        output_prefix = output_prefix.with_suffix("")
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    markdown_path = output_prefix.with_suffix(".md")
    markdown_path.write_text(_format_markdown(results))
    write_csv(output_prefix.with_suffix(".csv"), [row for result in results for row in _flatten_csv_result(result)], write_empty=True)
    output_prefix.with_suffix(".json").write_text(json.dumps({"results": results}, indent=2, sort_keys=True) + "\n")
    print(f"Wrote accounting results to {markdown_path}, {output_prefix.with_suffix('.csv')}, and {output_prefix.with_suffix('.json')}", flush=True)


def _print_result(result: dict[str, Any]) -> None:
    if result.get("status") != "ok":
        error = result.get("rank_errors", [{}])[0]
        print(
            f"optimizer_accounting mode={result.get('optimizer_mode')} status={result.get('status')} "
            f"rank={error.get('rank', '-')} error_type={error.get('error_type', '-')} error={str(error.get('error', '-')).splitlines()[0]}",
            flush=True,
        )
        return

    after_step = _memory_row(result, "after_optimizer_step") or {}
    total_ms = result["distributed_summaries"]["total"]["mean_s"] * 1e3
    optimizer_ms = result["distributed_summaries"]["optimizer"]["mean_s"] * 1e3
    print(
        f"optimizer_accounting mode={result['optimizer_mode']} model={result['model_size'] or 'custom'} "
        f"peak_after_step={float(after_step.get('peak_allocated_gib', 0.0)):.3f}GiB "
        f"state_after_step={float(after_step.get('optimizer_state_gib', 0.0)):.3f}GiB "
        f"total={total_ms:.3f}ms optimizer={optimizer_ms:.3f}ms",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    results = run_accounting(args)
    if args.output:
        _write_outputs(args.output, results)


if __name__ == "__main__":
    main()
