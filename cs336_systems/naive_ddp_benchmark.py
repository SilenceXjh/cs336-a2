from __future__ import annotations

import argparse
import csv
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
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW as BasicsAdamW
from cs336_systems.ddp import (
    FlatGradientDistributedDataParallel,
    NaiveDistributedDataParallel,
    OverlappedDistributedDataParallel,
)
from cs336_systems.experiment_utils import (
    MODEL_SIZES,
    build_transformer_lm,
    dtype_from_name,
    initialize_cuda_context,
    make_autocast_context,
    make_lm_batch,
    parameter_count,
    resolve_model_config,
    set_torch_seed,
    synchronize,
)


@dataclass(frozen=True)
class TimingSummary:
    mean_s: float
    std_s: float
    min_s: float
    max_s: float


@dataclass(frozen=True)
class NaiveDDPBenchmarkConfig:
    world_size: int
    backend: str
    device: str
    gradient_sync_mode: str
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
    optimizer: str
    learning_rate: float
    warmup_steps: int
    measurement_steps: int
    seed: int
    process_group_timeout_s: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Section 5.2/5.3 DDP training.")
    parser.add_argument("--world-size", type=int, default=2, help="Number of ranks/GPUs. Section 5.2 uses 2.")
    parser.add_argument("--backend", choices=["auto", "gloo", "nccl"], default="auto")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--gradient-sync-mode",
        choices=["individual", "flat", "overlap"],
        default="individual",
        help="Use synchronous per-parameter all-reduce, a flattened all-reduce, or overlapped per-parameter all-reduce.",
    )
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=None)
    parser.add_argument("--model-sizes", nargs="+", choices=sorted(MODEL_SIZES), default=["large", "medium"], help="Named model sizes from assignment Table 1 to run in order.")
    parser.add_argument("--model-size", choices=sorted(MODEL_SIZES), default=None, help="Run a single model size. Overrides --model-sizes.")
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--global-batch-size", type=int, default=4, help="Global batch size split evenly across DDP ranks.")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--autocast", action="store_true", help="Run forward/loss under torch.autocast with --dtype.")
    parser.add_argument("--optimizer", choices=["basics-adamw", "torch-adamw"], default="basics-adamw")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measurement-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--process-group-timeout-s", type=int, default=120, help="Timeout for distributed collectives, used to recover from per-rank failures.")
    parser.add_argument(
        "--output",
        default="results/naive_ddp_benchmark/naive_ddp_benchmark",
        help="Output prefix for .md, .csv, and .json files. Pass an empty string to disable file output.",
    )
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


def _make_config(args: argparse.Namespace) -> NaiveDDPBenchmarkConfig:
    backend = _resolve_backend(args.backend, args.device)
    if args.global_batch_size % args.world_size != 0:
        raise SystemExit("--global-batch-size must be divisible by --world-size.")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA was requested, but torch.cuda.is_available() is false.")
        if args.world_size > torch.cuda.device_count():
            raise SystemExit(f"--world-size={args.world_size} requires {args.world_size} CUDA devices, but only {torch.cuda.device_count()} are visible.")

    model_config = resolve_model_config(args)
    return NaiveDDPBenchmarkConfig(
        world_size=args.world_size,
        backend=backend,
        device=args.device,
        gradient_sync_mode=args.gradient_sync_mode,
        master_addr=args.master_addr,
        master_port=args.master_port if args.master_port is not None else _free_port(),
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
        optimizer=args.optimizer,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        measurement_steps=args.measurement_steps,
        seed=args.seed,
        process_group_timeout_s=args.process_group_timeout_s,
    )


def _setup_process_group(rank: int, cfg: NaiveDDPBenchmarkConfig) -> torch.device:
    os.environ["MASTER_ADDR"] = cfg.master_addr
    os.environ["MASTER_PORT"] = str(cfg.master_port)
    if cfg.device == "cuda":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device("cpu")
    dist.init_process_group(cfg.backend, rank=rank, world_size=cfg.world_size, timeout=datetime.timedelta(seconds=cfg.process_group_timeout_s))
    return device


def _summarize(samples: list[float]) -> TimingSummary:
    return TimingSummary(
        mean_s=statistics.fmean(samples),
        std_s=statistics.stdev(samples) if len(samples) > 1 else 0.0,
        min_s=min(samples),
        max_s=max(samples),
    )


def _wrap_ddp_model(model: torch.nn.Module, cfg: NaiveDDPBenchmarkConfig) -> torch.nn.Module:
    if cfg.gradient_sync_mode == "individual":
        return NaiveDistributedDataParallel(model)
    if cfg.gradient_sync_mode == "flat":
        return FlatGradientDistributedDataParallel(model)
    if cfg.gradient_sync_mode == "overlap":
        return OverlappedDistributedDataParallel(model)
    raise ValueError(f"Unsupported gradient sync mode: {cfg.gradient_sync_mode}")


def _benchmark_rank(rank: int, cfg: NaiveDDPBenchmarkConfig, device: torch.device) -> dict[str, Any]:
    local_batch_size = cfg.global_batch_size // cfg.world_size
    dtype = dtype_from_name(cfg.dtype)
    set_torch_seed(cfg.seed + rank, device)
    initialize_cuda_context(device)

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

    optimizer_cls = BasicsAdamW if cfg.optimizer == "basics-adamw" else torch.optim.AdamW
    optimizer = optimizer_cls(ddp_model.parameters(), lr=cfg.learning_rate)

    set_torch_seed(cfg.seed + 10_000 + rank, device)
    inputs, targets = make_lm_batch(
        vocab_size=cfg.vocab_size,
        batch_size=local_batch_size,
        context_length=cfg.context_length,
        device=device,
    )

    timings: dict[str, list[float]] = {name: [] for name in ("total", "forward", "loss", "backward", "communication", "optimizer")}

    def run_step(record: bool) -> None:
        optimizer.zero_grad(set_to_none=True)
        synchronize(device)
        dist.barrier()
        total_start = timeit.default_timer()

        forward_start = total_start
        with make_autocast_context(device, dtype, cfg.autocast):
            logits = ddp_model(inputs)
            synchronize(device)
        forward_end = timeit.default_timer()

        loss_start = forward_end
        with make_autocast_context(device, dtype, cfg.autocast):
            loss = cross_entropy(logits, targets)
            synchronize(device)
        loss_end = timeit.default_timer()

        backward_start = loss_end
        loss.backward()
        synchronize(device)
        backward_end = timeit.default_timer()

        communication_start = backward_end
        ddp_model.finish_gradient_synchronization()
        synchronize(device)
        communication_end = timeit.default_timer()

        optimizer_start = communication_end
        optimizer.step()
        synchronize(device)
        optimizer_end = timeit.default_timer()

        total_end = optimizer_end
        if record:
            timings["total"].append(total_end - total_start)
            timings["forward"].append(forward_end - forward_start)
            timings["loss"].append(loss_end - loss_start)
            timings["backward"].append(backward_end - backward_start)
            timings["communication"].append(communication_end - communication_start)
            timings["optimizer"].append(optimizer_end - optimizer_start)

    for _ in range(cfg.warmup_steps):
        run_step(record=False)
    for _ in range(cfg.measurement_steps):
        run_step(record=True)

    return {
        "rank": rank,
        "parameter_count": parameter_count(model),
        "samples": timings,
        "summaries": {name: asdict(_summarize(samples)) for name, samples in timings.items()},
    }


def _per_step_max(rank_results: list[dict[str, Any]], component: str, step: int) -> float:
    return max(float(result["samples"][component][step]) for result in rank_results)


def _summarize_results(cfg: NaiveDDPBenchmarkConfig, rank_results: list[dict[str, Any]]) -> dict[str, Any]:
    distributed_samples = {
        component: [_per_step_max(rank_results, component, step) for step in range(cfg.measurement_steps)]
        for component in ("total", "forward", "loss", "backward", "communication", "optimizer")
    }
    distributed_summaries = {name: asdict(_summarize(samples)) for name, samples in distributed_samples.items()}
    total_mean = distributed_summaries["total"]["mean_s"]
    communication_mean = distributed_summaries["communication"]["mean_s"]
    result: dict[str, Any] = {
        "status": "ok",
        **asdict(cfg),
        "local_batch_size": cfg.global_batch_size // cfg.world_size,
        "parameter_count": int(rank_results[0]["parameter_count"]),
        "distributed_summaries": distributed_summaries,
        "communication_fraction": communication_mean / total_mean if total_mean > 0 else 0.0,
        "rank_results": rank_results,
    }
    return result


def _is_cuda_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA out of memory" in str(exc)


def _failed_result(cfg: NaiveDDPBenchmarkConfig, rank: int, exc: BaseException) -> dict[str, Any]:
    return {
        "status": "oom" if _is_cuda_oom(exc) else "error",
        **asdict(cfg),
        "local_batch_size": cfg.global_batch_size // cfg.world_size,
        "parameter_count": "",
        "distributed_summaries": {},
        "communication_fraction": "",
        "rank_results": [],
        "rank_errors": [
            {
                "rank": rank,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        ],
    }


def _worker(rank: int, cfg: NaiveDDPBenchmarkConfig, result_queue: Any) -> None:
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
            f"naive_ddp failed rank={rank} status={failed['status']} error_type={type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else exc}",
            flush=True,
        )
        result_queue.put(failed)
        if cfg.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _format_float(value: Any, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _format_markdown_result(result: dict[str, Any]) -> str:
    lines = ["# DDP Benchmark Results", ""]
    lines.extend(
        [
            "## Configuration",
            "",
            _markdown_table(
                ["Model", "World size", "Backend", "Device", "Gradient sync", "Global batch", "Local batch", "Context", "Dtype", "Autocast", "Optimizer"],
                [
                    [
                        str(result["model_size"]),
                        str(result["world_size"]),
                        str(result["backend"]),
                        str(result["device"]),
                        str(result["gradient_sync_mode"]),
                        str(result["global_batch_size"]),
                        str(result["local_batch_size"]),
                        str(result["context_length"]),
                        str(result["dtype"]),
                        str(result["autocast"]),
                        str(result["optimizer"]),
                    ]
                ],
            ),
            "",
        ]
    )

    if result.get("status") != "ok":
        lines.extend(
            [
                "## Failed Run",
                "",
                _markdown_table(
                    ["Status", "Rank", "Error type", "Error"],
                    [
                        [
                            str(result.get("status", "error")),
                            str(error.get("rank", "-")),
                            str(error.get("error_type", "-")),
                            str(error.get("error", "-")).replace("\n", " "),
                        ]
                        for error in result.get("rank_errors", [])
                    ],
                ),
            ]
        )
        return "\n".join(lines).rstrip() + "\n"

    summaries = result["distributed_summaries"]
    lines.extend(
        [
            "## Distributed Step Summary",
            "",
            _markdown_table(
                ["Component", "Mean (ms)", "Std (ms)", "Min (ms)", "Max (ms)"],
                [
                    [
                        component,
                        _format_float(summary["mean_s"] * 1e3),
                        _format_float(summary["std_s"] * 1e3),
                        _format_float(summary["min_s"] * 1e3),
                        _format_float(summary["max_s"] * 1e3),
                    ]
                    for component, summary in summaries.items()
                ],
            ),
            "",
            f"Communication fraction of total step time: {_format_float(result['communication_fraction'] * 100, 2)}%",
            "",
            "## Per-Rank Summary",
            "",
        ]
    )
    rows = []
    for rank_result in result["rank_results"]:
        rank = int(rank_result["rank"])
        rank_summaries = rank_result["summaries"]
        rows.append(
            [
                str(rank),
                _format_float(rank_summaries["total"]["mean_s"] * 1e3),
                _format_float(rank_summaries["communication"]["mean_s"] * 1e3),
                _format_float(rank_summaries["communication"]["mean_s"] / rank_summaries["total"]["mean_s"] * 100, 2),
            ]
        )
    lines.append(_markdown_table(["Rank", "Total mean (ms)", "Communication mean (ms)", "Communication (%)"], rows))
    return "\n".join(lines).rstrip() + "\n"


def _flatten_csv_result(result: dict[str, Any]) -> list[dict[str, Any]]:
    base = {key: value for key, value in result.items() if key not in {"distributed_summaries", "rank_results", "rank_errors"}}
    if result.get("status") != "ok":
        return [
            {
                **base,
                "scope": "failed",
                "rank": error.get("rank", ""),
                "component": "",
                "mean_s": "",
                "std_s": "",
                "min_s": "",
                "max_s": "",
                "error_type": error.get("error_type", ""),
                "error": error.get("error", ""),
            }
            for error in result.get("rank_errors", [])
        ]

    rows = []
    for component, summary in result["distributed_summaries"].items():
        rows.append(
            {
                **base,
                "scope": "distributed_step_max",
                "rank": "",
                "component": component,
                "mean_s": summary["mean_s"],
                "std_s": summary["std_s"],
                "min_s": summary["min_s"],
                "max_s": summary["max_s"],
            }
        )
    for rank_result in result["rank_results"]:
        for component, summary in rank_result["summaries"].items():
            rows.append(
                {
                    **base,
                    "scope": "rank",
                    "rank": rank_result["rank"],
                    "component": component,
                    "mean_s": summary["mean_s"],
                    "std_s": summary["std_s"],
                    "min_s": summary["min_s"],
                    "max_s": summary["max_s"],
                }
            )
    return rows


def _write_result(output_prefix: Path, result: dict[str, Any]) -> None:
    _write_results(output_prefix, [result])


def _write_results(output_prefix: Path, results: list[dict[str, Any]]) -> None:
    if output_prefix.suffix.lower() in {".md", ".markdown", ".csv", ".json", ".jsonl"}:
        output_prefix = output_prefix.with_suffix("")
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    markdown_path = output_prefix.with_suffix(".md")
    markdown_path.write_text("\n".join(_format_markdown_result(result).rstrip() for result in results) + "\n")

    json_path = output_prefix.with_suffix(".json")
    json_path.write_text(json.dumps({"results": results}, indent=2, sort_keys=True) + "\n")

    csv_path = output_prefix.with_suffix(".csv")
    rows = [row for result in results for row in _flatten_csv_result(result)]
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote benchmark results to {markdown_path}, {csv_path}, and {json_path}", flush=True)


def _print_result(result: dict[str, Any]) -> None:
    if result.get("status") != "ok":
        error = result.get("rank_errors", [{}])[0]
        print(
            f"naive_ddp status={result.get('status')} rank={error.get('rank', '-')} "
            f"error_type={error.get('error_type', '-')} error={str(error.get('error', '-')).splitlines()[0]}",
            flush=True,
        )
        return

    total_ms = result["distributed_summaries"]["total"]["mean_s"] * 1e3
    communication_ms = result["distributed_summaries"]["communication"]["mean_s"] * 1e3
    print(
        f"ddp sync={result['gradient_sync_mode']} model={result['model_size']} world_size={result['world_size']} backend={result['backend']} "
        f"device={result['device']} total={total_ms:.3f}ms communication={communication_ms:.3f}ms "
        f"communication_fraction={result['communication_fraction'] * 100:.2f}%",
        flush=True,
    )


def run_naive_ddp_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    cfg = _make_config(args)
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
            "parameter_count": "",
            "distributed_summaries": {},
            "communication_fraction": "",
            "rank_results": [],
            "rank_errors": [{"rank": "", "error_type": "RuntimeError", "error": "Benchmark workers exited without producing a result."}],
        }

    ok_results = [result for result in results if result.get("status") == "ok"]
    if ok_results:
        return ok_results[0]

    status = "oom" if any(result.get("status") == "oom" for result in results) else "error"
    combined = dict(results[0])
    combined["status"] = status
    combined["rank_errors"] = [error for result in results for error in result.get("rank_errors", [])]
    return combined


def _args_for_model_size(args: argparse.Namespace, model_size: str) -> argparse.Namespace:
    model_args = copy(args)
    model_args.model_size = model_size
    return model_args


def run_naive_ddp_benchmarks(args: argparse.Namespace) -> list[dict[str, Any]]:
    model_sizes = [args.model_size] if args.model_size is not None else list(args.model_sizes)
    results = []
    for model_size in model_sizes:
        print(f"Running naive DDP benchmark for model_size={model_size}", flush=True)
        results.append(run_naive_ddp_benchmark(_args_for_model_size(args, model_size)))
    return results


def main() -> None:
    args = parse_args()
    results = run_naive_ddp_benchmarks(args)
    if args.output:
        _write_results(Path(args.output), results)


if __name__ == "__main__":
    main()
