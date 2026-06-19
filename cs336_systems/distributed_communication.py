from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import timeit
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


_SIZE_SUFFIXES = {
    "b": 1,
    "kb": 1_000,
    "kib": 1024,
    "mb": 1_000_000,
    "mib": 1024**2,
    "gb": 1_000_000_000,
    "gib": 1024**3,
}


@dataclass(frozen=True)
class AllReduceBenchmarkConfig:
    world_size: int
    sizes_bytes: tuple[int, ...]
    warmup_steps: int
    measurement_steps: int
    backend: str
    device: str
    master_addr: str
    master_port: int


def parse_size(size: str) -> int:
    normalized = size.strip().lower()
    for suffix, multiplier in sorted(_SIZE_SUFFIXES.items(), key=lambda item: len(item[0]), reverse=True):
        if normalized.endswith(suffix):
            value = float(normalized[: -len(suffix)])
            return int(value * multiplier)
    return int(normalized)


def format_size(num_bytes: int) -> str:
    for suffix, divisor in (("GB", 1_000_000_000), ("MB", 1_000_000), ("KB", 1_000)):
        if num_bytes >= divisor:
            return f"{num_bytes / divisor:g}{suffix}"
    return f"{num_bytes}B"


def _resolve_backend_and_device(backend: str, device: str) -> tuple[str, str]:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if backend == "auto":
        backend = "nccl" if device == "cuda" else "gloo"

    if backend == "nccl" and device != "cuda":
        raise ValueError("NCCL requires --device cuda.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    return backend, device


def _setup_process_group(rank: int, cfg: AllReduceBenchmarkConfig) -> torch.device:
    os.environ["MASTER_ADDR"] = cfg.master_addr
    os.environ["MASTER_PORT"] = str(cfg.master_port)

    if cfg.device == "cuda":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device("cpu")

    dist.init_process_group(cfg.backend, rank=rank, world_size=cfg.world_size)
    return device


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _make_tensor(num_bytes: int, device: torch.device) -> torch.Tensor:
    element_size = torch.tensor([], dtype=torch.float32).element_size()
    if num_bytes % element_size != 0:
        raise ValueError(f"{format_size(num_bytes)} is not divisible by float32 element size ({element_size} bytes).")
    numel = num_bytes // element_size
    return torch.ones(numel, dtype=torch.float32, device=device)


def _benchmark_one_size(num_bytes: int, cfg: AllReduceBenchmarkConfig, device: torch.device) -> dict[str, Any]:
    tensor = _make_tensor(num_bytes, device)

    for _ in range(cfg.warmup_steps):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=False)
    _synchronize(device)
    dist.barrier()

    timings = []
    for _ in range(cfg.measurement_steps):
        tensor.fill_(1.0)
        _synchronize(device)
        start = timeit.default_timer()
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=False)
        _synchronize(device)
        timings.append(timeit.default_timer() - start)

    local_mean = statistics.fmean(timings)
    local_std = statistics.stdev(timings) if len(timings) > 1 else 0.0
    return {
        "size_bytes": num_bytes,
        "rank": dist.get_rank(),
        "mean_s": local_mean,
        "std_s": local_std,
        "min_s": min(timings),
        "max_s": max(timings),
    }


def _worker(rank: int, cfg: AllReduceBenchmarkConfig, result_queue: Any) -> None:
    device = _setup_process_group(rank, cfg)
    try:
        for num_bytes in cfg.sizes_bytes:
            local_result = _benchmark_one_size(num_bytes, cfg, device)
            gathered: list[dict[str, Any] | None] = [None for _ in range(cfg.world_size)]
            dist.all_gather_object(gathered, local_result)
            if rank == 0:
                summary = _summarize_result(num_bytes, cfg, [result for result in gathered if result is not None])
                _print_result(summary)
                result_queue.put(summary)
    finally:
        dist.barrier()
        dist.destroy_process_group()


def _summarize_result(num_bytes: int, cfg: AllReduceBenchmarkConfig, rank_results: list[dict[str, Any]]) -> dict[str, Any]:
    rank_means = [float(result["mean_s"]) for result in rank_results]
    mean_s = statistics.fmean(rank_means)
    std_s = statistics.stdev(rank_means) if len(rank_means) > 1 else 0.0
    min_s = min(float(result["min_s"]) for result in rank_results)
    max_s = max(float(result["max_s"]) for result in rank_results)
    bus_bandwidth_gbps = (2 * (cfg.world_size - 1) / cfg.world_size) * num_bytes / mean_s / 1e9
    alg_bandwidth_gbps = num_bytes / mean_s / 1e9
    summary: dict[str, Any] = {
        "status": "ok",
        "world_size": cfg.world_size,
        "backend": cfg.backend,
        "device": cfg.device,
        "size": format_size(num_bytes),
        "size_bytes": num_bytes,
        "warmup_steps": cfg.warmup_steps,
        "measurement_steps": cfg.measurement_steps,
        "mean_ms": mean_s * 1e3,
        "rank_std_ms": std_s * 1e3,
        "min_ms": min_s * 1e3,
        "max_ms": max_s * 1e3,
        "alg_bw_gbps": alg_bandwidth_gbps,
        "bus_bw_gbps": bus_bandwidth_gbps,
        "rank_results": rank_results,
    }
    for result in rank_results:
        rank = int(result["rank"])
        summary[f"rank_{rank}_mean_ms"] = float(result["mean_s"]) * 1e3
        summary[f"rank_{rank}_std_ms"] = float(result["std_s"]) * 1e3
    return summary


def _print_result(summary: dict[str, Any]) -> None:
    print(
        f"world_size={summary['world_size']} backend={summary['backend']} device={summary['device']} "
        f"size={summary['size']} mean={summary['mean_ms']:.3f}ms "
        f"rank_std={summary['rank_std_ms']:.3f}ms min={summary['min_ms']:.3f}ms max={summary['max_ms']:.3f}ms "
        f"alg_bw={summary['alg_bw_gbps']:.2f}GB/s bus_bw={summary['bus_bw_gbps']:.2f}GB/s",
        flush=True,
    )


def _normalize_output_prefix(output_path: str | Path) -> Path:
    path = Path(output_path)
    if path.suffix.lower() in {".md", ".markdown", ".csv", ".json", ".jsonl"}:
        path = path.with_suffix("")
    return path


def _write_results(output_path: str | Path, results: list[dict[str, Any]]) -> None:
    prefix = _normalize_output_prefix(output_path)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    markdown_path = prefix.with_suffix(".md")
    markdown_path.write_text(_format_markdown_results(results))

    json_path = prefix.with_suffix(".json")
    json_payload = {
        "results": results,
    }
    json_path.write_text(json.dumps(json_payload, indent=2, sort_keys=True) + "\n")

    csv_path = prefix.with_suffix(".csv")
    csv_rows = []
    for result in results:
        row = {key: value for key, value in result.items() if key != "rank_results"}
        csv_rows.append(row)

    fieldnames = sorted({key for row in csv_rows for key in row})
    preferred_order = [
        "status",
        "world_size",
        "backend",
        "device",
        "size",
        "size_bytes",
        "warmup_steps",
        "measurement_steps",
        "mean_ms",
        "rank_std_ms",
        "min_ms",
        "max_ms",
        "alg_bw_gbps",
        "bus_bw_gbps",
        "reason",
    ]
    ordered_fieldnames = [name for name in preferred_order if name in fieldnames]
    ordered_fieldnames.extend(name for name in fieldnames if name not in ordered_fieldnames)

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ordered_fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote benchmark results to {markdown_path}, {csv_path}, and {json_path}", flush=True)


def _format_float(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return "-"
    return f"{float(value):.{digits}f}"


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _format_markdown_results(results: list[dict[str, Any]]) -> str:
    ok_results = [result for result in results if result.get("status") == "ok"]
    skipped_results = [result for result in results if result.get("status") == "skipped"]

    lines = ["# All-Reduce Benchmark Results", ""]
    if ok_results:
        first = ok_results[0]
        lines.extend(
            [
                "## Configuration",
                "",
                _markdown_table(
                    ["Backend", "Device", "Warmup steps", "Measurement steps"],
                    [
                        [
                            str(first["backend"]),
                            str(first["device"]),
                            str(first["warmup_steps"]),
                            str(first["measurement_steps"]),
                        ]
                    ],
                ),
                "",
            ]
        )

    if skipped_results:
        lines.extend(["## Skipped Runs", ""])
        lines.append(
            _markdown_table(
                ["World size", "Backend", "Device", "Reason"],
                [
                    [
                        str(result.get("world_size", "-")),
                        str(result.get("backend", "-")),
                        str(result.get("device", "-")),
                        str(result.get("reason", "-")),
                    ]
                    for result in skipped_results
                ],
            )
        )
        lines.append("")

    if ok_results:
        lines.extend(["## Summary", ""])
        summary_rows = []
        for result in sorted(ok_results, key=lambda item: (int(item["world_size"]), int(item["size_bytes"]))):
            summary_rows.append(
                [
                    str(result["world_size"]),
                    str(result["size"]),
                    _format_float(result["mean_ms"]),
                    _format_float(result["rank_std_ms"]),
                    _format_float(result["min_ms"]),
                    _format_float(result["max_ms"]),
                    _format_float(result["alg_bw_gbps"], digits=2),
                    _format_float(result["bus_bw_gbps"], digits=2),
                ]
            )
        lines.append(
            _markdown_table(
                ["World size", "Tensor size", "Mean (ms)", "Rank std (ms)", "Min (ms)", "Max (ms)", "Alg BW (GB/s)", "Bus BW (GB/s)"],
                summary_rows,
            )
        )
        lines.append("")

        lines.extend(["## Per-Rank Timing", ""])
        for world_size in sorted({int(result["world_size"]) for result in ok_results}):
            lines.extend([f"### World Size {world_size}", ""])
            world_results = [result for result in ok_results if int(result["world_size"]) == world_size]
            headers = ["Tensor size"]
            for rank in range(world_size):
                headers.extend([f"Rank {rank} mean (ms)", f"Rank {rank} std (ms)"])
            rows = []
            for result in sorted(world_results, key=lambda item: int(item["size_bytes"])):
                row = [str(result["size"])]
                for rank in range(world_size):
                    row.append(_format_float(result.get(f"rank_{rank}_mean_ms")))
                    row.append(_format_float(result.get(f"rank_{rank}_std_ms")))
                rows.append(row)
            lines.append(_markdown_table(headers, rows))
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_all_reduce_benchmark(
    *,
    world_sizes: tuple[int, ...] = (2, 4, 6),
    sizes: tuple[str, ...] = ("1MB", "10MB", "100MB", "1GB"),
    warmup_steps: int = 5,
    measurement_steps: int = 10,
    backend: str = "auto",
    device: str = "auto",
    master_addr: str = "127.0.0.1",
    master_port: int | None = None,
    skip_unavailable: bool = True,
    output_path: str | Path | None = "results/distributed_communication/all_reduce_results",
) -> list[dict[str, Any]]:
    resolved_backend, resolved_device = _resolve_backend_and_device(backend, device)
    sizes_bytes = tuple(parse_size(size) for size in sizes)
    results: list[dict[str, Any]] = []

    available_cuda_devices = torch.cuda.device_count() if resolved_device == "cuda" else 0
    for world_size in world_sizes:
        if resolved_device == "cuda" and world_size > available_cuda_devices:
            message = f"Skipping world_size={world_size}: only {available_cuda_devices} CUDA device(s) visible."
            if skip_unavailable:
                print(message, flush=True)
                results.append(
                    {
                        "status": "skipped",
                        "world_size": world_size,
                        "backend": resolved_backend,
                        "device": resolved_device,
                        "size": "ALL",
                        "reason": message,
                    }
                )
                continue
            raise RuntimeError(message)

        cfg = AllReduceBenchmarkConfig(
            world_size=world_size,
            sizes_bytes=sizes_bytes,
            warmup_steps=warmup_steps,
            measurement_steps=measurement_steps,
            backend=resolved_backend,
            device=resolved_device,
            master_addr=master_addr,
            master_port=master_port if master_port is not None else 29500,
        )
        ctx = mp.get_context("spawn")
        result_queue = ctx.SimpleQueue()
        mp.spawn(_worker, args=(cfg, result_queue), nprocs=world_size, join=True)
        for _ in cfg.sizes_bytes:
            results.append(result_queue.get())

    if output_path is not None:
        _write_results(output_path, results)
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark single-node all-reduce performance.")
    parser.add_argument("--sizes", nargs="+", default=["1MB", "10MB", "100MB", "1GB"], help="Float32 tensor sizes to benchmark.")
    parser.add_argument("--world-sizes", nargs="+", type=int, default=[2, 4, 6], help="Numbers of processes/GPUs to benchmark.")
    parser.add_argument("--warmup-steps", type=int, default=5, help="Warmup all-reduce calls before timing.")
    parser.add_argument("--measurement-steps", type=int, default=10, help="Timed all-reduce calls per tensor size.")
    parser.add_argument("--backend", choices=["auto", "gloo", "nccl"], default="auto", help="Distributed backend.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Tensor device.")
    parser.add_argument("--master-addr", default="127.0.0.1", help="Process-group master address.")
    parser.add_argument("--master-port", type=int, default=None, help="Process-group master port. Defaults to a free local port per run.")
    parser.add_argument("--no-skip-unavailable", action="store_true", help="Raise instead of skipping unavailable CUDA world sizes.")
    parser.add_argument(
        "--output",
        default="results/distributed_communication/all_reduce_results",
        help="Output prefix for .md, .csv, and .json result files. A file suffix is accepted and stripped. Pass an empty string to disable file output.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_all_reduce_benchmark(
        world_sizes=tuple(args.world_sizes),
        sizes=tuple(args.sizes),
        warmup_steps=args.warmup_steps,
        measurement_steps=args.measurement_steps,
        backend=args.backend,
        device=args.device,
        master_addr=args.master_addr,
        master_port=args.master_port,
        skip_unavailable=not args.no_skip_unavailable,
        output_path=args.output or None,
    )


if __name__ == "__main__":
    main()
