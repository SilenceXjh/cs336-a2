from __future__ import annotations

import argparse
import os
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cs336-matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402
import torch  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cs336_basics.nn_utils import cross_entropy  # noqa: E402
from cs336_basics.optimizer import AdamW as BasicsAdamW  # noqa: E402
from cs336_systems.experiment_utils import (  # noqa: E402
    MODEL_SIZES,
    build_transformer_lm,
    bytes_to_gib,
    bytes_to_mib,
    cleanup_cuda,
    make_autocast_context,
    make_lm_batch,
    parameter_count,
    resolve_device as resolve_experiment_device,
    set_torch_seed,
    synchronize,
    write_csv,
    write_json,
)


DEFAULT_OUTPUT_DIR = Path("results/memory_216")
PrecisionName = Literal["fp32", "bf16_autocast", "fp16_autocast"]
ModeName = Literal["forward", "train"]


@dataclass(frozen=True)
class MemoryRunResult:
    status: str
    error: str
    model_size: str
    mode: ModeName
    precision: PrecisionName
    device: str
    batch_size: int
    context_length: int
    vocab_size: int
    d_model: int
    d_ff: int
    num_layers: int
    num_heads: int
    parameter_count: int
    peak_allocated_gib: float
    peak_reserved_gib: float
    baseline_allocated_gib: float
    end_allocated_gib: float
    residual_stream_activation_mib: float
    largest_allocation_mib: float
    largest_allocation_stack: str
    snapshot_path: str
    timeline_png: str
    largest_allocations_csv: str
    operation_allocations_csv: str
    operation_allocations_png: str
    peak_active_by_operation_csv: str
    peak_active_by_operation_png: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate local memory profiles for CS336 Assignment 2 Section 2.1.6.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-size", choices=sorted(MODEL_SIZES), default="xl")
    parser.add_argument("--context-lengths", nargs="+", type=int, default=[128, 2048])
    parser.add_argument("--modes", nargs="+", choices=["forward", "train"], default=["forward", "train"])
    parser.add_argument("--precisions", nargs="+", choices=["fp32", "bf16_autocast", "fp16_autocast"], default=["fp32", "bf16_autocast"])
    parser.add_argument("--device", default="auto", help='Use "auto", "cuda", or "cpu". Memory snapshots require CUDA.')
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--snapshot-max-entries", type=int, default=1_000_000)
    parser.add_argument("--skip-snapshots", action="store_true", help="Only record peak memory numbers; do not write pickle/PNG timelines.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a small config to verify the script quickly.")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    return resolve_experiment_device(
        name,
        require_cuda=True,
        cuda_required_message="Section 2.1.6 memory snapshots require a CUDA device. Pass --device cuda on a GPU machine.",
    )


def precision_settings(precision: PrecisionName) -> tuple[torch.dtype, bool]:
    if precision == "fp32":
        return torch.float32, False
    if precision == "bf16_autocast":
        return torch.bfloat16, True
    if precision == "fp16_autocast":
        return torch.float16, True
    raise ValueError(f"unknown precision: {precision}")


def make_model(args: argparse.Namespace, device: torch.device, context_length: int) -> torch.nn.Module:
    return build_transformer_lm(
        config=MODEL_SIZES[args.model_size],
        vocab_size=args.vocab_size,
        context_length=context_length,
        rope_theta=None if args.no_rope else args.rope_theta,
        device=device,
        compile_model=args.compile,
    )


def make_batch(args: argparse.Namespace, device: torch.device, context_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    return make_lm_batch(vocab_size=args.vocab_size, batch_size=args.batch_size, context_length=context_length, device=device)


def run_forward(model: torch.nn.Module, inputs: torch.Tensor, device: torch.device, autocast_dtype: torch.dtype, use_autocast: bool) -> None:
    model.eval()
    with torch.no_grad(), make_autocast_context(device, autocast_dtype, use_autocast):
        _ = model(inputs)


def run_train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
    autocast_dtype: torch.dtype,
    use_autocast: bool,
) -> None:
    model.train()
    with make_autocast_context(device, autocast_dtype, use_autocast):
        logits = model(inputs)
        loss = cross_entropy(logits, targets)
    loss.backward()
    optimizer.step()


def residual_stream_activation_mib(batch_size: int, context_length: int, d_model: int, dtype_bytes: int = 4) -> float:
    return bytes_to_mib(batch_size * context_length * d_model * dtype_bytes)


def event_action(event: dict[str, Any]) -> str:
    return str(event.get("action", "")).split(".")[-1].lower()


def event_time(event: dict[str, Any], index: int) -> float:
    for key in ("time_ns", "time"):
        value = event.get(key)
        if isinstance(value, int | float):
            return float(value)
    return float(index)


def event_size(event: dict[str, Any]) -> int:
    value = event.get("size", 0)
    return int(value) if isinstance(value, int | float) else 0


def event_addr(event: dict[str, Any]) -> int | None:
    value = event.get("addr")
    return int(value) if isinstance(value, int) else None


def device_trace(snapshot: dict[str, Any], device_index: int) -> list[dict[str, Any]]:
    traces = snapshot.get("device_traces", [])
    if not traces:
        return []
    if device_index < len(traces):
        return traces[device_index]
    return traces[0]


def frame_summary(frame: Any) -> str:
    if not isinstance(frame, dict):
        return str(frame)
    filename = concise_filename(str(frame.get("filename", "")))
    line = frame.get("line", "")
    name = frame.get("name", "")
    location = f"{filename}:{line}" if filename or line else ""
    return " ".join(part for part in (location, name) if part)


def event_frames(event: dict[str, Any]) -> list[dict[str, Any]]:
    frames = event.get("frames") or event.get("stack") or []
    return [frame for frame in frames if isinstance(frame, dict)] if isinstance(frames, list) else []


def relative_filename(filename: str) -> str:
    if not filename:
        return ""
    path = Path(filename)
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return filename


def concise_filename(filename: str) -> str:
    if not filename:
        return ""
    relative = relative_filename(filename)
    for marker in ("site-packages/", ".venv/lib/python3.12/site-packages/"):
        if marker in relative:
            return relative.split(marker, 1)[1]
    return relative


def operation_frame(event: dict[str, Any]) -> dict[str, Any] | None:
    frames = event_frames(event)
    if not frames:
        return None

    for frame in frames:
        filename = str(frame.get("filename", ""))
        if "cs336-basics/cs336_basics/" in filename or "cs336_systems/" in filename:
            if not filename.endswith("memory_216.py"):
                return frame

    return frames[0]


def operation_label(event: dict[str, Any]) -> tuple[str, str, str, str]:
    frame = operation_frame(event)
    if frame is None:
        return "unknown", "", "", ""
    filename = concise_filename(str(frame.get("filename", "")))
    line = str(frame.get("line", ""))
    function = str(frame.get("name", ""))
    location = f"{filename}:{line}" if filename or line else "unknown"
    label = " ".join(part for part in (location, function) if part)
    return label, filename, line, function


def event_stack_summary(event: dict[str, Any], limit: int = 4) -> str:
    summaries = [frame_summary(frame) for frame in event_frames(event)[:limit]]
    return " | ".join(summary for summary in summaries if summary)


def allocation_timeline(snapshot: dict[str, Any], device_index: int, baseline_bytes: int) -> tuple[list[float], list[float]]:
    trace = device_trace(snapshot, device_index)
    active_by_addr: dict[int, int] = {}
    current_delta = 0
    xs = [0.0]
    ys = [bytes_to_gib(baseline_bytes)]

    for index, event in enumerate(trace, start=1):
        action = event_action(event)
        addr = event_addr(event)
        size = event_size(event)
        if action == "alloc" and addr is not None:
            previous = active_by_addr.get(addr)
            if previous is not None:
                current_delta -= previous
            active_by_addr[addr] = size
            current_delta += size
        elif action in {"free_requested", "free_completed"} and addr is not None:
            previous = active_by_addr.pop(addr, None)
            if previous is not None:
                current_delta -= previous

        xs.append(event_time(event, index))
        ys.append(max(bytes_to_gib(baseline_bytes + current_delta), 0.0))

    return xs, ys


def largest_allocations(snapshot: dict[str, Any], device_index: int, limit: int = 25) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, event in enumerate(device_trace(snapshot, device_index)):
        if event_action(event) != "alloc":
            continue
        label, filename, line, function = operation_label(event)
        size_bytes = event_size(event)
        addr = event.get("addr", "")
        addr_text = hex(addr) if isinstance(addr, int) else str(addr)
        rows.append(
            {
                "event_index": index,
                "size_mib": round(bytes_to_mib(size_bytes), 3),
                "size_gib": round(bytes_to_gib(size_bytes), 3),
                "operation": label,
                "source_file": filename,
                "line": line,
                "function": function,
                "addr": addr_text,
                "call_stack": event_stack_summary(event, limit=6),
                "size_bytes": size_bytes,
            }
        )
    sorted_rows = sorted(rows, key=lambda row: row["size_bytes"], reverse=True)[:limit]
    return [{"rank": rank, **row} for rank, row in enumerate(sorted_rows, start=1)]


def aggregate_allocations_by_operation(snapshot: dict[str, Any], device_index: int) -> list[dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for event in device_trace(snapshot, device_index):
        if event_action(event) != "alloc":
            continue
        size = event_size(event)
        label, filename, line, function = operation_label(event)
        row = stats.setdefault(
            label,
            {
                "operation": label,
                "source_file": filename,
                "line": line,
                "function": function,
                "alloc_count": 0,
                "total_allocated_bytes": 0,
                "max_single_allocation_bytes": 0,
                "example_stack": event_stack_summary(event),
            },
        )
        row["alloc_count"] += 1
        row["total_allocated_bytes"] += size
        row["max_single_allocation_bytes"] = max(row["max_single_allocation_bytes"], size)

    rows = []
    for row in stats.values():
        rows.append(
            {
                **row,
                "total_allocated_mib": bytes_to_mib(row["total_allocated_bytes"]),
                "max_single_allocation_mib": bytes_to_mib(row["max_single_allocation_bytes"]),
            }
        )
    return sorted(rows, key=lambda row: row["total_allocated_bytes"], reverse=True)


def peak_active_allocations_by_operation(snapshot: dict[str, Any], device_index: int) -> list[dict[str, Any]]:
    active_by_addr: dict[int, tuple[int, str, str]] = {}
    current_delta = 0
    peak_delta = 0
    peak_active_by_operation: dict[str, dict[str, Any]] = {}

    for event in device_trace(snapshot, device_index):
        action = event_action(event)
        addr = event_addr(event)
        size = event_size(event)
        if action == "alloc" and addr is not None:
            previous = active_by_addr.pop(addr, None)
            if previous is not None:
                current_delta -= previous[0]
            label, _, _, _ = operation_label(event)
            stack = event_stack_summary(event)
            active_by_addr[addr] = (size, label, stack)
            current_delta += size
        elif action in {"free_requested", "free_completed"} and addr is not None:
            previous = active_by_addr.pop(addr, None)
            if previous is not None:
                current_delta -= previous[0]

        if current_delta > peak_delta:
            peak_delta = current_delta
            peak_active_by_operation = {}
            for active_size, label, stack in active_by_addr.values():
                row = peak_active_by_operation.setdefault(
                    label,
                    {
                        "operation": label,
                        "active_allocation_count": 0,
                        "active_bytes_at_peak": 0,
                        "example_stack": stack,
                    },
                )
                row["active_allocation_count"] += 1
                row["active_bytes_at_peak"] += active_size

    rows = []
    for row in peak_active_by_operation.values():
        active_bytes = row["active_bytes_at_peak"]
        rows.append(
            {
                **row,
                "active_mib_at_peak": bytes_to_mib(active_bytes),
                "percent_of_traced_peak": (100.0 * active_bytes / peak_delta) if peak_delta else 0.0,
                "traced_peak_mib": bytes_to_mib(peak_delta),
            }
        )
    return sorted(rows, key=lambda row: row["active_bytes_at_peak"], reverse=True)


def plot_timeline(path: Path, xs: list[float], ys: list[float], title: str, peak_allocated_gib: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(xs, ys, color="#4C78A8", linewidth=1.5)
    ax.axhline(peak_allocated_gib, color="#F58518", linestyle="--", linewidth=1.2, label=f"max_memory_allocated={peak_allocated_gib:.2f} GiB")
    ax.set_title(title)
    ax.set_xlabel("Memory trace time/event index")
    ax.set_ylabel("Active CUDA memory (GiB)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_operation_bars(path: Path, rows: list[dict[str, Any]], value_key: str, title: str, x_label: str, limit: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    top_rows = rows[:limit]
    if not top_rows:
        path.write_text("")
        return
    labels = [str(row["operation"]) for row in top_rows]
    values = [float(row[value_key]) for row in top_rows]
    labels = [label if len(label) <= 80 else f"...{label[-77:]}" for label in labels]

    fig, ax = plt.subplots(figsize=(12, max(5, 0.42 * len(top_rows) + 1.5)))
    y_positions = list(range(len(top_rows)))
    ax.barh(y_positions, values, color="#4C78A8", alpha=0.9)
    ax.set_yticks(y_positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel(x_label)
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def prepare_for_profile(
    args: argparse.Namespace,
    mode: ModeName,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
    autocast_dtype: torch.dtype,
    use_autocast: bool,
) -> None:
    for _ in range(args.warmup_steps):
        if mode == "forward":
            run_forward(model, inputs, device, autocast_dtype, use_autocast)
        else:
            optimizer.zero_grad(set_to_none=True)
            run_train_step(model, optimizer, inputs, targets, device, autocast_dtype, use_autocast)
    if mode == "train":
        optimizer.zero_grad(set_to_none=True)
    synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


def execute_profiled_step(
    mode: ModeName,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
    autocast_dtype: torch.dtype,
    use_autocast: bool,
) -> None:
    if mode == "forward":
        run_forward(model, inputs, device, autocast_dtype, use_autocast)
    else:
        run_train_step(model, optimizer, inputs, targets, device, autocast_dtype, use_autocast)
    synchronize(device)


def run_one(args: argparse.Namespace, device: torch.device, context_length: int, mode: ModeName, precision: PrecisionName) -> MemoryRunResult:
    dtype, use_autocast = precision_settings(precision)
    config = MODEL_SIZES[args.model_size]
    run_name = f"{args.model_size}_ctx{context_length}_{mode}_{precision}"
    run_dir = args.output_dir / "snapshots"
    snapshot_path = run_dir / f"{run_name}.pickle"
    timeline_png = args.output_dir / "timelines" / f"{run_name}.png"
    largest_csv = args.output_dir / "largest_allocations" / f"{run_name}.csv"
    operation_csv = args.output_dir / "operation_allocations" / f"{run_name}.csv"
    operation_png = args.output_dir / "operation_allocations" / f"{run_name}.png"
    peak_active_csv = args.output_dir / "peak_active_by_operation" / f"{run_name}.csv"
    peak_active_png = args.output_dir / "peak_active_by_operation" / f"{run_name}.png"

    set_torch_seed(args.seed, device)
    cleanup_cuda(device)

    model = make_model(args, device, context_length)
    if not use_autocast:
        model = model.to(dtype=dtype)
    inputs, targets = make_batch(args, device, context_length)
    optimizer = BasicsAdamW(model.parameters(), lr=args.learning_rate)
    parameters = parameter_count(model)

    try:
        prepare_for_profile(args, mode, model, optimizer, inputs, targets, device, dtype, use_autocast)
        baseline_bytes = torch.cuda.memory_allocated(device)

        snapshot: dict[str, Any] | None = None
        if not args.skip_snapshots:
            run_dir.mkdir(parents=True, exist_ok=True)
            torch.cuda.memory._record_memory_history(enabled="all", context="all", stacks="python", max_entries=args.snapshot_max_entries, device=device)

        execute_profiled_step(mode, model, optimizer, inputs, targets, device, dtype, use_autocast)

        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        end_allocated = torch.cuda.memory_allocated(device)

        if not args.skip_snapshots:
            torch.cuda.memory._dump_snapshot(str(snapshot_path))
            with snapshot_path.open("rb") as f:
                snapshot = pickle.load(f)
            torch.cuda.memory._record_memory_history(enabled=None)

        largest_rows: list[dict[str, Any]] = []
        if snapshot is not None:
            xs, ys = allocation_timeline(snapshot, device.index or 0, baseline_bytes)
            plot_timeline(
                timeline_png,
                xs,
                ys,
                f"{run_name}: active CUDA memory timeline",
                bytes_to_gib(peak_allocated),
            )
            largest_rows = largest_allocations(snapshot, device.index or 0)
            write_csv(largest_csv, largest_rows, write_empty=True)
            operation_rows = aggregate_allocations_by_operation(snapshot, device.index or 0)
            write_csv(operation_csv, operation_rows, write_empty=True)
            plot_operation_bars(
                operation_png,
                operation_rows,
                "total_allocated_mib",
                f"{run_name}: cumulative allocations by operation",
                "Cumulative allocated memory (MiB)",
            )
            peak_active_rows = peak_active_allocations_by_operation(snapshot, device.index or 0)
            write_csv(peak_active_csv, peak_active_rows, write_empty=True)
            plot_operation_bars(
                peak_active_png,
                peak_active_rows,
                "active_mib_at_peak",
                f"{run_name}: active memory at traced peak by operation",
                "Active memory at traced peak (MiB)",
            )
        else:
            timeline_png = Path("")
            largest_csv = Path("")
            operation_csv = Path("")
            operation_png = Path("")
            peak_active_csv = Path("")
            peak_active_png = Path("")
        top_allocation = largest_rows[0] if largest_rows else {}

        return MemoryRunResult(
            status="ok",
            error="",
            model_size=args.model_size,
            mode=mode,
            precision=precision,
            device=str(device),
            batch_size=args.batch_size,
            context_length=context_length,
            vocab_size=args.vocab_size,
            parameter_count=parameters,
            peak_allocated_gib=bytes_to_gib(peak_allocated),
            peak_reserved_gib=bytes_to_gib(peak_reserved),
            baseline_allocated_gib=bytes_to_gib(baseline_bytes),
            end_allocated_gib=bytes_to_gib(end_allocated),
            residual_stream_activation_mib=residual_stream_activation_mib(args.batch_size, context_length, config["d_model"]),
            largest_allocation_mib=float(top_allocation.get("size_mib", 0.0)),
            largest_allocation_stack=str(top_allocation.get("call_stack", "")),
            snapshot_path=str(snapshot_path if not args.skip_snapshots else ""),
            timeline_png=str(timeline_png),
            largest_allocations_csv=str(largest_csv),
            operation_allocations_csv=str(operation_csv),
            operation_allocations_png=str(operation_png),
            peak_active_by_operation_csv=str(peak_active_csv),
            peak_active_by_operation_png=str(peak_active_png),
            **config,
        )
    finally:
        try:
            torch.cuda.memory._record_memory_history(enabled=None)
        except Exception:
            pass
        del optimizer
        del model
        del inputs
        del targets
        cleanup_cuda(device)


def failed_result(args: argparse.Namespace, device: torch.device, context_length: int, mode: ModeName, precision: PrecisionName, error: Exception) -> MemoryRunResult:
    config = MODEL_SIZES[args.model_size]
    return MemoryRunResult(
        status="error",
        error=str(error).replace("\n", " "),
        model_size=args.model_size,
        mode=mode,
        precision=precision,
        device=str(device),
        batch_size=args.batch_size,
        context_length=context_length,
        vocab_size=args.vocab_size,
        parameter_count=0,
        peak_allocated_gib=0.0,
        peak_reserved_gib=0.0,
        baseline_allocated_gib=0.0,
        end_allocated_gib=0.0,
        residual_stream_activation_mib=residual_stream_activation_mib(args.batch_size, context_length, config["d_model"]),
        largest_allocation_mib=0.0,
        largest_allocation_stack="",
        snapshot_path="",
        timeline_png="",
        largest_allocations_csv="",
        operation_allocations_csv="",
        operation_allocations_png="",
        peak_active_by_operation_csv="",
        peak_active_by_operation_png="",
        **config,
    )


def markdown_table(rows: list[MemoryRunResult]) -> str:
    ok_rows = [row for row in rows if row.status == "ok"]
    lines = [
        "| context length | precision | forward peak allocated (GiB) | train peak allocated (GiB) |",
        "|---:|---|---:|---:|",
    ]
    keys = sorted({(row.context_length, row.precision) for row in ok_rows})
    indexed = {(row.context_length, row.precision, row.mode): row for row in ok_rows}
    for context_length, precision in keys:
        forward = indexed.get((context_length, precision, "forward"))
        train = indexed.get((context_length, precision, "train"))
        forward_text = f"{forward.peak_allocated_gib:.2f}" if forward else "n/a"
        train_text = f"{train.peak_allocated_gib:.2f}" if train else "n/a"
        lines.append(f"| {context_length} | {precision} | {forward_text} | {train_text} |")
    return "\n".join(lines) + "\n"


def writeup_snippets(rows: list[MemoryRunResult], args: argparse.Namespace) -> str:
    config = MODEL_SIZES[args.model_size]
    reference_context = max(args.context_lengths)
    residual_mib = residual_stream_activation_mib(args.batch_size, reference_context, config["d_model"])
    lines = [
        "# Section 2.1.6 Writeup Data",
        "",
        "## Peak Memory Table",
        "",
        markdown_table(rows).rstrip(),
        "",
        "## Residual Stream Activation Size",
        "",
        f"For `{args.model_size}` with batch size {args.batch_size}, context length {reference_context}, and d_model {config['d_model']}, one FP32 residual-stream tensor has size `{args.batch_size} * {reference_context} * {config['d_model']} * 4 / 1024^2 = {residual_mib:.2f} MiB`.",
        "",
        "## Local Timeline Images",
        "",
    ]
    for row in rows:
        if row.status == "ok" and row.timeline_png:
            lines.append(f"- `{row.timeline_png}`")
    operation_rows = [row for row in rows if row.status == "ok" and row.operation_allocations_csv]
    if operation_rows:
        lines.extend(["", "## Per-Operation Allocation Files", ""])
        for row in operation_rows:
            lines.append(
                f"- context={row.context_length}, mode={row.mode}, precision={row.precision}: "
                f"cumulative `{row.operation_allocations_csv}`, peak-active `{row.peak_active_by_operation_csv}`"
            )
    largest_rows = [row for row in rows if row.status == "ok" and row.mode == "forward" and row.largest_allocation_mib > 0]
    if largest_rows:
        lines.extend(["", "## Largest Forward Allocations", ""])
        for row in largest_rows:
            stack = row.largest_allocation_stack or "stack unavailable"
            lines.append(f"- context={row.context_length}, precision={row.precision}: largest allocation `{row.largest_allocation_mib:.2f} MiB`; stack: `{stack}`")
    errors = [row for row in rows if row.status != "ok"]
    if errors:
        lines.extend(["", "## Failed Runs", ""])
        for row in errors:
            lines.append(f"- context={row.context_length} mode={row.mode} precision={row.precision}: {row.error[:300]}")
    return "\n".join(lines) + "\n"


def apply_smoke_test_defaults(args: argparse.Namespace) -> None:
    if not args.smoke_test:
        return
    args.model_size = "small"
    args.context_lengths = [128]
    args.modes = ["forward", "train"]
    args.precisions = ["fp32"]
    args.warmup_steps = 1


def main() -> None:
    args = parse_args()
    apply_smoke_test_defaults(args)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"writing 2.1.6 memory profiles to {args.output_dir}", flush=True)
    print(f"device={device} model_size={args.model_size} contexts={args.context_lengths} modes={args.modes} precisions={args.precisions}", flush=True)

    results: list[MemoryRunResult] = []
    for context_length in args.context_lengths:
        for precision in args.precisions:
            for mode in args.modes:
                print(f"running context={context_length} precision={precision} mode={mode}", flush=True)
                try:
                    result = run_one(args, device, context_length, mode, precision)
                    print(
                        f"  peak_allocated={result.peak_allocated_gib:.2f} GiB peak_reserved={result.peak_reserved_gib:.2f} GiB "
                        f"timeline={result.timeline_png or 'skipped'}",
                        flush=True,
                    )
                except RuntimeError as exc:
                    result = failed_result(args, device, context_length, mode, precision, exc)
                    print(f"  failed: {result.error}", flush=True)
                    cleanup_cuda(device)
                results.append(result)

    rows = [asdict(row) for row in results]
    write_json(args.output_dir / "memory_results.json", rows)
    write_csv(args.output_dir / "memory_results.csv", rows)
    (args.output_dir / "memory_table.md").write_text(markdown_table(results))
    (args.output_dir / "writeup_snippets.md").write_text(writeup_snippets(results, args))

    print(f"wrote {args.output_dir / 'memory_table.md'}", flush=True)
    print(f"wrote {args.output_dir / 'writeup_snippets.md'}", flush=True)


if __name__ == "__main__":
    main()
