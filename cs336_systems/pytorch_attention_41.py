from __future__ import annotations

import argparse
import math
import statistics
import timeit
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from cs336_systems.experiment_utils import (
    bytes_to_mib,
    cleanup_cuda,
    dtype_from_name,
    initialize_cuda_context,
    resolve_device,
    set_torch_seed,
    synchronize,
    write_csv,
    write_json,
)


DEFAULT_OUTPUT_DIR = Path("results/pytorch_attention_41")
DEFAULT_D_MODELS = [16, 32, 64, 128]
DEFAULT_SEQUENCE_LENGTHS = [256, 1024, 4096, 8192, 16384]
AttentionImplementation = Literal["eager", "compiled"]


@dataclass(frozen=True)
class TimingSummary:
    mean_s: float
    std_s: float
    min_s: float
    max_s: float


@dataclass(frozen=True)
class AttentionBenchmarkResult:
    implementation: str
    status: str
    error: str
    batch_size: int
    sequence_length: int
    d_model: int
    dtype: str
    device: str
    warmup_steps: int
    measurement_steps: int
    forward: TimingSummary
    backward: TimingSummary
    memory_before_backward_allocated_mib: float
    memory_before_backward_reserved_mib: float
    peak_allocated_mib: float
    peak_reserved_mib: float
    qkv_input_mib: float
    output_mib: float
    attention_matrix_mib: float
    dominant_saved_attention_matrix_mib: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS336 Assignment 2 Section 4.1 PyTorch attention benchmark.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--d-models", nargs="+", type=int, default=DEFAULT_D_MODELS)
    parser.add_argument("--sequence-lengths", nargs="+", type=int, default=DEFAULT_SEQUENCE_LENGTHS)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measurement-steps", type=int, default=100)
    parser.add_argument(
        "--implementations",
        nargs="+",
        choices=["eager", "compiled"],
        default=["eager"],
        help="Attention implementations to benchmark. Use 'eager compiled' for Section 4.2(a).",
    )
    parser.add_argument("--device", default="cuda", help='Use "cuda", "cpu", or "auto". The assignment benchmark should use CUDA.')
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stop-on-oom", action="store_true", help="Stop the sweep at the first OOM instead of recording it and continuing.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a tiny configuration for quick validation.")
    return parser.parse_args()


def apply_smoke_test_defaults(args: argparse.Namespace) -> None:
    if not args.smoke_test:
        return
    args.batch_size = 2
    args.d_models = [16]
    args.sequence_lengths = [32]
    args.warmup_steps = 1
    args.measurement_steps = 2
    if args.implementations == ["eager"]:
        args.implementations = ["eager", "compiled"]


def naive_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, v)


def make_attention_fn(implementation: AttentionImplementation) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    if implementation == "eager":
        return naive_attention
    if implementation == "compiled":
        return torch.compile(naive_attention, fullgraph=True)
    raise ValueError(f"Unknown attention implementation: {implementation}")


def summarize(samples: list[float]) -> TimingSummary:
    if not samples:
        return TimingSummary(mean_s=0.0, std_s=0.0, min_s=0.0, max_s=0.0)
    return TimingSummary(
        mean_s=statistics.fmean(samples),
        std_s=statistics.stdev(samples) if len(samples) > 1 else 0.0,
        min_s=min(samples),
        max_s=max(samples),
    )


def tensor_size_mib(shape: tuple[int, ...], dtype: torch.dtype) -> float:
    element_size = torch.empty((), dtype=dtype).element_size()
    numel = math.prod(shape)
    return bytes_to_mib(numel * element_size)


def make_inputs(
    *,
    batch_size: int,
    sequence_length: int,
    d_model: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = (batch_size, sequence_length, d_model)
    q = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    grad_output = torch.randn(shape, device=device, dtype=dtype)
    return q, k, v, grad_output


def clear_input_grads(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    q.grad = None
    k.grad = None
    v.grad = None


def memory_allocated_mib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return bytes_to_mib(torch.cuda.memory_allocated(device))


def memory_reserved_mib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return bytes_to_mib(torch.cuda.memory_reserved(device))


def peak_allocated_mib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return bytes_to_mib(torch.cuda.max_memory_allocated(device))


def peak_reserved_mib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return bytes_to_mib(torch.cuda.max_memory_reserved(device))


def reset_peak_memory_stats(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def theoretical_memory_fields(batch_size: int, sequence_length: int, d_model: int, dtype: torch.dtype) -> dict[str, float]:
    attention_matrix_mib = tensor_size_mib((batch_size, sequence_length, sequence_length), dtype)
    return {
        "qkv_input_mib": 3 * tensor_size_mib((batch_size, sequence_length, d_model), dtype),
        "output_mib": tensor_size_mib((batch_size, sequence_length, d_model), dtype),
        "attention_matrix_mib": attention_matrix_mib,
        "dominant_saved_attention_matrix_mib": attention_matrix_mib,
    }


def benchmark_one(
    *,
    implementation: AttentionImplementation,
    batch_size: int,
    sequence_length: int,
    d_model: int,
    dtype: torch.dtype,
    dtype_name: str,
    device: torch.device,
    warmup_steps: int,
    measurement_steps: int,
) -> AttentionBenchmarkResult:
    reset_peak_memory_stats(device)
    attention_fn = make_attention_fn(implementation)
    q, k, v, grad_output = make_inputs(
        batch_size=batch_size,
        sequence_length=sequence_length,
        d_model=d_model,
        dtype=dtype,
        device=device,
    )

    forward_samples: list[float] = []
    backward_samples: list[float] = []
    memory_before_backward_allocated_samples: list[float] = []
    memory_before_backward_reserved_samples: list[float] = []

    for _ in range(warmup_steps):
        output = attention_fn(q, k, v)
        synchronize(device)
        del output

    for _ in range(warmup_steps):
        output = attention_fn(q, k, v)
        synchronize(device)
        output.backward(grad_output)
        synchronize(device)
        clear_input_grads(q, k, v)
        del output

    for _ in range(measurement_steps):
        start = timeit.default_timer()
        output = attention_fn(q, k, v)
        synchronize(device)
        forward_samples.append(timeit.default_timer() - start)
        del output

    for _ in range(measurement_steps):
        clear_input_grads(q, k, v)
        output = attention_fn(q, k, v)
        synchronize(device)
        memory_before_backward_allocated_samples.append(memory_allocated_mib(device))
        memory_before_backward_reserved_samples.append(memory_reserved_mib(device))

        start = timeit.default_timer()
        output.backward(grad_output)
        synchronize(device)
        backward_samples.append(timeit.default_timer() - start)
        del output

    result = AttentionBenchmarkResult(
        implementation=implementation,
        status="ok",
        error="",
        batch_size=batch_size,
        sequence_length=sequence_length,
        d_model=d_model,
        dtype=dtype_name,
        device=str(device),
        warmup_steps=warmup_steps,
        measurement_steps=measurement_steps,
        forward=summarize(forward_samples),
        backward=summarize(backward_samples),
        memory_before_backward_allocated_mib=max(memory_before_backward_allocated_samples, default=0.0),
        memory_before_backward_reserved_mib=max(memory_before_backward_reserved_samples, default=0.0),
        peak_allocated_mib=peak_allocated_mib(device),
        peak_reserved_mib=peak_reserved_mib(device),
        **theoretical_memory_fields(batch_size, sequence_length, d_model, dtype),
    )

    del q, k, v, grad_output
    cleanup_cuda(device)
    return result


def failed_result(
    *,
    implementation: AttentionImplementation,
    batch_size: int,
    sequence_length: int,
    d_model: int,
    dtype: torch.dtype,
    dtype_name: str,
    device: torch.device,
    warmup_steps: int,
    measurement_steps: int,
    exc: BaseException,
) -> AttentionBenchmarkResult:
    return AttentionBenchmarkResult(
        implementation=implementation,
        status="oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "error",
        error=str(exc),
        batch_size=batch_size,
        sequence_length=sequence_length,
        d_model=d_model,
        dtype=dtype_name,
        device=str(device),
        warmup_steps=warmup_steps,
        measurement_steps=measurement_steps,
        forward=summarize([]),
        backward=summarize([]),
        memory_before_backward_allocated_mib=memory_allocated_mib(device),
        memory_before_backward_reserved_mib=memory_reserved_mib(device),
        peak_allocated_mib=peak_allocated_mib(device),
        peak_reserved_mib=peak_reserved_mib(device),
        **theoretical_memory_fields(batch_size, sequence_length, d_model, dtype),
    )


def result_to_dict(result: AttentionBenchmarkResult) -> dict[str, Any]:
    data = asdict(result)
    data["forward"] = asdict(result.forward)
    data["backward"] = asdict(result.backward)
    return data


def flatten_result_for_csv(result: AttentionBenchmarkResult) -> dict[str, Any]:
    data = result_to_dict(result)
    forward = data.pop("forward")
    backward = data.pop("backward")
    return {
        **data,
        **{f"forward_{name}": value for name, value in forward.items()},
        **{f"backward_{name}": value for name, value in backward.items()},
    }


def markdown_table(results: list[AttentionBenchmarkResult]) -> str:
    headers = [
        "implementation",
        "d_model",
        "seq_len",
        "status",
        "fwd mean ms",
        "bwd mean ms",
        "mem before bwd MiB",
        "peak alloc MiB",
        "attn matrix MiB",
        "error",
    ]
    rows: list[list[str]] = []
    for result in results:
        rows.append(
            [
                result.implementation,
                str(result.d_model),
                str(result.sequence_length),
                result.status,
                f"{result.forward.mean_s * 1000:.3f}" if result.status == "ok" else "",
                f"{result.backward.mean_s * 1000:.3f}" if result.status == "ok" else "",
                f"{result.memory_before_backward_allocated_mib:.1f}",
                f"{result.peak_allocated_mib:.1f}",
                f"{result.attention_matrix_mib:.1f}",
                result.error.replace("\n", " ")[:120],
            ]
        )

    widths = [max(len(headers[index]), *(len(row[index]) for row in rows)) for index in range(len(headers))]
    lines = [
        "| " + " | ".join(headers[index].ljust(widths[index]) for index in range(len(headers))) + " |",
        "| " + " | ".join("-" * widths[index] for index in range(len(headers))) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(headers))) + " |")
    return "\n".join(lines) + "\n"


def write_outputs(output_dir: Path, results: list[AttentionBenchmarkResult], args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        output_dir / "pytorch_attention_results.json",
        {
            "experiment": "assignment2_section_4_1_pytorch_attention",
            "settings": {
                "batch_size": args.batch_size,
                "d_models": args.d_models,
                "sequence_lengths": args.sequence_lengths,
                "implementations": args.implementations,
                "warmup_steps": args.warmup_steps,
                "measurement_steps": args.measurement_steps,
                "device": args.device,
                "dtype": args.dtype,
            },
            "results": [result_to_dict(result) for result in results],
        },
    )
    write_csv(output_dir / "pytorch_attention_results.csv", [flatten_result_for_csv(result) for result in results])
    (output_dir / "pytorch_attention_table.md").write_text(markdown_table(results))


def print_result(result: AttentionBenchmarkResult) -> None:
    if result.status == "ok":
        print(
            f"{result.implementation:>8} d_model={result.d_model:>3} seq_len={result.sequence_length:>5} "
            f"forward={result.forward.mean_s * 1000:.3f} ms backward={result.backward.mean_s * 1000:.3f} ms "
            f"mem_before_backward={result.memory_before_backward_allocated_mib:.1f} MiB "
            f"attn_matrix={result.attention_matrix_mib:.1f} MiB"
        )
        return
    print(f"{result.implementation:>8} d_model={result.d_model:>3} seq_len={result.sequence_length:>5} status={result.status} error={result.error}")


def main() -> None:
    args = parse_args()
    apply_smoke_test_defaults(args)
    device = resolve_device(args.device)
    dtype = dtype_from_name(args.dtype)
    initialize_cuda_context(device)
    set_torch_seed(args.seed, device)

    results: list[AttentionBenchmarkResult] = []
    for implementation in args.implementations:
        for d_model in args.d_models:
            for sequence_length in args.sequence_lengths:
                try:
                    result = benchmark_one(
                        implementation=implementation,
                        batch_size=args.batch_size,
                        sequence_length=sequence_length,
                        d_model=d_model,
                        dtype=dtype,
                        dtype_name=args.dtype,
                        device=device,
                        warmup_steps=args.warmup_steps,
                        measurement_steps=args.measurement_steps,
                    )
                except torch.cuda.OutOfMemoryError as exc:
                    result = failed_result(
                        implementation=implementation,
                        batch_size=args.batch_size,
                        sequence_length=sequence_length,
                        d_model=d_model,
                        dtype=dtype,
                        dtype_name=args.dtype,
                        device=device,
                        warmup_steps=args.warmup_steps,
                        measurement_steps=args.measurement_steps,
                        exc=exc,
                    )
                    cleanup_cuda(device)
                    results.append(result)
                    print_result(result)
                    write_outputs(args.output_dir, results, args)
                    if args.stop_on_oom:
                        return
                    continue
                except RuntimeError as exc:
                    result = failed_result(
                        implementation=implementation,
                        batch_size=args.batch_size,
                        sequence_length=sequence_length,
                        d_model=d_model,
                        dtype=dtype,
                        dtype_name=args.dtype,
                        device=device,
                        warmup_steps=args.warmup_steps,
                        measurement_steps=args.measurement_steps,
                        exc=exc,
                    )
                    cleanup_cuda(device)

                results.append(result)
                print_result(result)
                write_outputs(args.output_dir, results, args)

    print(f"Wrote results to {args.output_dir}")


if __name__ == "__main__":
    main()
