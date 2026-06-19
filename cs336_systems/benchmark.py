from __future__ import annotations

import argparse
import math
import statistics
import timeit
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch

import cs336_basics.model as basics_model
from cs336_basics.nn_utils import cross_entropy, softmax
from cs336_basics.optimizer import AdamW as BasicsAdamW
from cs336_systems.experiment_utils import (
    MODEL_SIZES,
    build_transformer_lm,
    dtype_from_name,
    initialize_cuda_context,
    make_autocast_context,
    make_lm_batch,
    parameter_count,
    resolve_device,
    resolve_model_config,
    set_torch_seed,
    synchronize,
    write_csv,
    write_json as write_json_data,
)

StepMode = Literal["forward", "forward-backward", "train"]
_NVTX_ACTIVE = False


@dataclass(frozen=True)
class TimingSummary:
    mean_s: float
    std_s: float
    min_s: float
    max_s: float


@dataclass(frozen=True)
class BenchmarkResult:
    mode: StepMode
    compile: bool
    device: str
    dtype: str
    autocast: bool
    batch_size: int
    context_length: int
    vocab_size: int
    d_model: int
    d_ff: int
    num_layers: int
    num_heads: int
    warmup_steps: int
    measurement_steps: int
    parameter_count: int
    timings: dict[str, TimingSummary]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end benchmark for the cs336_basics Transformer language model.")
    parser.add_argument("--model-size", choices=sorted(MODEL_SIZES), help="Named model size from assignment Table 1.")
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--no-rope", action="store_true", help="Disable RoPE by passing rope_theta=None.")
    parser.add_argument("--mode", choices=["forward", "forward-backward", "train"], default="train")
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measurement-steps", type=int, default=10)
    parser.add_argument("--device", default="cuda", help="Device to benchmark on. Defaults to cuda.")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--autocast", action="store_true", help="Run the forward pass under torch.autocast with --dtype.")
    parser.add_argument("--optimizer", choices=["basics-adamw", "torch-adamw"], default="basics-adamw")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compile", action="store_true", help="Wrap the model in torch.compile before benchmarking.")
    parser.add_argument("--profile-nvtx", action="store_true", help="Add NVTX ranges for command-line Nsight Systems profiling.")
    parser.add_argument("--nvtx-capture-name", default="profile_region", help="Top-level NVTX range name for --capture-range=nvtx.")
    parser.add_argument("--annotate-attention", action="store_true", help="Monkey patch scaled_dot_product_attention with NVTX ranges.")
    parser.add_argument("--cuda-profiler-capture", action="store_true", help="Call cudaProfilerStart/Stop around measurement steps for nsys capture.")
    parser.add_argument("--output-json", type=Path, help="Optional path to write the benchmark result as JSON.")
    parser.add_argument("--output-csv", type=Path, help="Optional path to append one row per timing component as CSV.")
    return parser.parse_args()


def make_nvtx_context(name: str, enabled: bool, *, require_active: bool = True):
    if not enabled or (require_active and not _NVTX_ACTIVE) or not torch.cuda.is_available():
        return nullcontext()
    return torch.cuda.nvtx.range(name)


def install_annotated_attention(enabled: bool) -> None:
    if not enabled:
        return

    def annotated_scaled_dot_product_attention(Q, K, V, mask=None):
        d_k = K.shape[-1]
        with make_nvtx_context("attention_scores_matmul", True):
            attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            with make_nvtx_context("attention_mask", True):
                attention_scores = torch.where(mask, attention_scores, float("-inf"))

        with make_nvtx_context("attention_softmax", True):
            attention_weights = softmax(attention_scores, dim=-1)

        with make_nvtx_context("attention_value_matmul", True):
            return torch.matmul(attention_weights, V)

    basics_model.scaled_dot_product_attention = annotated_scaled_dot_product_attention


def cuda_profiler_start(device: torch.device, enabled: bool) -> None:
    if enabled and device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.cudart().cudaProfilerStart()


def cuda_profiler_stop(device: torch.device, enabled: bool) -> None:
    if enabled and device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.cudart().cudaProfilerStop()


def summarize(samples: list[float]) -> TimingSummary:
    if not samples:
        return TimingSummary(mean_s=0.0, std_s=0.0, min_s=0.0, max_s=0.0)
    return TimingSummary(
        mean_s=statistics.fmean(samples),
        std_s=statistics.stdev(samples) if len(samples) > 1 else 0.0,
        min_s=min(samples),
        max_s=max(samples),
    )


def benchmark(args: argparse.Namespace) -> BenchmarkResult:
    device = resolve_device(args.device)
    initialize_cuda_context(device)
    set_torch_seed(args.seed, device)
    dtype = dtype_from_name(args.dtype)
    model_config = resolve_model_config(args)
    profile_nvtx = getattr(args, "profile_nvtx", False)
    annotate_attention = getattr(args, "annotate_attention", False)
    nvtx_capture_name = getattr(args, "nvtx_capture_name", "profile_region")
    cuda_profiler_capture = getattr(args, "cuda_profiler_capture", False)
    install_annotated_attention(annotate_attention)

    model = build_transformer_lm(
        config=model_config,
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        rope_theta=None if args.no_rope else args.rope_theta,
        device=device,
        dtype=None if args.autocast else dtype,
        compile_model=args.compile,
    )

    # print("model parameter dtypes:", {p.dtype for p in model.parameters()})

    optimizer_cls = BasicsAdamW if args.optimizer == "basics-adamw" else torch.optim.AdamW
    optimizer = optimizer_cls(model.parameters(), lr=args.learning_rate)

    inputs, targets = make_lm_batch(vocab_size=args.vocab_size, batch_size=args.batch_size, context_length=args.context_length, device=device)
    timings: dict[str, list[float]] = {"total": [], "forward": [], "loss": [], "backward": [], "optimizer": []}

    def zero_grad() -> None:
        optimizer.zero_grad(set_to_none=True)

    def run_step(record: bool) -> None:
        global _NVTX_ACTIVE
        if args.mode != "forward":
            zero_grad()
        synchronize(device)
        total_start = timeit.default_timer()

        previous_nvtx_active = _NVTX_ACTIVE
        _NVTX_ACTIVE = profile_nvtx and record
        synchronize(device)
        try:
            forward_start = timeit.default_timer()
            with make_nvtx_context("forward", profile_nvtx), make_autocast_context(device, dtype, args.autocast):
                logits = model(inputs)
                synchronize(device)
            forward_end = timeit.default_timer()

            loss_start = loss_end = forward_end
            backward_start = backward_end = forward_end
            optimizer_start = optimizer_end = forward_end

            if args.mode in {"forward-backward", "train"}:
                loss_start = timeit.default_timer()
                with make_nvtx_context("loss", profile_nvtx):
                    loss = cross_entropy(logits, targets)
                    synchronize(device)
                loss_end = timeit.default_timer()

                backward_start = loss_end
                with make_nvtx_context("backward", profile_nvtx):
                    loss.backward()
                    synchronize(device)
                backward_end = timeit.default_timer()

            if args.mode == "train":
                optimizer_start = timeit.default_timer()
                with make_nvtx_context("optimizer", profile_nvtx):
                    optimizer.step()
                    synchronize(device)
                optimizer_end = timeit.default_timer()
        finally:
            _NVTX_ACTIVE = previous_nvtx_active

        total_end = timeit.default_timer()

        if record:
            timings["total"].append(total_end - total_start)
            timings["forward"].append(forward_end - forward_start)
            if args.mode in {"forward-backward", "train"}:
                timings["loss"].append(loss_end - loss_start)
                timings["backward"].append(backward_end - backward_start)
            if args.mode == "train":
                timings["optimizer"].append(optimizer_end - optimizer_start)

    model.train(args.mode != "forward")
    profile_context = make_nvtx_context(nvtx_capture_name, profile_nvtx, require_active=False)
    if args.mode == "forward":
        with torch.no_grad():
            for _ in range(args.warmup_steps):
                run_step(record=False)
            cuda_profiler_start(device, cuda_profiler_capture)
            try:
                with profile_context:
                    for _ in range(args.measurement_steps):
                        run_step(record=True)
            finally:
                cuda_profiler_stop(device, cuda_profiler_capture)
    else:
        for _ in range(args.warmup_steps):
            run_step(record=False)
        cuda_profiler_start(device, cuda_profiler_capture)
        try:
            with profile_context:
                for _ in range(args.measurement_steps):
                    run_step(record=True)
        finally:
            cuda_profiler_stop(device, cuda_profiler_capture)

    summarized = {name: summarize(values) for name, values in timings.items() if values}
    return BenchmarkResult(
        mode=args.mode,
        compile=args.compile,
        device=str(device),
        dtype=str(dtype).removeprefix("torch."),
        autocast=args.autocast,
        batch_size=args.batch_size,
        context_length=args.context_length,
        vocab_size=args.vocab_size,
        warmup_steps=args.warmup_steps,
        measurement_steps=args.measurement_steps,
        parameter_count=parameter_count(model),
        timings=summarized,
        **model_config,
    )


def result_to_dict(result: BenchmarkResult) -> dict[str, Any]:
    data = asdict(result)
    data["timings"] = {name: asdict(summary) for name, summary in result.timings.items()}
    return data


def print_result(result: BenchmarkResult) -> None:
    print(
        f"mode={result.mode} compile={result.compile} device={result.device} dtype={result.dtype} autocast={result.autocast} "
        f"batch={result.batch_size} context={result.context_length} params={result.parameter_count:,}"
    )
    for name, summary in result.timings.items():
        print(
            f"{name:>9}: mean={summary.mean_s * 1000:.3f} ms "
            f"std={summary.std_s * 1000:.3f} ms min={summary.min_s * 1000:.3f} ms max={summary.max_s * 1000:.3f} ms"
        )


def write_json(path: Path, result: BenchmarkResult) -> None:
    write_json_data(path, result_to_dict(result))


def append_csv(path: Path, result: BenchmarkResult) -> None:
    row_base = result_to_dict(result)
    timings = row_base.pop("timings")
    rows = [{**row_base, "component": component, **summary} for component, summary in timings.items()]
    write_csv(path, rows, append=True)


def main() -> None:
    args = parse_args()
    result = benchmark(args)
    print_result(result)
    if args.output_json:
        write_json(args.output_json, result)
    if args.output_csv:
        append_csv(args.output_csv, result)


if __name__ == "__main__":
    main()
