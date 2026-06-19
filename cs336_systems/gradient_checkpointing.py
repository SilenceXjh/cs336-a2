from __future__ import annotations

import argparse
import timeit
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_systems.experiment_utils import (
    MODEL_SIZES,
    build_transformer_lm,
    bytes_to_gib,
    cleanup_cuda,
    dtype_from_name,
    make_autocast_context,
    make_lm_batch,
    parameter_count,
    resolve_device as resolve_experiment_device,
    set_torch_seed,
    synchronize,
    write_csv,
    write_json,
)


DEFAULT_OUTPUT_DIR = Path("results/gradient_checkpointing")


@dataclass(frozen=True)
class CheckpointRunResult:
    status: str
    error: str
    model_size: str
    checkpoint_block_size: int
    checkpoint_label: str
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
    parameter_count: int
    baseline_allocated_gib: float
    peak_allocated_gib: float
    peak_reserved_gib: float
    extra_allocated_gib: float
    elapsed_s: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep non-nested activation checkpointing block sizes for CS336 Assignment 2 Section 3."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-size", choices=sorted(MODEL_SIZES), default="xl")
    parser.add_argument("--checkpoint-block-sizes", nargs="+", type=int, default=[0, 1, 2, 4, 8, 16, 32])
    parser.add_argument("--device", default="auto", help='Use "auto", "cuda", or "cpu". Peak memory profiling requires CUDA.')
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--autocast", action="store_true", help="Run forward under torch.autocast with --dtype.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--include-optimizer-step", action="store_true")
    parser.add_argument("--compile-layers", action="store_true", help="Compile each Transformer block before checkpointing.")
    parser.add_argument("--smoke-test", action="store_true", help="Use a small model/context to validate the script quickly.")
    return parser.parse_args()


def apply_smoke_test_defaults(args: argparse.Namespace) -> None:
    if not args.smoke_test:
        return
    args.model_size = "small"
    args.batch_size = 2
    args.context_length = 128
    args.checkpoint_block_sizes = [0, 1, 2, 4]


def validate_args(args: argparse.Namespace) -> None:
    invalid_block_sizes = [size for size in args.checkpoint_block_sizes if size < 0]
    if invalid_block_sizes:
        raise SystemExit(f"Checkpoint block sizes must be non-negative; got {invalid_block_sizes}.")
    if args.autocast and args.dtype == "float32":
        raise SystemExit("CUDA autocast is only useful here with --dtype float16 or --dtype bfloat16.")


def resolve_device(name: str) -> torch.device:
    return resolve_experiment_device(
        name,
        require_cuda=True,
        cuda_required_message="Gradient-checkpointing peak memory profiling requires CUDA. Pass --device cuda on a GPU machine.",
    )


def make_model(args: argparse.Namespace, device: torch.device) -> BasicsTransformerLM:
    return build_transformer_lm(
        config=MODEL_SIZES[args.model_size],
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        rope_theta=None if args.no_rope else args.rope_theta,
        device=device,
        compile_layers=args.compile_layers,
    )


def checkpoint_label(block_size: int) -> str:
    return "none" if block_size == 0 else f"{block_size}_block_chunks"


def forward_with_checkpointing(
    model: BasicsTransformerLM,
    input_ids: torch.Tensor,
    checkpoint_block_size: int,
    *,
    use_reentrant: bool = False,
) -> torch.Tensor:
    x = model.token_embeddings(input_ids)

    if checkpoint_block_size == 0:
        for layer in model.layers:
            x = layer(x)
    else:
        for start in range(0, len(model.layers), checkpoint_block_size):
            end = min(start + checkpoint_block_size, len(model.layers))

            def run_chunk(hidden: torch.Tensor, *, start: int = start, end: int = end) -> torch.Tensor:
                for layer in model.layers[start:end]:
                    hidden = layer(hidden)
                return hidden

            x = checkpoint(run_chunk, x, use_reentrant=use_reentrant)

    x = model.ln_final(x)
    return model.lm_head(x)


def make_batch(args: argparse.Namespace, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return make_lm_batch(vocab_size=args.vocab_size, batch_size=args.batch_size, context_length=args.context_length, device=device)


def run_one(args: argparse.Namespace, device: torch.device, checkpoint_block_size: int) -> CheckpointRunResult:
    set_torch_seed(args.seed, device)
    dtype = dtype_from_name(args.dtype)
    model_config = MODEL_SIZES[args.model_size]

    model = make_model(args, device)
    if not args.autocast:
        model = model.to(dtype=dtype)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate) if args.include_optimizer_step else None
    inputs, targets = make_batch(args, device)

    synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline_allocated = torch.cuda.memory_allocated(device)

    start_s = timeit.default_timer()
    model.train()
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    with make_autocast_context(device, dtype, args.autocast):
        logits = forward_with_checkpointing(model, inputs, checkpoint_block_size)
        loss = cross_entropy(logits, targets)
    loss.backward()
    if optimizer is not None:
        optimizer.step()
    synchronize(device)
    elapsed_s = timeit.default_timer() - start_s

    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    result = CheckpointRunResult(
        status="ok",
        error="",
        model_size=args.model_size,
        checkpoint_block_size=checkpoint_block_size,
        checkpoint_label=checkpoint_label(checkpoint_block_size),
        device=str(device),
        dtype=args.dtype,
        autocast=args.autocast,
        batch_size=args.batch_size,
        context_length=args.context_length,
        vocab_size=args.vocab_size,
        parameter_count=parameter_count(model),
        baseline_allocated_gib=bytes_to_gib(baseline_allocated),
        peak_allocated_gib=bytes_to_gib(peak_allocated),
        peak_reserved_gib=bytes_to_gib(peak_reserved),
        extra_allocated_gib=bytes_to_gib(peak_allocated - baseline_allocated),
        elapsed_s=elapsed_s,
        **model_config,
    )

    del loss, logits, inputs, targets, optimizer, model
    cleanup_cuda(device)
    return result


def failed_result(
    args: argparse.Namespace,
    device: torch.device,
    checkpoint_block_size: int,
    exc: BaseException,
) -> CheckpointRunResult:
    model_config = MODEL_SIZES[args.model_size]
    return CheckpointRunResult(
        status="error",
        error=str(exc),
        model_size=args.model_size,
        checkpoint_block_size=checkpoint_block_size,
        checkpoint_label=checkpoint_label(checkpoint_block_size),
        device=str(device),
        dtype=args.dtype,
        autocast=args.autocast,
        batch_size=args.batch_size,
        context_length=args.context_length,
        vocab_size=args.vocab_size,
        parameter_count=0,
        baseline_allocated_gib=0.0,
        peak_allocated_gib=0.0,
        peak_reserved_gib=0.0,
        extra_allocated_gib=0.0,
        elapsed_s=0.0,
        **model_config,
    )


def markdown_table(results: list[CheckpointRunResult]) -> str:
    lines = [
        "| checkpoint block size | status | peak allocated GiB | extra allocated GiB | peak reserved GiB | elapsed s | error |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in results:
        error = row.error.replace("\n", " ")[:180]
        lines.append(
            f"| {row.checkpoint_block_size} | {row.status} | {row.peak_allocated_gib:.2f} | "
            f"{row.extra_allocated_gib:.2f} | {row.peak_reserved_gib:.2f} | {row.elapsed_s:.3f} | {error} |"
        )
    return "\n".join(lines) + "\n"


def writeup_snippets(results: list[CheckpointRunResult], args: argparse.Namespace) -> str:
    ok_results = [row for row in results if row.status == "ok" and row.checkpoint_block_size != 0]
    best = min(ok_results, key=lambda row: row.peak_allocated_gib) if ok_results else None
    lines = [
        "## Gradient Checkpointing Section 3(b)",
        "",
        f"- Config: `{args.model_size}`, batch size `{args.batch_size}`, context length `{args.context_length}`, dtype `{args.dtype}`, autocast `{args.autocast}`.",
        "- The script measures a forward+loss+backward pass by default; pass `--include-optimizer-step` only if you explicitly want optimizer-state allocation included.",
    ]
    if best is not None:
        lines.append(
            f"- Best non-nested checkpoint block size in this sweep: `{best.checkpoint_block_size}`, "
            f"with peak allocated memory `{best.peak_allocated_gib:.2f} GiB`."
        )
    lines.extend(["", markdown_table(results)])
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    apply_smoke_test_defaults(args)
    validate_args(args)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"writing gradient-checkpointing sweep to {args.output_dir}; "
        f"model={args.model_size} batch={args.batch_size} context={args.context_length} sizes={args.checkpoint_block_sizes}",
        flush=True,
    )

    results: list[CheckpointRunResult] = []
    for block_size in args.checkpoint_block_sizes:
        print(f"running checkpoint_block_size={block_size}", flush=True)
        try:
            result = run_one(args, device, block_size)
            print(
                f"  peak_allocated={result.peak_allocated_gib:.2f} GiB "
                f"extra={result.extra_allocated_gib:.2f} GiB elapsed={result.elapsed_s:.3f}s",
                flush=True,
            )
        except RuntimeError as exc:
            result = failed_result(args, device, block_size, exc)
            print(f"  failed: {result.error}", flush=True)
            cleanup_cuda(device)
        results.append(result)

    rows = [asdict(row) for row in results]
    write_json(args.output_dir / "gradient_checkpointing_results.json", rows)
    write_csv(args.output_dir / "gradient_checkpointing_results.csv", rows)
    (args.output_dir / "gradient_checkpointing_table.md").write_text(markdown_table(results))
    (args.output_dir / "writeup_snippets.md").write_text(writeup_snippets(results, args))

    print(f"wrote {args.output_dir / 'gradient_checkpointing_table.md'}", flush=True)
    print(f"wrote {args.output_dir / 'writeup_snippets.md'}", flush=True)


if __name__ == "__main__":
    main()
