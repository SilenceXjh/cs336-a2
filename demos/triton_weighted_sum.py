"""Triton weighted-sum example from CS336 Assignment 2, Section 4.2.1.

The operation is equivalent to:

    y = (x * weight).sum(dim=-1)

where x has shape [..., D] and weight has shape [D].  The Triton kernels below
show the same forward and backward structure used later for tiled attention
kernels: each program instance owns a tile of rows, moves block pointers across
the last dimension, and writes partial reductions where cross-program reduction
would otherwise be required.

这个文件故意写得比生产代码啰嗦一些，用来展示 Triton 的几个基本概念：

1. PyTorch tensor 传入 Triton kernel 后，在 kernel 里看到的是指针和 stride。
2. 一个 Triton program instance 类似一个 CUDA thread block，负责一小块 tile。
3. block pointer 用来描述“从大 tensor 里取哪一块矩形区域”。
4. 自定义 Triton op 想接入 autograd，需要手写 torch.autograd.Function。
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from einops import rearrange


def weighted_sum_reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Pure PyTorch reference implementation."""
    # x:      [..., D]
    # weight: [D]
    # PyTorch 会把 weight broadcast 到 x 的最后一维，然后沿最后一维求和。
    return (weight * x).sum(dim=-1)


@triton.jit
def weighted_sum_fwd(
    x_ptr,
    weight_ptr,
    output_ptr,
    x_stride_row,
    x_stride_dim,
    weight_stride_dim,
    output_stride_row,
    NUM_ROWS,
    D,
    ROWS_TILE_SIZE: tl.constexpr,
    D_TILE_SIZE: tl.constexpr,
):
    # Triton kernel 不能直接操作 Python/PyTorch 对象。
    # 进入 @triton.jit 后，x_ptr/weight_ptr/output_ptr 是 GPU 内存指针；
    # stride、NUM_ROWS、D 等信息需要从 Python 端显式传进来。

    # launch grid 是一维的：
    #   grid = (ceil(NUM_ROWS / ROWS_TILE_SIZE),)
    #
    # tl.program_id(0) 返回当前 program instance 在第 0 个 grid 维度上的编号。
    # 如果 row_tile_idx == 3，说明当前 program 负责第 3 块 row tile。
    row_tile_idx = tl.program_id(0)

    # x_block_ptr 描述当前 program 要读取的 x tile：
    #
    #   起始行 = row_tile_idx * ROWS_TILE_SIZE
    #   起始列 = 0
    #   tile shape = [ROWS_TILE_SIZE, D_TILE_SIZE]
    #
    # 它不是实际数据，而是一个“如何从 x_ptr 取块”的描述。
    x_block_ptr = tl.make_block_ptr(
        x_ptr,
        shape=(NUM_ROWS, D),
        strides=(x_stride_row, x_stride_dim),
        offsets=(row_tile_idx * ROWS_TILE_SIZE, 0),
        block_shape=(ROWS_TILE_SIZE, D_TILE_SIZE),
        order=(1, 0),
    )

    # weight 是一维向量。每次循环读取一段长度 D_TILE_SIZE 的 weight tile。
    weight_block_ptr = tl.make_block_ptr(
        weight_ptr,
        shape=(D,),
        strides=(weight_stride_dim,),
        offsets=(0,),
        block_shape=(D_TILE_SIZE,),
        order=(0,),
    )

    # output 是一维 flat buffer，长度是 NUM_ROWS。
    # 每个 row 对应一个 scalar 输出。
    output_block_ptr = tl.make_block_ptr(
        output_ptr,
        shape=(NUM_ROWS,),
        strides=(output_stride_row,),
        offsets=(row_tile_idx * ROWS_TILE_SIZE,),
        block_shape=(ROWS_TILE_SIZE,),
        order=(0,),
    )

    # 当前 program 会负责 ROWS_TILE_SIZE 行。
    # output[k] 累积的是当前 tile 第 k 行的 dot product 结果。
    # 用 float32 累加通常比用低精度累加更稳定。
    output = tl.zeros((ROWS_TILE_SIZE,), dtype=tl.float32)

    # D 维可能很长，不能一次全读进一个 tile。
    # 所以沿着 D 维分块循环：每次处理 D_TILE_SIZE 个 feature。
    for _ in range(tl.cdiv(D, D_TILE_SIZE)):
        # boundary_check 告诉 Triton 对哪些 block 维度做越界保护。
        # 这里 x 是二维 tile，所以检查第 0 维 rows 和第 1 维 D。
        # 如果最后一个 tile 越界，就用 0 padding，这样不会影响 sum。
        row = tl.load(x_block_ptr, boundary_check=(0, 1), padding_option="zero")
        weight = tl.load(weight_block_ptr, boundary_check=(0,), padding_option="zero")

        # row shape:    [ROWS_TILE_SIZE, D_TILE_SIZE]
        # weight shape: [D_TILE_SIZE]
        #
        # weight[None, :] 把 weight 变成 [1, D_TILE_SIZE]，
        # 从而可以 broadcast 到每一行。
        #
        # tl.sum(..., axis=1) 沿 D_TILE_SIZE 这一维求和，
        # 得到 [ROWS_TILE_SIZE]，也就是每一行的局部 dot product。
        output += tl.sum(row * weight[None, :], axis=1)

        # 当前 D tile 算完后，把 block pointer 向右移动 D_TILE_SIZE 列。
        # x 是二维，所以 advance 参数是 (row_delta, col_delta)。
        x_block_ptr = x_block_ptr.advance((0, D_TILE_SIZE))
        weight_block_ptr = weight_block_ptr.advance((D_TILE_SIZE,))

    # 把当前 row tile 的最终结果写回 output。
    # output 是一维，所以只需要检查 rows 这一维是否越界。
    tl.store(output_block_ptr, output, boundary_check=(0,))


@triton.jit
def weighted_sum_backward(
    x_ptr,
    weight_ptr,
    grad_output_ptr,
    grad_x_ptr,
    partial_grad_weight_ptr,
    stride_xr,
    stride_xd,
    stride_wd,
    stride_gr,
    stride_gxr,
    stride_gxd,
    stride_gwb,
    stride_gwd,
    NUM_ROWS,
    D,
    ROWS_TILE_SIZE: tl.constexpr,
    D_TILE_SIZE: tl.constexpr,
):
    # backward 的输入是 grad_output = dL / dy。
    #
    # forward:
    #   y_i = sum_j x_ij * w_j
    #
    # 所以：
    #   dL/dx_ij = dL/dy_i * w_j
    #   dL/dw_j  = sum_i x_ij * dL/dy_i
    #
    # grad_x 可以由每个 row tile 独立写出。
    # grad_weight 需要跨所有 rows 求和，所以这里先写 partial_grad_weight，
    # 再在 Python 端用 torch.sum 做最后一次跨 tile reduction。
    row_tile_idx = tl.program_id(0)
    n_row_tiles = tl.num_programs(0)

    # 当前 row tile 对应的 grad_output，shape [ROWS_TILE_SIZE]。
    grad_output_block_ptr = tl.make_block_ptr(
        grad_output_ptr,
        shape=(NUM_ROWS,),
        strides=(stride_gr,),
        offsets=(row_tile_idx * ROWS_TILE_SIZE,),
        block_shape=(ROWS_TILE_SIZE,),
        order=(0,),
    )

    # 当前 row tile 对应的 x tile。
    # backward 计算 grad_weight 时需要用到原始 x。
    x_block_ptr = tl.make_block_ptr(
        x_ptr,
        shape=(NUM_ROWS, D),
        strides=(stride_xr, stride_xd),
        offsets=(row_tile_idx * ROWS_TILE_SIZE, 0),
        block_shape=(ROWS_TILE_SIZE, D_TILE_SIZE),
        order=(1, 0),
    )

    # 当前 D tile 对应的一段 weight。
    # backward 计算 grad_x 时需要用到原始 weight。
    weight_block_ptr = tl.make_block_ptr(
        weight_ptr,
        shape=(D,),
        strides=(stride_wd,),
        offsets=(0,),
        block_shape=(D_TILE_SIZE,),
        order=(0,),
    )

    # grad_x 的写入位置，shape 和 x 一样是 [NUM_ROWS, D]。
    grad_x_block_ptr = tl.make_block_ptr(
        grad_x_ptr,
        shape=(NUM_ROWS, D),
        strides=(stride_gxr, stride_gxd),
        offsets=(row_tile_idx * ROWS_TILE_SIZE, 0),
        block_shape=(ROWS_TILE_SIZE, D_TILE_SIZE),
        order=(1, 0),
    )

    # partial_grad_weight 的 shape 是 [n_row_tiles, D]。
    # 每个 row tile 只写自己这一行：
    #
    #   partial_grad_weight[row_tile_idx, :]
    #
    # 最后 Python 端对第 0 维求和，得到真正的 grad_weight。
    partial_grad_weight_block_ptr = tl.make_block_ptr(
        partial_grad_weight_ptr,
        shape=(n_row_tiles, D),
        strides=(stride_gwb, stride_gwd),
        offsets=(row_tile_idx, 0),
        block_shape=(1, D_TILE_SIZE),
        order=(1, 0),
    )

    # grad_output 在 D 维循环中不变，所以提前 load 一次即可。
    grad_output = tl.load(grad_output_block_ptr, boundary_check=(0,), padding_option="zero")

    for _ in range(tl.cdiv(D, D_TILE_SIZE)):
        # dL/dx_ij = dL/dy_i * w_j
        #
        # grad_output[:, None]: [ROWS_TILE_SIZE, 1]
        # weight[None, :]:      [1, D_TILE_SIZE]
        # broadcast 后得到当前 x tile 的 grad_x。
        weight = tl.load(weight_block_ptr, boundary_check=(0,), padding_option="zero")
        grad_x_row = grad_output[:, None] * weight[None, :]
        tl.store(grad_x_block_ptr, grad_x_row, boundary_check=(0, 1))

        # dL/dw_j = sum_i x_ij * dL/dy_i
        #
        # 当前 program 只能看到一个 row tile，所以这里只对这个 tile 内的 rows 求和。
        # 得到的 grad_weight_row 是局部贡献，shape [1, D_TILE_SIZE]。
        row = tl.load(x_block_ptr, boundary_check=(0, 1), padding_option="zero")
        grad_weight_row = tl.sum(row * grad_output[:, None], axis=0, keep_dims=True)
        tl.store(partial_grad_weight_block_ptr, grad_weight_row, boundary_check=(1,))

        # 所有和 D 维有关的 block pointer 都向右移动一个 D tile。
        x_block_ptr = x_block_ptr.advance((0, D_TILE_SIZE))
        weight_block_ptr = weight_block_ptr.advance((D_TILE_SIZE,))
        partial_grad_weight_block_ptr = partial_grad_weight_block_ptr.advance((0, D_TILE_SIZE))
        grad_x_block_ptr = grad_x_block_ptr.advance((0, D_TILE_SIZE))


class WeightedSumFunc(torch.autograd.Function):
    """Autograd bridge for the Triton weighted-sum kernels.

    PyTorch autograd 只知道如何对 PyTorch 自带 op 自动求导。
    这里 forward/backward 都是我们自己写的 Triton kernel，所以需要通过
    torch.autograd.Function 告诉 PyTorch：

    - forward 收到 x 和 weight 时该怎么计算 y。
    - backward 收到 grad_out 时该怎么计算 grad_x 和 grad_weight。
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # 原始输入支持任意前缀维度：
        #
        #   x shape = [..., D]
        #
        # 例如 smoke test 里是 [3, 5, 37]。
        # Triton kernel 为了简单，只处理二维 [NUM_ROWS, D]。
        # 所以这里把前缀维度展平成 NUM_ROWS = 3 * 5。
        d_model = x.shape[-1]
        output_dims = x.shape[:-1]
        input_shape = x.shape

        # rearrange 后：
        #
        #   [3, 5, 37] -> [15, 37]
        #
        # contiguous 很重要：本示例的 stride 假设来自一个连续二维 tensor。
        x = rearrange(x, "... d -> (...) d").contiguous()

        # 做一些简单的输入检查。真实生产代码里通常还会检查 dtype、device 等。
        if weight.ndim != 1 or weight.shape[0] != d_model:
            raise ValueError(f"Expected weight shape ({d_model},), got {tuple(weight.shape)}")
        if not x.is_cuda or not weight.is_cuda:
            raise ValueError("Expected CUDA tensors")
        if not weight.is_contiguous():
            weight = weight.contiguous()

        # backward 只会收到 grad_out。
        # 但 grad_x/grad_weight 的公式还需要 forward 的 x 和 weight，
        # 所以必须把它们存在 ctx 里。
        ctx.save_for_backward(x, weight)
        ctx.input_shape = input_shape

        # 这两个 tile size 是编译期常量，也就是 tl.constexpr。
        #
        # ROWS_TILE_SIZE = 每个 program 处理多少行。
        # D_TILE_SIZE    = 每次沿最后一维处理多少列。
        #
        # PDF 示例选择 roughly 16 次循环扫完 D 维：
        #   D_TILE_SIZE ~= next_power_of_2(D) / 16
        ctx.rows_tile_size = 16
        ctx.d_tile_size = max(1, triton.next_power_of_2(d_model) // 16)

        # 输出逻辑形状是 output_dims，例如 [3, 5]。
        # 但 kernel 会把输出当成一维 [NUM_ROWS] 写，所以这里先创建 flat buffer。
        # 写完后再 view 回 output_dims。
        n_rows = x.shape[0]
        y = torch.empty((n_rows,), device=x.device, dtype=x.dtype)

        # Triton kernel launch 语法：
        #
        #   kernel[grid](args...)
        #
        # 这里 grid 是一维：
        #   ceil(n_rows / rows_tile_size)
        #
        # 如果 n_rows=15, rows_tile_size=16，那么只需要 1 个 program。
        # 如果 n_rows=100, rows_tile_size=16，那么需要 7 个 program。
        weighted_sum_fwd[(triton.cdiv(n_rows, ctx.rows_tile_size),)](
            x,
            weight,
            y,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            y.stride(0),
            NUM_ROWS=n_rows,
            D=d_model,
            ROWS_TILE_SIZE=ctx.rows_tile_size,
            D_TILE_SIZE=ctx.d_tile_size,
        )

        return y.view(output_dims)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # backward 的返回值必须和 forward 的输入一一对应：
        #
        #   forward(ctx, x, weight)
        #
        # 所以 backward 必须返回：
        #
        #   grad_x, grad_weight
        x, weight = ctx.saved_tensors
        rows_tile_size = ctx.rows_tile_size
        d_tile_size = ctx.d_tile_size
        n_rows, d_model = x.shape

        # grad_out 的逻辑形状是 output_dims，例如 [3, 5]。
        # kernel 期望一维 [NUM_ROWS]，所以这里也展平成 flat buffer。
        grad_out = grad_out.contiguous().view(-1)

        # partial_grad_weight 是为跨 program reduction 准备的临时 buffer：
        #
        #   shape = [n_row_tiles, D]
        #
        # 每个 Triton program 写一行局部 grad_weight。
        # kernel 结束后，Python 端 sum(dim=0) 得到最终 grad_weight。
        partial_grad_weight = torch.empty(
            (triton.cdiv(n_rows, rows_tile_size), d_model),
            device=x.device,
            dtype=x.dtype,
        )

        # grad_x 和展平后的 x 一样，先是 [NUM_ROWS, D]。
        # 返回给 PyTorch 前会 view 回原始 input_shape。
        grad_x = torch.empty_like(x)

        weighted_sum_backward[(triton.cdiv(n_rows, rows_tile_size),)](
            x,
            weight,
            grad_out,
            grad_x,
            partial_grad_weight,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            grad_out.stride(0),
            grad_x.stride(0),
            grad_x.stride(1),
            partial_grad_weight.stride(0),
            partial_grad_weight.stride(1),
            NUM_ROWS=n_rows,
            D=d_model,
            ROWS_TILE_SIZE=rows_tile_size,
            D_TILE_SIZE=d_tile_size,
        )

        # 把所有 row tile 对 weight 的局部梯度加起来：
        #
        #   [n_row_tiles, D] -> [D]
        grad_weight = partial_grad_weight.sum(dim=0)

        return grad_x.view(ctx.input_shape), grad_weight


# 暴露一个类似 torch.nn.functional.xxx 的函数接口。
# 用户调用 weighted_sum(x, weight) 时，实际会进入 WeightedSumFunc.forward。
weighted_sum = WeightedSumFunc.apply


def _smoke_test() -> None:
    # 简单正确性测试：和纯 PyTorch reference 比较 forward 和 backward。
    if not torch.cuda.is_available():
        raise RuntimeError("This demo requires a CUDA GPU because it launches Triton kernels.")

    torch.manual_seed(0)
    x = torch.randn(3, 5, 37, device="cuda", requires_grad=True)
    weight = torch.randn(37, device="cuda", requires_grad=True)

    ref_x = x.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True)

    y = weighted_sum(x, weight)
    y_ref = weighted_sum_reference(ref_x, ref_weight)

    torch.testing.assert_close(y, y_ref)

    grad = torch.randn_like(y)
    y.backward(grad)
    y_ref.backward(grad)

    torch.testing.assert_close(x.grad, ref_x.grad)
    torch.testing.assert_close(weight.grad, ref_weight.grad)
    print("weighted_sum Triton forward/backward smoke test passed")


if __name__ == "__main__":
    _smoke_test()
