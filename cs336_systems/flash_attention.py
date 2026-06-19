from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


def _causal_masked_scores(scores: torch.Tensor, is_causal: bool) -> torch.Tensor:
    if not is_causal:
        return scores

    n_queries, n_keys = scores.shape[-2:]
    query_idx = torch.arange(n_queries, device=scores.device)
    key_idx = torch.arange(n_keys, device=scores.device)
    mask = query_idx[..., None] >= key_idx[None, :]
    return torch.where(mask, scores, torch.full((), -1e6, device=scores.device, dtype=scores.dtype))


def _flash_attention_forward_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    q_tile_size: int = 16,
    k_tile_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, n_queries, d = q.shape
    n_keys = k.shape[1]
    scale = 1.0 / math.sqrt(d)

    output = torch.empty_like(q)
    lse = torch.empty((batch_size, n_queries), device=q.device, dtype=torch.float32)

    for q_start in range(0, n_queries, q_tile_size):
        q_end = min(q_start + q_tile_size, n_queries)
        q_tile = q[:, q_start:q_end, :]

        acc = torch.zeros((batch_size, q_end - q_start, d), device=q.device, dtype=torch.float32)
        row_max = torch.full((batch_size, q_end - q_start), -torch.inf, device=q.device, dtype=torch.float32)
        row_sum = torch.zeros((batch_size, q_end - q_start), device=q.device, dtype=torch.float32)

        for k_start in range(0, n_keys, k_tile_size):
            k_end = min(k_start + k_tile_size, n_keys)
            k_tile = k[:, k_start:k_end, :]
            v_tile = v[:, k_start:k_end, :]

            scores = torch.matmul(q_tile.float(), k_tile.float().transpose(-2, -1)) * scale
            if is_causal:
                query_idx = torch.arange(q_start, q_end, device=q.device)
                key_idx = torch.arange(k_start, k_end, device=q.device)
                scores = torch.where(query_idx[None, :, None] >= key_idx[None, None, :], scores, -1e6)

            new_row_max = torch.maximum(row_max, scores.max(dim=-1).values)
            old_scale = torch.exp(row_max - new_row_max)
            probs = torch.exp(scores - new_row_max[..., None])

            row_sum = old_scale * row_sum + probs.sum(dim=-1)
            acc = old_scale[..., None] * acc + torch.matmul(probs.to(v_tile.dtype), v_tile).float()
            row_max = new_row_max

        output[:, q_start:q_end, :] = (acc / row_sum[..., None]).to(output.dtype)
        lse[:, q_start:q_end] = row_max + torch.log(row_sum)

    return output, lse


def _flash_attention_backward_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    grad_o: torch.Tensor,
    lse: torch.Tensor,
    is_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d = q.shape[-1]
    scale = 1.0 / math.sqrt(d)

    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    scores = _causal_masked_scores(scores, is_causal)
    p = torch.exp(scores - lse[..., None])

    d_vec = (o.float() * grad_o.float()).sum(dim=-1)
    grad_v = torch.matmul(p.transpose(-2, -1).to(grad_o.dtype), grad_o)
    grad_p = torch.matmul(grad_o.float(), v.float().transpose(-2, -1))
    grad_s = p * (grad_p - d_vec[..., None])
    grad_q = torch.matmul(grad_s, k.float()) * scale
    grad_k = torch.matmul(grad_s.transpose(-2, -1), q.float()) * scale

    return grad_q.to(q.dtype), grad_k.to(k.dtype), grad_v.to(v.dtype)


@triton.jit
def flash_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    L_ptr,
    stride_qb,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vk,
    stride_vd,
    stride_ob,
    stride_oq,
    stride_od,
    stride_lb,
    stride_lq,
    N_QUERIES,
    N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    q_offsets = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
    k_offsets = tl.arange(0, K_TILE_SIZE)

    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
    acc = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    row_max = tl.full((Q_TILE_SIZE,), -float("inf"), dtype=tl.float32)
    row_sum = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)

    for _ in range(0, tl.cdiv(N_KEYS, K_TILE_SIZE)):
        k = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        v = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

        scores = tl.dot(q, tl.trans(k)) * scale
        if is_causal:
            scores = tl.where(q_offsets[:, None] >= k_offsets[None, :], scores, scores + (-1.0e6))

        new_row_max = tl.maximum(row_max, tl.max(scores, axis=1))
        old_scale = tl.exp(row_max - new_row_max)
        p = tl.exp(scores - new_row_max[:, None])

        row_sum = row_sum * old_scale + tl.sum(p, axis=1)
        acc = acc * old_scale[:, None] + tl.dot(p.to(V_block_ptr.type.element_ty), v)
        row_max = new_row_max

        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))
        k_offsets += K_TILE_SIZE

    o = acc / row_sum[:, None]
    lse = row_max + tl.log(row_sum)

    tl.store(O_block_ptr, o.to(O_block_ptr.type.element_ty), boundary_check=(0, 1))
    tl.store(L_block_ptr, lse, boundary_check=(0,))


class FlashAttentionPytorchFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = False) -> torch.Tensor:
        o, lse = _flash_attention_forward_torch(q, k, v, is_causal)
        ctx.save_for_backward(lse, q, k, v, o)
        ctx.is_causal = is_causal
        return o

    @staticmethod
    def backward(ctx, grad_o: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        lse, q, k, v, o = ctx.saved_tensors
        grad_q, grad_k, grad_v = _flash_attention_backward_torch(q, k, v, o, grad_o, lse, ctx.is_causal)
        return grad_q, grad_k, grad_v, None


class FlashAttentionTritonFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = False) -> torch.Tensor:
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError("Expected q, k, and v to have shape [batch, sequence, d_model]")
        if not (q.is_cuda and k.is_cuda and v.is_cuda):
            raise ValueError("FlashAttentionTritonFunc requires CUDA tensors")

        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        batch_size, n_queries, d = q.shape
        n_keys = k.shape[1]
        q_tile_size = 16
        k_tile_size = 32

        o = torch.empty_like(q)
        lse = torch.empty((batch_size, n_queries), device=q.device, dtype=torch.float32)

        flash_fwd_kernel[(triton.cdiv(n_queries, q_tile_size), batch_size)](
            q,
            k,
            v,
            o,
            lse,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            lse.stride(0),
            lse.stride(1),
            N_QUERIES=n_queries,
            N_KEYS=n_keys,
            scale=1.0 / math.sqrt(d),
            D=d,
            Q_TILE_SIZE=q_tile_size,
            K_TILE_SIZE=k_tile_size,
            is_causal=is_causal,
        )

        ctx.save_for_backward(lse, q, k, v, o)
        ctx.is_causal = is_causal
        return o

    @staticmethod
    def backward(ctx, grad_o: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        lse, q, k, v, o = ctx.saved_tensors
        grad_q, grad_k, grad_v = _flash_attention_backward_torch(q, k, v, o, grad_o, lse, ctx.is_causal)
        return grad_q, grad_k, grad_v, None
