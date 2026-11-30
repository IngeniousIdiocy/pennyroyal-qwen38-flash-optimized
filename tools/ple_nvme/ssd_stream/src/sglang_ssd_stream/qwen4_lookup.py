"""Decode-sized Qwen4 PLE lookup-ID generation for SSD staging."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NGRAM_SIZE = 3
_HEADS_PER_NGRAM = 8
_NGRAM_HEADS = 16


@triton.jit
def _verify_lookup_ids_kernel(
    input_ids_ptr,
    req_pool_indices_ptr,
    req_to_mamba_ptr,
    history_ptr,
    lengths_ptr,
    out_cache_loc_ptr,
    multipliers_ptr,
    vocab_sizes_ptr,
    offsets_ptr,
    output_ptr,
    num_outputs,
    row_width,
    eos_token_id,
    HAS_LENGTHS: tl.constexpr,
    HAS_OUT_CACHE_LOC: tl.constexpr,
    NGRAM_SIZE: tl.constexpr,
    HEADS_PER_NGRAM: tl.constexpr,
    NGRAM_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    output_idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = output_idx < num_outputs
    token_idx = output_idx // NGRAM_HEADS
    head_idx = output_idx % NGRAM_HEADS
    request_idx = token_idx // row_width
    token_offset = token_idx - request_idx * row_width

    req_pool_idx = tl.load(req_pool_indices_ptr + request_idx, mask=mask, other=0)
    state_idx = tl.load(req_to_mamba_ptr + req_pool_idx, mask=mask, other=0)
    if HAS_OUT_CACHE_LOC:
        ocl = tl.load(out_cache_loc_ptr + request_idx, mask=mask, other=0)
        state_idx = tl.where(ocl != 0, state_idx, 0)
    history_base = state_idx * (NGRAM_SIZE - 1)
    history_0 = tl.load(history_ptr + history_base, mask=mask, other=eos_token_id)
    history_1 = tl.load(
        history_ptr + history_base + 1, mask=mask, other=eos_token_id
    )

    if HAS_LENGTHS:
        valid_length = tl.load(lengths_ptr + request_idx, mask=mask, other=0)
    else:
        valid_length = row_width

    current_raw = tl.load(input_ids_ptr + token_idx, mask=mask, other=eos_token_id)
    current = tl.where(token_offset < valid_length, current_raw, eos_token_id)

    previous_1_raw = tl.load(
        input_ids_ptr + token_idx - 1,
        mask=mask & (token_offset >= 1),
        other=eos_token_id,
    )
    previous_1 = tl.where(token_offset >= 1, previous_1_raw, history_1)
    previous_1 = tl.where(
        (token_offset >= 1) & (token_offset - 1 >= valid_length),
        eos_token_id,
        previous_1,
    )

    previous_2_raw = tl.load(
        input_ids_ptr + token_idx - 2,
        mask=mask & (token_offset >= 2),
        other=eos_token_id,
    )
    previous_2 = tl.where(
        token_offset >= 2,
        previous_2_raw,
        tl.where(token_offset == 1, history_1, history_0),
    )
    previous_2 = tl.where(
        (token_offset >= 2) & (token_offset - 2 >= valid_length),
        eos_token_id,
        previous_2,
    )

    # Match Qwen4ExpNGramEmbedding._hash_contexts exactly.  A prior EOS makes
    # older context positions invalid, while the current token always remains
    # part of the hash (including when it is EOS).
    previous_2 = tl.where(
        (previous_2 == eos_token_id) | (previous_1 == eos_token_id),
        eos_token_id,
        previous_2,
    )
    multiplier_0 = tl.load(multipliers_ptr)
    multiplier_1 = tl.load(multipliers_ptr + 1)
    multiplier_2 = tl.load(multipliers_ptr + 2)
    mixed = (current * multiplier_0) ^ (previous_1 * multiplier_1)
    mixed_3 = mixed ^ (previous_2 * multiplier_2)
    mixed = tl.where(head_idx < HEADS_PER_NGRAM, mixed, mixed_3)

    vocab_size = tl.load(vocab_sizes_ptr + head_idx, mask=mask, other=1)
    offset = tl.load(offsets_ptr + head_idx, mask=mask, other=0)
    tl.store(output_ptr + output_idx, mixed % vocab_size + offset, mask=mask)


def verify_lookup_ids(
    input_ids: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_mamba: torch.Tensor,
    history: torch.Tensor,
    lengths: torch.Tensor | None,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    *,
    row_width: int,
    eos_token_id: int,
    out: torch.Tensor,
    out_cache_loc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Generate the 16 PLE IDs per target-verify token in one launch."""
    if input_ids.dtype != torch.long or not input_ids.is_cuda:
        raise ValueError("input_ids must be a CUDA int64 tensor")
    if input_ids.numel() % row_width:
        raise ValueError("target-verify tokens must contain complete rows")
    token_count = input_ids.numel()
    request_count = token_count // row_width
    if req_pool_indices.numel() < request_count:
        raise ValueError("request-pool indices do not cover the verify rows")
    if history.dtype != torch.long or history.shape[1] != _NGRAM_SIZE - 1:
        raise ValueError("PLE history must be an int64 [slots, 2] tensor")
    if out.dtype != torch.long or tuple(out.shape) != (token_count, _NGRAM_HEADS):
        raise ValueError("output must be an int64 [tokens, 16] tensor")
    if lengths is not None and lengths.numel() < request_count:
        raise ValueError("verify lengths do not cover the request rows")

    num_outputs = out.numel()
    if num_outputs:
        block_size = 256
        _verify_lookup_ids_kernel[(triton.cdiv(num_outputs, block_size),)](
            input_ids,
            req_pool_indices,
            req_to_mamba,
            history,
            lengths if lengths is not None else input_ids,
            out_cache_loc if out_cache_loc is not None else input_ids,
            multipliers,
            vocab_sizes,
            offsets,
            out,
            num_outputs,
            row_width,
            eos_token_id,
            HAS_LENGTHS=lengths is not None,
            HAS_OUT_CACHE_LOC=out_cache_loc is not None,
            NGRAM_SIZE=_NGRAM_SIZE,
            HEADS_PER_NGRAM=_HEADS_PER_NGRAM,
            NGRAM_HEADS=_NGRAM_HEADS,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )
    return out


@triton.jit
def _draft_prefix_lookup_ids_kernel(
    bonus_tokens_ptr,
    first_draft_raw_ptr,
    hot_token_id_ptr,
    req_pool_indices_ptr,
    req_to_mamba_ptr,
    history_ptr,
    multipliers_ptr,
    vocab_sizes_ptr,
    offsets_ptr,
    output_ptr,
    eos_token_id,
    USE_HOT_TOKEN_MAP: tl.constexpr,
    HEADS_PER_NGRAM: tl.constexpr,
    NGRAM_HEADS: tl.constexpr,
):
    # Single-request C1 prefix (2 tokens x 16 heads = 32 outputs in 1 block).
    output_idx = tl.arange(0, 32)
    token_offset = output_idx // NGRAM_HEADS  # 0 or 1
    head_idx = output_idx % NGRAM_HEADS

    req_slot = tl.load(req_pool_indices_ptr).to(tl.int64)
    mamba_slot = tl.load(req_to_mamba_ptr + req_slot).to(tl.int64)
    history_0 = tl.load(history_ptr + mamba_slot * 2).to(tl.int64)
    history_1 = tl.load(history_ptr + mamba_slot * 2 + 1).to(tl.int64)

    tok0 = tl.load(bonus_tokens_ptr).to(tl.int64)
    raw1 = tl.load(first_draft_raw_ptr).to(tl.int64)
    if USE_HOT_TOKEN_MAP:
        tok1 = tl.load(hot_token_id_ptr + raw1).to(tl.int64)
    else:
        tok1 = raw1

    current = tl.where(token_offset == 0, tok0, tok1)
    previous_1 = tl.where(token_offset == 0, history_1, tok0)
    previous_2 = tl.where(token_offset == 0, history_0, history_1)
    previous_2 = tl.where(
        (previous_2 == eos_token_id) | (previous_1 == eos_token_id),
        eos_token_id,
        previous_2,
    )

    multiplier_0 = tl.load(multipliers_ptr)
    multiplier_1 = tl.load(multipliers_ptr + 1)
    multiplier_2 = tl.load(multipliers_ptr + 2)
    mixed = (current * multiplier_0) ^ (previous_1 * multiplier_1)
    mixed_3 = mixed ^ (previous_2 * multiplier_2)
    mixed = tl.where(head_idx < HEADS_PER_NGRAM, mixed, mixed_3)

    vocab_size = tl.load(vocab_sizes_ptr + head_idx)
    offset = tl.load(offsets_ptr + head_idx)
    tl.store(output_ptr + output_idx, mixed % vocab_size + offset)


@triton.jit
def _verify_suffix_lookup_ids_kernel(
    input_ids_ptr,
    req_pool_indices_ptr,
    req_to_mamba_ptr,
    history_ptr,
    lengths_ptr,
    multipliers_ptr,
    vocab_sizes_ptr,
    offsets_ptr,
    output_ptr,
    num_outputs,
    row_width,
    start_offset,
    eos_token_id,
    HAS_LENGTHS: tl.constexpr,
    HEADS_PER_NGRAM: tl.constexpr,
    NGRAM_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    output_idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = output_idx < num_outputs

    suffix_tok_idx = output_idx // NGRAM_HEADS
    head_idx = output_idx % NGRAM_HEADS
    token_offset = start_offset + suffix_tok_idx
    token_idx = token_offset  # C1 single-request (request_idx == 0)

    req_slot = tl.load(req_pool_indices_ptr).to(tl.int64)
    mamba_slot = tl.load(req_to_mamba_ptr + req_slot).to(tl.int64)
    history_0 = tl.load(history_ptr + mamba_slot * 2).to(tl.int64)
    history_1 = tl.load(history_ptr + mamba_slot * 2 + 1).to(tl.int64)

    if HAS_LENGTHS:
        valid_length = tl.load(lengths_ptr).to(tl.int64)
    else:
        valid_length = row_width

    current_raw = tl.load(input_ids_ptr + token_idx, mask=mask, other=eos_token_id)
    current = tl.where(token_offset < valid_length, current_raw, eos_token_id)

    previous_1_raw = tl.load(
        input_ids_ptr + token_idx - 1,
        mask=mask & (token_offset >= 1),
        other=eos_token_id,
    )
    previous_1 = tl.where(token_offset >= 1, previous_1_raw, history_1)
    previous_1 = tl.where(
        (token_offset >= 1) & (token_offset - 1 >= valid_length),
        eos_token_id,
        previous_1,
    )

    previous_2_raw = tl.load(
        input_ids_ptr + token_idx - 2,
        mask=mask & (token_offset >= 2),
        other=eos_token_id,
    )
    previous_2 = tl.where(
        token_offset >= 2,
        previous_2_raw,
        tl.where(token_offset == 1, history_1, history_0),
    )
    previous_2 = tl.where(
        (token_offset >= 2) & (token_offset - 2 >= valid_length),
        eos_token_id,
        previous_2,
    )

    previous_2 = tl.where(
        (previous_2 == eos_token_id) | (previous_1 == eos_token_id),
        eos_token_id,
        previous_2,
    )
    multiplier_0 = tl.load(multipliers_ptr)
    multiplier_1 = tl.load(multipliers_ptr + 1)
    multiplier_2 = tl.load(multipliers_ptr + 2)
    mixed = (current * multiplier_0) ^ (previous_1 * multiplier_1)
    mixed_3 = mixed ^ (previous_2 * multiplier_2)
    mixed = tl.where(head_idx < HEADS_PER_NGRAM, mixed, mixed_3)

    vocab_size = tl.load(vocab_sizes_ptr + head_idx, mask=mask, other=1)
    offset = tl.load(offsets_ptr + head_idx, mask=mask, other=0)
    tl.store(output_ptr + output_idx, mixed % vocab_size + offset, mask=mask)


def draft_prefix_lookup_ids(
    bonus_tokens: torch.Tensor,
    first_draft_raw: torch.Tensor,
    hot_token_id: torch.Tensor | None,
    req_pool_indices: torch.Tensor,
    req_to_mamba: torch.Tensor,
    history: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    *,
    eos_token_id: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Generate the 2x16 PLE lookup IDs for C1 verify tokens [0, 1] at draft entry."""
    _draft_prefix_lookup_ids_kernel[(1,)](
        bonus_tokens,
        first_draft_raw,
        hot_token_id if hot_token_id is not None else bonus_tokens,
        req_pool_indices,
        req_to_mamba,
        history,
        multipliers,
        vocab_sizes,
        offsets,
        out,
        eos_token_id,
        USE_HOT_TOKEN_MAP=hot_token_id is not None,
        HEADS_PER_NGRAM=_HEADS_PER_NGRAM,
        NGRAM_HEADS=_NGRAM_HEADS,
        num_warps=1,
    )
    return out


def verify_suffix_lookup_ids(
    input_ids: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_mamba: torch.Tensor,
    history: torch.Tensor,
    lengths: torch.Tensor | None,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    *,
    row_width: int,
    start_offset: int,
    eos_token_id: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Generate the (row_width - start_offset)x16 PLE IDs for C1 verify suffix tokens."""
    num_outputs = out.numel()
    if num_outputs:
        block_size = 128
        _verify_suffix_lookup_ids_kernel[(triton.cdiv(num_outputs, block_size),)](
            input_ids,
            req_pool_indices,
            req_to_mamba,
            history,
            lengths if lengths is not None else input_ids,
            multipliers,
            vocab_sizes,
            offsets,
            out,
            num_outputs,
            row_width,
            start_offset,
            eos_token_id,
            HAS_LENGTHS=lengths is not None,
            HEADS_PER_NGRAM=_HEADS_PER_NGRAM,
            NGRAM_HEADS=_NGRAM_HEADS,
            BLOCK_SIZE=block_size,
            num_warps=2,
        )
    return out
