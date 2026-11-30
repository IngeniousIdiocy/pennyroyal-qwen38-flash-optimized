"""SSD Stream adapter for SGLang's Qwen4/Flash-Next implementation."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable

import sglang.srt.models.qwen4_exp as qwen4
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.utils import logger

from .backend import SSDStreamEmbedding
from .config import get_config
from .cuda_signal import GraphStreamReadySignal
from .qwen4_lookup import (
    draft_prefix_lookup_ids,
    verify_lookup_ids,
    verify_suffix_lookup_ids,
)

_PLE_SHARD = re.compile(r"\.ngram_embedding\.shard_(\d+)\.weight$")


class _GraphCaptureTicket:
    def __init__(
        self,
        ready_event: torch.cuda.Event,
        ready_signal: GraphStreamReadySignal | None = None,
    ) -> None:
        self.ready_event = ready_event
        self.ready_signal = ready_signal

    def wait_for_launch(self) -> None:
        pass

    def enqueue_consumer_wait(self, consumer_stream: torch.cuda.Stream) -> None:
        if self.ready_signal is not None and torch.cuda.is_current_stream_capturing():
            self.ready_signal.enqueue_consumer_wait(consumer_stream)
        else:
            consumer_stream.wait_event(self.ready_event)


class Qwen4PLELayer(qwen4.Qwen4ExpPLELayer):
    """Add SSD staging at SGLang's existing decoder/PLE prefetch boundary."""

    def __init__(self, *args, ple_layer_index: int = 0, **kwargs) -> None:
        config = args[0] if args else kwargs["config"]
        original_embedding = qwen4.VocabParallelEmbedding
        original_offload = config.ple_offload_embedding

        def build_meta_embedding(*embedding_args, **embedding_kwargs):
            with torch.device("meta"):
                return original_embedding(*embedding_args, **embedding_kwargs)

        qwen4.VocabParallelEmbedding = build_meta_embedding
        config.ple_offload_embedding = False
        try:
            super().__init__(*args, ple_layer_index=ple_layer_index, **kwargs)
        finally:
            qwen4.VocabParallelEmbedding = original_embedding
            config.ple_offload_embedding = original_offload

        self.ple_embedding.ngram_embedding = SSDStreamEmbedding(
            self.ple_embedding.ngram_embedding,
            config=get_config(),
            ple_layer_index=ple_layer_index,
        )
        if self._prefetch_stream is None:
            self._prefetch_stream = torch.cuda.Stream()

        if not isinstance(self.ple_embedding.ngram_embedding, SSDStreamEmbedding):
            raise TypeError(
                "the Qwen4 PLE layer did not create an SSD Stream embedding"
            )
        self._ssd_graph_ready_event = torch.cuda.Event(external=True)
        self._ssd_graph_ready_event.record(torch.cuda.current_stream())
        self._ssd_graph_ready_signal = (
            GraphStreamReadySignal()
            if os.environ.get("SGLANG_SSD_STREAM_FAST_GRAPH_SIGNAL", "1") != "0"
            else None
        )
        self._ssd_graph_lookup_buffers: dict[int, torch.Tensor] = {}
        self._ssd_prefix_lookup_buffer: torch.Tensor | None = None
        self._ssd_suffix_lookup_buffers: dict[int, torch.Tensor] = {}
        self._ssd_staged_prefix: tuple[int, int, int] | None = None
        _ram_table = os.environ.get("SGLANG_SSD_STREAM_RAM_TABLE", "1") != "0"
        _default_stage_a = "0" if _ram_table else "1"
        self._ssd_stage_a_enabled = (
            os.environ.get("SGLANG_SSD_STREAM_STAGE_A_PREFIX", _default_stage_a) != "0"
        )

    def _get_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        if get_is_capture_mode():
            buffer = self._graph_prefetch_buffers.get(lookup_tokens)
            if buffer is None:
                buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
                buffer.zero_()
                self._graph_prefetch_buffers[lookup_tokens] = buffer
            return buffer
        return super()._get_prefetch_buffer(lookup_tokens, lookup_ids)

    def prefetch_ssd_stream_draft_prefix(
        self,
        bonus_tokens: torch.Tensor,
        first_draft_raw: torch.Tensor,
        hot_token_id: torch.Tensor | None,
        req_pool_indices: torch.Tensor,
        graph_physical_tokens: int,
        row_width: int,
        req_to_token_pool=None,
    ) -> None:
        """Stage-A two-piece PLE prefetch: fetch C1 verify tokens [0, 1] before draft graph."""
        self._ssd_staged_prefix = None
        if (
            not self._ssd_stage_a_enabled
            or get_is_capture_mode()
            or self._prefetch_state is not None
            or bonus_tokens.numel() != 1
            or first_draft_raw.numel() != 1
            or row_width < 3
            or graph_physical_tokens != row_width
        ):
            return
        graph_buffer = self._graph_prefetch_buffers.get(graph_physical_tokens)
        if graph_buffer is None:
            return
        embedding = self.ple_embedding
        pool = req_to_token_pool if req_to_token_pool is not None else qwen4.get_req_to_token_pool()
        if (
            embedding.ngram_size != 3
            or embedding.ngram_heads != 16
            or embedding.gather_dp_tokens
            or getattr(pool, "layer_transfer_counter", None) is not None
            or getattr(pool.ngram_pool, "context", None) is None
        ):
            return

        stream = self._prefetch_stream
        current_stream = torch.cuda.current_stream(bonus_tokens.device)
        stream.wait_stream(current_stream)
        with torch.cuda.stream(stream):
            if self._ssd_prefix_lookup_buffer is None:
                self._ssd_prefix_lookup_buffer = torch.empty(
                    (2, embedding.ngram_heads),
                    dtype=torch.long,
                    device=bonus_tokens.device,
                )
            prefix_ids = draft_prefix_lookup_ids(
                bonus_tokens.reshape(-1),
                first_draft_raw.reshape(-1),
                hot_token_id,
                req_pool_indices,
                pool.req_index_to_mamba_index_mapping,
                pool.ngram_pool.context,
                embedding.layer_multipliers,
                embedding.ngram_heads_vocab_sizes,
                embedding.ngram_heads_offsets,
                eos_token_id=embedding.eos_token_id,
                out=self._ssd_prefix_lookup_buffer,
            )
        output_view = graph_buffer[:2].view(2, embedding.ngram_heads, -1)
        ticket = embedding.ngram_embedding.begin_gather(
            prefix_ids,
            out=output_view,
            stream=stream,
            producer_stream=stream,
            completion_event=None,
            graph_overlap=True,
        )
        ticket.wait_for_launch()
        self._ssd_staged_prefix = (graph_physical_tokens, row_width, 2)

    def start_prefetch(
        self,
        batch: qwen4._PLEBatch | None,
        forward_batch: ForwardBatch,
    ) -> None:
        self._ssd_staged_prefix = None
        if self._prefetch_state is not None:
            raise RuntimeError("PLE prefetch state was not consumed before reuse")

        if batch is None:
            if not self.ple_embedding.gather_dp_tokens:
                return
            physical_tokens = forward_batch.input_ids.numel()
            ngram_ids = forward_batch.input_ids.new_zeros(
                (physical_tokens, self.ple_embedding.ngram_heads)
            )
        else:
            physical_tokens = batch.physical_tokens
            ngram_ids = self.ple_embedding.compute_ngram_ids(batch)

        lookup_ids, semantic_tokens = self.ple_embedding._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        lookup_tokens = lookup_ids.shape[0]
        if lookup_tokens == 0:
            return
        prefetched = self._get_prefetch_buffer(lookup_tokens, lookup_ids)
        output_view = prefetched.view(lookup_tokens, self.ple_embedding.ngram_heads, -1)
        embedding = self.ple_embedding.ngram_embedding
        stream = self._prefetch_stream
        current_stream = torch.cuda.current_stream()
        if get_is_capture_mode():
            ticket = _GraphCaptureTicket(
                self._ssd_graph_ready_event, self._ssd_graph_ready_signal
            )
        else:
            ticket = embedding.begin_gather(
                lookup_ids,
                out=output_view,
                stream=stream,
                producer_stream=current_stream,
            )
        self._prefetch_state = (
            prefetched,
            semantic_tokens,
            physical_tokens,
            ticket,
        )

    def _consume_prefetched_embeddings(
        self, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if self._prefetch_state is None:
            raise RuntimeError("PLE prefetch state is missing")
        embeddings, semantic_tokens, physical_tokens, ticket = self._prefetch_state
        ticket.wait_for_launch()
        ticket.enqueue_consumer_wait(torch.cuda.current_stream())
        embedding = self.ple_embedding.ngram_embedding
        embeddings = embedding.reduce(embeddings) * embedding.weight_scale
        embeddings = self.ple_embedding._finish_embedding_lookup(
            embeddings,
            semantic_tokens,
            forward_batch,
            physical_tokens,
        )
        self._prefetch_state = None
        return embeddings

    def prepare_ssd_stream_graph_replay(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        graph_physical_tokens: int,
    ) -> None:
        embedding = self.ple_embedding.ngram_embedding
        if self._prefetch_state is not None:
            raise RuntimeError("eager PLE prefetch is active during graph replay")
        graph_buffer = self._graph_prefetch_buffers.get(graph_physical_tokens)
        if graph_buffer is None:
            raise RuntimeError(
                "missing captured SSD PLE buffer for "
                f"{graph_physical_tokens} physical tokens"
            )

        staged = self._ssd_staged_prefix
        self._ssd_staged_prefix = None

        stream = self._prefetch_stream
        current_stream = torch.cuda.current_stream(input_ids.device)
        stream.wait_stream(current_stream)
        ready_signal = self._ssd_graph_ready_signal

        # Stage-A suffix fast path: tokens [0..prefix_len-1] were already staged
        # into graph_buffer[:prefix_len] on `stream` before the draft graph ran!
        if staged is not None:
            staged_phys, staged_width, prefix_len = staged
            mode = qwen4._get_ple_forward_mode(forward_batch)
            row_width = (
                int(forward_batch.spec_info.draft_token_num)
                if forward_batch.spec_info is not None and mode.is_target_verify()
                else 0
            )
            if (
                mode.is_target_verify()
                and staged_phys == graph_physical_tokens
                and staged_width == row_width
                and input_ids.numel() == row_width
                and row_width > prefix_len
                and forward_batch.req_pool_indices.numel() == 1
            ):
                ple_emb = self.ple_embedding
                pool = qwen4.get_req_to_token_pool()
                suffix_tokens = row_width - prefix_len
                with torch.cuda.stream(stream):
                    sbuf = self._ssd_suffix_lookup_buffers.get(suffix_tokens)
                    if sbuf is None:
                        sbuf = torch.empty(
                            (suffix_tokens, ple_emb.ngram_heads),
                            dtype=torch.long,
                            device=input_ids.device,
                        )
                        self._ssd_suffix_lookup_buffers[suffix_tokens] = sbuf
                    suffix_ids = verify_suffix_lookup_ids(
                        input_ids.reshape(-1),
                        forward_batch.req_pool_indices,
                        pool.req_index_to_mamba_index_mapping,
                        pool.ngram_pool.context,
                        forward_batch.extend_seq_lens,
                        ple_emb.layer_multipliers,
                        ple_emb.ngram_heads_vocab_sizes,
                        ple_emb.ngram_heads_offsets,
                        row_width=row_width,
                        start_offset=prefix_len,
                        eos_token_id=ple_emb.eos_token_id,
                        out=sbuf,
                    )
                output_view = graph_buffer[prefix_len:row_width].view(
                    suffix_tokens, ple_emb.ngram_heads, -1
                )
                ticket = embedding.begin_gather(
                    suffix_ids,
                    out=output_view,
                    stream=stream,
                    producer_stream=stream,
                    completion_event=None
                    if ready_signal is not None
                    else self._ssd_graph_ready_event,
                    graph_overlap=True,
                )
                if ready_signal is not None:
                    ready_signal.enqueue_producer_signal(stream)
                ticket.wait_for_launch()
                return

        with torch.cuda.stream(stream):
            lookup_ids = self._prepare_graph_lookup_ids(
                input_ids, forward_batch, graph_physical_tokens
            )

        if lookup_ids is None:
            if ready_signal is not None:
                ready_signal.enqueue_producer_signal(stream)
            else:
                self._ssd_graph_ready_event.record(stream)
            return

        lookup_tokens = lookup_ids.shape[0]
        if lookup_tokens == 0:
            if ready_signal is not None:
                ready_signal.enqueue_producer_signal(stream)
            else:
                self._ssd_graph_ready_event.record(stream)
            return
        if lookup_tokens > graph_physical_tokens:
            raise RuntimeError(
                f"SSD PLE replay has {lookup_tokens} real tokens but graph "
                f"buffer holds {graph_physical_tokens}"
            )
        output_view = graph_buffer[:lookup_tokens].view(
            lookup_tokens, self.ple_embedding.ngram_heads, -1
        )
        ticket = embedding.begin_gather(
            lookup_ids,
            out=output_view,
            stream=stream,
            producer_stream=stream,
            completion_event=None if ready_signal is not None else self._ssd_graph_ready_event,
            graph_overlap=True,
        )
        if ready_signal is not None:
            ready_signal.enqueue_producer_signal(stream)
        ticket.wait_for_launch()

    def _prepare_graph_lookup_ids(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        graph_physical_tokens: int,
    ) -> torch.Tensor | None:
        """Build replay lookup IDs, fusing the common target-verify path."""
        embedding = self.ple_embedding
        pool = qwen4.get_req_to_token_pool()
        mode = qwen4._get_ple_forward_mode(forward_batch)
        is_decode_fuse = mode.is_decode() and (
            forward_batch.num_token_non_padded_cpu is None
            or int(forward_batch.num_token_non_padded_cpu) == input_ids.numel()
        )
        row_width = (
            int(forward_batch.spec_info.draft_token_num)
            if forward_batch.spec_info is not None and mode.is_target_verify()
            else (1 if is_decode_fuse else 0)
        )
        can_fuse = (
            (mode.is_target_verify() or is_decode_fuse)
            and row_width > 0
            and input_ids.numel() % row_width == 0
            and embedding.ngram_size == 3
            and embedding.ngram_heads == 16
            and not embedding.gather_dp_tokens
            and getattr(pool, "layer_transfer_counter", None) is None
            and getattr(pool.ngram_pool, "context", None) is not None
        )
        if can_fuse:
            buffer = self._ssd_graph_lookup_buffers.get(graph_physical_tokens)
            if buffer is None:
                buffer = torch.empty(
                    (graph_physical_tokens, embedding.ngram_heads),
                    dtype=torch.long,
                    device=input_ids.device,
                )
                self._ssd_graph_lookup_buffers[graph_physical_tokens] = buffer
            token_count = input_ids.numel()
            lookup_ids = buffer[:token_count]
            return verify_lookup_ids(
                input_ids.reshape(-1),
                forward_batch.req_pool_indices,
                pool.req_index_to_mamba_index_mapping,
                pool.ngram_pool.context,
                None if is_decode_fuse else forward_batch.extend_seq_lens,
                embedding.layer_multipliers,
                embedding.ngram_heads_vocab_sizes,
                embedding.ngram_heads_offsets,
                row_width=row_width,
                eos_token_id=embedding.eos_token_id,
                out=lookup_ids,
                out_cache_loc=forward_batch.out_cache_loc if is_decode_fuse else None,
            )

        batch = qwen4._prepare_ple_batch(
            input_ids,
            forward_batch,
            ngram_size=embedding.ngram_size,
            ngram_eos_token_id=embedding.eos_token_id,
        )
        if batch is None:
            return None
        ngram_ids = embedding.compute_ngram_ids(batch)
        lookup_ids, _ = embedding._prepare_embedding_lookup(
            ngram_ids, forward_batch, batch.physical_tokens
        )
        return lookup_ids


def around_load_weights(
    original_fn, model, weights: Iterable[tuple[str, torch.Tensor]]
):
    """Reject embedded PLE shards and leave ordinary model loading upstream."""
    def filtered_weights():
        for original_name, loaded_weight in weights:
            name = original_name.replace("model.language_model.", "model.")
            if _PLE_SHARD.search(name) is not None:
                raise RuntimeError(
                    "prepared SSD Stream artifacts must not contain PLE shard tensors"
                )
            yield original_name, loaded_weight

    result = set(original_fn(model, filtered_weights()))
    expected_embeddings = {
        module for module in model.modules() if isinstance(module, SSDStreamEmbedding)
    }
    if not expected_embeddings:
        raise RuntimeError(
            "SSD Stream is enabled but the model has no streamed PLE embedding"
        )
    logger.info(
        "Loaded %d immutable SSD Stream table(s)",
        len(expected_embeddings),
    )
    return result
