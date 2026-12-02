"""Model-neutral asynchronous streaming for deterministic lookup tables."""

from __future__ import annotations

import ctypes
import errno
import gc
import mmap
import os
import threading
import time

import numpy as np
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from queue import SimpleQueue

import torch
import triton
import triton.language as tl
from sglang.srt.distributed import get_tp_group, tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers.communicator import get_attn_tp_context
from sglang.srt.layers.dp_attention import attn_tp_all_reduce, is_allocation_symmetric
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.utils import logger
from torch import nn

from ._io import PageReader
from .config import SSDStreamConfig, ram_table_enabled
from .cuda_signal import StreamHostSignal

# Staging capacity scales with element size while preserving 4 slots for overlap.
_STAGING_MIB = 32
_STAGING_SLOTS = 4
_RAM_DIRECT_ALIGN = 4096
_RAM_DIRECT_CHUNK_BYTES = 16 * 1024 * 1024
_LIBC_PREAD = None
_LIBC_PREAD_LOCK = threading.Lock()


def _get_libc_pread():
    global _LIBC_PREAD
    if _LIBC_PREAD is not None:
        return _LIBC_PREAD
    with _LIBC_PREAD_LOCK:
        if _LIBC_PREAD is None:
            libc = ctypes.CDLL(None, use_errno=True)
            pread = libc.pread
            pread.argtypes = (
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int64,
            )
            pread.restype = ctypes.c_ssize_t
            _LIBC_PREAD = pread
        return _LIBC_PREAD


@triton.jit
def _copy_ple_staged_rows_kernel(
    staged_ptr,
    output_ptr,
    embedding_dim,
    is_fp8: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row_id = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    if is_fp8:
        staged_ptr = staged_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
    else:
        staged_ptr = staged_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    values = tl.load(
        staged_ptr + row_id * embedding_dim + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.bfloat16)
    tl.store(
        output_ptr + row_id * embedding_dim + offsets,
        values,
        mask=mask,
    )


class _GatherTicket:
    def __init__(
        self,
        future: Future | None,
        stream: torch.cuda.Stream,
    ) -> None:
        self.future = future
        self.stream = stream

    def wait_for_launch(self) -> None:
        if self.future is not None:
            self.future.result()

    def enqueue_consumer_wait(self, consumer_stream: torch.cuda.Stream) -> None:
        consumer_stream.wait_stream(self.stream)


class _StagingSlot:
    def __init__(
        self,
        capacity_rows: int,
        row_nbytes: int,
        storage_dtype: torch.dtype,
        embedding_dim: int,
        graph_overlap: bool,
    ) -> None:
        self.ids_cpu = torch.empty(
            capacity_rows, dtype=torch.long, device="cpu", pin_memory=True
        )
        self.ids_numpy = self.ids_cpu.numpy()
        self.rows_raw = torch.empty(
            (capacity_rows, row_nbytes),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=True,
        )
        self.rows_numpy = self.rows_raw.numpy()
        self.rows_weight = self.rows_raw.view(storage_dtype).reshape(
            capacity_rows, embedding_dim
        )
        self.ids_ready = torch.cuda.Event()
        self.gpu_done = torch.cuda.Event()
        self.future: Future | None = None
        self.host_signal = StreamHostSignal() if graph_overlap else None
        self.graph_pending = False
        self.graph_done = threading.Event()
        self.graph_error: BaseException | None = None
        self.graph_row_count = 0
        self.graph_generation = 0


class SSDStreamEmbedding(VocabParallelEmbedding):
    """Stream exact PLE rows from SSD into bounded pinned staging buffers."""

    _COPIED_ATTRIBUTES = (
        "quant_config",
        "enable_tp",
        "use_attn_tp_group",
        "tp_size",
        "num_embeddings",
        "org_vocab_size",
        "padding_size",
        "num_added_embeddings",
        "use_presharded_weights",
        "org_vocab_size_padded",
        "num_embeddings_padded",
        "shard_indices",
        "embedding_dim",
        "num_embeddings_per_partition",
        "num_org_embeddings_per_partition",
        "num_added_embeddings_per_partition",
    )

    def __init__(
        self,
        embedding: VocabParallelEmbedding,
        config: SSDStreamConfig,
        ple_layer_index: int,
    ) -> None:
        nn.Module.__init__(self)
        if not isinstance(embedding.quant_method, UnquantizedEmbeddingMethod):
            raise NotImplementedError(
                "SSD Stream requires an unquantized PLE embedding table"
            )
        if embedding.weight.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise TypeError(
                "SSD Stream requires bfloat16 or fp8 PLE weights, got "
                f"{embedding.weight.dtype}"
            )
        if embedding.num_added_embeddings:
            raise NotImplementedError("SSD Stream does not support added PLE rows")
        for name in self._COPIED_ATTRIBUTES:
            setattr(self, name, getattr(embedding, name))
        self.quant_method = None

        source_weight = embedding.weight
        shape = tuple(source_weight.shape)
        self._storage_dtype = source_weight.dtype
        self._element_size = source_weight.element_size()
        self._row_nbytes = self.embedding_dim * self._element_size
        dtype_name = str(self._storage_dtype).removeprefix("torch.")
        tp_start = self.shard_indices.org_vocab_start_index
        tp_end = self.shard_indices.org_vocab_end_index
        table = config.table_for_layer(ple_layer_index)
        if table.dtype != dtype_name:
            raise TypeError(
                f"SSD Stream layer {ple_layer_index} is {table.dtype}, but SGLang "
                f"constructed a {dtype_name} embedding"
            )
        if table.columns != self.embedding_dim:
            raise ValueError(
                f"SSD Stream layer {ple_layer_index} has width {table.columns}, "
                f"expected {self.embedding_dim}"
            )
        table_end = table.row_start + table.rows
        if tp_start < table.row_start or tp_end > table_end:
            raise ValueError(
                f"SSD Stream layer {ple_layer_index} covers rows "
                f"[{table.row_start}, {table_end}), not TP rows [{tp_start}, {tp_end})"
            )
        if shape != (tp_end - tp_start, self.embedding_dim):
            raise ValueError(
                f"SSD Stream local embedding shape {shape} does not match TP range "
                f"[{tp_start}, {tp_end})"
            )

        self.backing_path = str(table.path)
        self._table_sha256 = table.sha256
        self._table_nbytes = table.nbytes
        self._table_row_start = int(table.row_start)
        self._tp_start = int(tp_start)
        self._tp_end = int(tp_end)
        self._local_rows = int(tp_end - tp_start)
        self._ram_table_enabled = ram_table_enabled(config)
        self._ram_direct_read = envs.SGLANG_SSD_STREAM_RAM_DIRECT_READ.get()
        self._ram_read_threads = max(1, envs.SGLANG_SSD_STREAM_RAM_READ_THREADS.get())
        self._ram_hugepage = envs.SGLANG_SSD_STREAM_RAM_TABLE_HUGEPAGES.get()
        spin_poll = envs.SGLANG_SSD_STREAM_STAGING_SPIN_POLL.get()
        self._spin_poll = self._ram_table_enabled if spin_poll is None else spin_poll
        self._ram_mmap: mmap.mmap | None = None
        self._ram_view: np.ndarray | None = None
        self._ram_loaded = False
        self._ram_load_lock = threading.Lock()
        self.register_buffer("weight_scale", embedding.weight_scale, persistent=True)
        del embedding.weight

        self._graph_overlap = envs.SGLANG_SSD_STREAM_GRAPH_STAGING_OVERLAP.get()
        staging_budget_nbytes = _STAGING_MIB * 1024**2 * self._element_size
        staging_nbytes = max(self._row_nbytes, staging_budget_nbytes)
        self._staging_capacity_rows = staging_nbytes // self._row_nbytes
        self._slots = [
            _StagingSlot(
                self._staging_capacity_rows,
                self._row_nbytes,
                self._storage_dtype,
                self.embedding_dim,
                self._graph_overlap,
            )
            for _ in range(_STAGING_SLOTS)
        ]
        self._next_slot = 0
        self._slot_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=f"ssd-stream-{ple_layer_index}",
        )
        self._graph_queue: SimpleQueue[_StagingSlot | None] | None = None
        self._graph_worker: threading.Thread | None = None
        if self._graph_overlap:
            self._graph_queue = SimpleQueue()
            self._graph_worker = threading.Thread(
                target=self._graph_worker_main,
                name=f"ssd-graph-stream-{ple_layer_index}",
                daemon=True,
            )
            self._graph_worker.start()
        self._reader = PageReader(
            self.backing_path,
            self._row_nbytes,
            table.row_start,
            tp_start,
            tp_end,
        )
        if self._graph_overlap:
            current_stream = torch.cuda.current_stream()
            with torch.cuda.stream(current_stream):
                for slot in self._slots:
                    generation = slot.host_signal.next_generation()
                    slot.host_signal.publish(generation)
                    slot.host_signal.enqueue_wait(current_stream, generation)
            current_stream.synchronize()
        self._telemetry_every = max(0, envs.SGLANG_SSD_STREAM_LOG_EVERY.get())
        self._telemetry_gathers = 0
        self._telemetry_rows = 0
        self._telemetry_pages = 0
        self._telemetry_io_ns = 0
        self._telemetry_total_ns = 0
        self._block_d = triton.next_power_of_2(self.embedding_dim)
        logger.info(
            "SSD Stream enabled: backing=%s sha256=%s size=%.2f GiB "
            "staging_slots=%d staging_per_slot=%.2f MiB capacity=%d rows "
            "page_pool=32.00 MiB registered_buffers=%s graph_overlap=%s",
            self.backing_path,
            self._table_sha256,
            self._table_nbytes / 1024**3,
            _STAGING_SLOTS,
            self._staging_capacity_rows * self._row_nbytes / 1024**2,
            self._staging_capacity_rows,
            self._reader.registered_buffers,
            self._graph_overlap,
        )

    def _record_stats(self, stats) -> None:
        if not self._telemetry_every:
            return
        self._telemetry_gathers += 1
        self._telemetry_rows += stats.valid_rows
        self._telemetry_pages += stats.unique_pages
        self._telemetry_io_ns += stats.io_ns
        self._telemetry_total_ns += stats.total_ns
        if self._telemetry_gathers % self._telemetry_every == 0:
            logger.info(
                "SSD Stream I/O: gathers=%d rows=%d pages=%d "
                "mean_io_us=%.1f mean_total_us=%.1f",
                self._telemetry_gathers,
                self._telemetry_rows,
                self._telemetry_pages,
                self._telemetry_io_ns / self._telemetry_gathers / 1e3,
                self._telemetry_total_ns / self._telemetry_gathers / 1e3,
            )

    def allocate_output(
        self, shape: tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        allocation_context = nullcontext()
        if self.tp_size > 1:
            allocation_context = use_symmetric_memory(
                get_tp_group(), disabled=not is_allocation_symmetric()
            )
        with allocation_context, torch.inference_mode(False):
            return torch.empty(shape, dtype=torch.bfloat16, device=device)

    def _acquire_slot(self) -> _StagingSlot:
        with self._slot_lock:
            slot = self._slots[self._next_slot]
            self._next_slot = (self._next_slot + 1) % len(self._slots)
            if slot.graph_pending:
                slot.graph_done.wait()
                slot.graph_pending = False
                if slot.graph_error is not None:
                    error = slot.graph_error
                    slot.graph_error = None
                    raise error
                slot.gpu_done.synchronize()
            if slot.future is not None:
                slot.future.result()
                slot.gpu_done.synchronize()
                slot.future = None
            return slot

    def _graph_worker_main(self) -> None:
        queue = self._graph_queue
        if queue is None:
            return
        while True:
            slot = queue.get()
            if slot is None:
                return
            try:
                self._stage_rows_and_publish(
                    slot,
                    slot.graph_row_count,
                    slot.graph_generation,
                )
            except BaseException as error:
                slot.graph_error = error
            finally:
                slot.graph_done.set()

    @staticmethod
    def _mem_snapshot() -> str:
        info = {}
        try:
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    for key in ("MemAvailable:", "AnonPages:", "AnonHugePages:", "Cached:"):
                        if line.startswith(key):
                            info[key[:-1]] = int(line.split()[1]) / (1024 * 1024)
        except OSError:
            pass
        vm_hwm = 0.0
        try:
            with open("/proc/self/status", "r") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        vm_hwm = int(line.split()[1]) / (1024 * 1024)
                        break
        except OSError:
            pass
        return (
            f"MemAvail={info.get('MemAvailable', -1):.2f}GiB "
            f"Anon={info.get('AnonPages', -1):.2f}GiB "
            f"AnonHuge={info.get('AnonHugePages', -1):.2f}GiB "
            f"Cached={info.get('Cached', -1):.2f}GiB "
            f"VmHWM={vm_hwm:.2f}GiB"
        )

    def _load_ram_table_direct(
        self,
        buf: mmap.mmap,
        mv: memoryview,
        file_offset: int,
        local_nbytes: int,
    ) -> int | None:
        """Load the RAM table with multi-threaded O_DIRECT pread into buf.

        Returns the worker thread count on success, or None when O_DIRECT is
        disabled, unsupported on this OS/filesystem, or alignment requirements
        are not met (caller falls back to buffered readinto).
        """
        if not self._ram_direct_read or not hasattr(os, "O_DIRECT"):
            return None
        aligned_bytes = (local_nbytes // _RAM_DIRECT_ALIGN) * _RAM_DIRECT_ALIGN
        if aligned_bytes <= 0 or (file_offset % _RAM_DIRECT_ALIGN) != 0:
            return None

        c_first = ctypes.c_char.from_buffer(buf)
        try:
            base_ptr = ctypes.addressof(c_first)
            if (base_ptr % _RAM_DIRECT_ALIGN) != 0:
                return None

            try:
                pread_fn = _get_libc_pread()
            except (OSError, AttributeError) as exc:
                logger.warning(
                    "SSD Stream RAM table: libc.pread unavailable (%s); "
                    "falling back to buffered read",
                    exc,
                )
                return None

            try:
                direct_fd = os.open(self.backing_path, os.O_RDONLY | os.O_DIRECT)
            except OSError as exc:
                logger.warning(
                    "SSD Stream RAM table: O_DIRECT open failed (%s); "
                    "falling back to buffered read",
                    exc,
                )
                return None

            num_threads = min(
                self._ram_read_threads,
                max(1, aligned_bytes // _RAM_DIRECT_CHUNK_BYTES),
            )
            total_blocks = aligned_bytes // _RAM_DIRECT_ALIGN
            ranges = []
            for idx in range(num_threads):
                b0 = (total_blocks * idx) // num_threads
                b1 = (total_blocks * (idx + 1)) // num_threads
                if b1 > b0:
                    ranges.append((b0 * _RAM_DIRECT_ALIGN, b1 * _RAM_DIRECT_ALIGN))

            stop_event = threading.Event()

            def _read_range(range_start: int, range_end: int) -> None:
                pos = range_start
                while pos < range_end and not stop_event.is_set():
                    req = min(_RAM_DIRECT_CHUNK_BYTES, range_end - pos)
                    got = 0
                    while got < req and not stop_event.is_set():
                        n = pread_fn(
                            direct_fd,
                            ctypes.c_void_p(base_ptr + pos + got),
                            req - got,
                            file_offset + pos + got,
                        )
                        if n < 0:
                            err = ctypes.get_errno()
                            if err == errno.EINTR:
                                continue
                            stop_event.set()
                            raise OSError(err, os.strerror(err))
                        if n == 0:
                            stop_event.set()
                            raise EOFError(
                                f"unexpected EOF reading PLE RAM table at "
                                f"{pos + got}/{local_nbytes}"
                            )
                        got += n
                        if got < req and (n % _RAM_DIRECT_ALIGN) != 0:
                            stop_event.set()
                            raise OSError(
                                errno.EINVAL,
                                "unaligned short O_DIRECT read in PLE RAM table",
                            )
                    pos += req

            try:
                if len(ranges) == 1:
                    _read_range(*ranges[0])
                else:
                    first_error: BaseException | None = None
                    with ThreadPoolExecutor(
                        max_workers=len(ranges),
                        thread_name_prefix="ssd-ram-direct",
                    ) as pool:
                        futures = [pool.submit(_read_range, s, e) for s, e in ranges]
                        for future in futures:
                            try:
                                future.result()
                            except BaseException as exc:
                                stop_event.set()
                                if first_error is None or (
                                    not isinstance(first_error, EOFError)
                                    and isinstance(exc, EOFError)
                                ):
                                    first_error = exc
                    if first_error is not None:
                        raise first_error
            except OSError as exc:
                logger.warning(
                    "SSD Stream RAM table: O_DIRECT pread failed (%s); "
                    "falling back to buffered read",
                    exc,
                )
                return None
            finally:
                os.close(direct_fd)

            tail_bytes = local_nbytes - aligned_bytes
            if tail_bytes > 0:
                tail_fd = os.open(self.backing_path, os.O_RDONLY)
                try:
                    got = 0
                    while got < tail_bytes:
                        chunk = os.pread(
                            tail_fd,
                            tail_bytes - got,
                            file_offset + aligned_bytes + got,
                        )
                        if not chunk:
                            raise EOFError(
                                f"unexpected EOF reading PLE RAM table tail at "
                                f"{aligned_bytes + got}/{local_nbytes}"
                            )
                        end = aligned_bytes + got + len(chunk)
                        mv[aligned_bytes + got : end] = chunk
                        got += len(chunk)
                finally:
                    os.close(tail_fd)

            return len(ranges)
        finally:
            del c_first

    def _load_ram_table_buffered(
        self, mv: memoryview, file_offset: int, local_nbytes: int
    ) -> None:
        chunk_bytes = 64 * 1024 * 1024
        drop_interval = 256 * 1024 * 1024
        last_drop_off = file_offset
        fd = os.open(self.backing_path, os.O_RDONLY)
        try:
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
                try:
                    os.posix_fadvise(
                        fd, file_offset, local_nbytes, os.POSIX_FADV_SEQUENTIAL
                    )
                except OSError:
                    pass
            os.lseek(fd, file_offset, os.SEEK_SET)
            with os.fdopen(fd, "rb", buffering=0) as f:
                fd = -1
                pos = 0
                while pos < local_nbytes:
                    end = min(pos + chunk_bytes, local_nbytes)
                    n = f.readinto(mv[pos:end])
                    if not n:
                        raise EOFError(
                            f"unexpected EOF reading PLE RAM table at {pos}/{local_nbytes}"
                        )
                    pos += n
                    cur_file_off = file_offset + pos
                    if (
                        hasattr(os, "posix_fadvise")
                        and hasattr(os, "POSIX_FADV_DONTNEED")
                        and (cur_file_off - last_drop_off) >= drop_interval
                    ):
                        try:
                            os.posix_fadvise(
                                f.fileno(),
                                last_drop_off,
                                cur_file_off - last_drop_off,
                                os.POSIX_FADV_DONTNEED,
                            )
                        except OSError:
                            pass
                        last_drop_off = cur_file_off
                if (
                    hasattr(os, "posix_fadvise")
                    and hasattr(os, "POSIX_FADV_DONTNEED")
                    and (file_offset + pos) > last_drop_off
                ):
                    try:
                        os.posix_fadvise(
                            f.fileno(),
                            last_drop_off,
                            (file_offset + pos) - last_drop_off,
                            os.POSIX_FADV_DONTNEED,
                        )
                    except OSError:
                        pass
        finally:
            if fd >= 0:
                os.close(fd)

    def _ensure_ram_table_loaded(self) -> None:
        if self._ram_loaded or not self._ram_table_enabled:
            return
        with self._ram_load_lock:
            if self._ram_loaded:
                return
            gc.collect()
            local_nbytes = self._local_rows * self._row_nbytes
            file_offset = (self._tp_start - self._table_row_start) * self._row_nbytes
            logger.info(
                "SSD Stream RAM table: deferred load begin (%.2f GiB, hugepage=%s, "
                "direct_read=%s, threads=%d) [%s]",
                local_nbytes / 1024**3,
                self._ram_hugepage,
                self._ram_direct_read,
                self._ram_read_threads,
                self._mem_snapshot(),
            )
            t0 = time.perf_counter()
            buf = mmap.mmap(
                -1,
                local_nbytes,
                flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            if self._ram_hugepage and hasattr(mmap, "MADV_HUGEPAGE"):
                try:
                    buf.madvise(mmap.MADV_HUGEPAGE)
                except OSError as exc:
                    logger.warning("SSD Stream RAM table: MADV_HUGEPAGE failed: %s", exc)
            try:
                with memoryview(buf) as mv:
                    direct_threads = self._load_ram_table_direct(
                        buf, mv, file_offset, local_nbytes
                    )
                    if direct_threads is not None:
                        load_mode = f"direct({direct_threads}T)"
                    else:
                        self._load_ram_table_buffered(mv, file_offset, local_nbytes)
                        load_mode = "buffered"
            except BaseException:
                buf.close()
                raise
            self._ram_mmap = buf
            self._ram_view = np.frombuffer(buf, dtype=np.uint8).reshape(
                self._local_rows, self._row_nbytes
            )
            self._ram_loaded = True
            # Release NVMe PageReader 32 MiB page pool once resident in RAM.
            self._reader = None
            elapsed = time.perf_counter() - t0
            logger.info(
                "SSD Stream RAM table: loaded %.2f GiB in %.2fs (%.2f GB/s, mode=%s) [%s]",
                local_nbytes / 1024**3,
                elapsed,
                (local_nbytes / 1e9) / max(elapsed, 1e-6),
                load_mode,
                self._mem_snapshot(),
            )

    def _gather_from_ram(self, ids_np: np.ndarray, out_np: np.ndarray) -> None:
        ram_view = self._ram_view
        assert ram_view is not None
        tp_start = self._tp_start
        tp_end = self._tp_end
        if ids_np.size == 0:
            return
        # Fast path: check min/max to avoid allocating a boolean mask when all IDs are in range.
        id_min = int(ids_np.min())
        id_max = int(ids_np.max())
        if id_min >= tp_start and id_max < tp_end:
            local_ids = ids_np if tp_start == 0 else (ids_np - tp_start)
            np.take(ram_view, local_ids, axis=0, out=out_np)
        else:
            valid = (ids_np >= tp_start) & (ids_np < tp_end)
            local_ids = np.where(valid, ids_np - tp_start, 0)
            np.take(ram_view, local_ids, axis=0, out=out_np)
            out_np[~valid] = 0

    def _stage_rows(self, slot: _StagingSlot, row_count: int) -> None:
        if self._spin_poll:
            ev = slot.ids_ready
            for _ in range(400):
                if ev.query():
                    break
            else:
                ev.synchronize()
        else:
            slot.ids_ready.synchronize()
        if self._ram_loaded:
            t0 = time.perf_counter_ns() if self._telemetry_every else 0
            self._gather_from_ram(
                slot.ids_numpy[:row_count],
                slot.rows_numpy[:row_count],
            )
            if self._telemetry_every:
                dt = time.perf_counter_ns() - t0
                self._telemetry_gathers += 1
                self._telemetry_rows += row_count
                self._telemetry_io_ns += dt
                self._telemetry_total_ns += dt
                if self._telemetry_gathers % self._telemetry_every == 0:
                    logger.info(
                        "SSD Stream RAM I/O: gathers=%d rows=%d mean_gather_us=%.1f",
                        self._telemetry_gathers,
                        self._telemetry_rows,
                        self._telemetry_io_ns / self._telemetry_gathers / 1e3,
                    )
            return
        if self._reader is None:
            raise RuntimeError("SSD Stream page reader is unavailable")
        stats = self._reader.gather(
            slot.ids_numpy[:row_count],
            slot.rows_numpy[:row_count],
        )
        self._record_stats(stats)

    def _launch_staged_rows(
        self,
        slot: _StagingSlot,
        row_count: int,
        output: torch.Tensor,
        stream: torch.cuda.Stream,
        completion_event: torch.cuda.Event | None,
    ) -> torch.cuda.Event:
        with torch.cuda.stream(stream):
            _copy_ple_staged_rows_kernel[(row_count,)](
                slot.rows_weight.data_ptr(),
                output,
                embedding_dim=self.embedding_dim,
                is_fp8=self._storage_dtype == torch.float8_e4m3fn,
                BLOCK_D=self._block_d,
            )
            slot.gpu_done.record(stream)
            if completion_event is not None:
                completion_event.record(stream)
        return slot.gpu_done

    def _stage_rows_and_launch(
        self,
        slot: _StagingSlot,
        row_count: int,
        output: torch.Tensor,
        stream: torch.cuda.Stream,
        device: torch.device,
        completion_event: torch.cuda.Event | None,
    ) -> torch.cuda.Event:
        torch.cuda.set_device(device)
        self._stage_rows(slot, row_count)
        return self._launch_staged_rows(
            slot, row_count, output, stream, completion_event
        )

    def _stage_rows_and_publish(
        self,
        slot: _StagingSlot,
        row_count: int,
        generation: int,
    ) -> None:
        try:
            self._stage_rows(slot, row_count)
        except BaseException:
            # Always release the one-warp waiter so an I/O error cannot wedge
            # the GPU.  Slot reuse re-raises the worker's stored exception.
            slot.rows_raw[:row_count].zero_()
            raise
        finally:
            slot.host_signal.publish(generation)

    def begin_gather(
        self,
        input_ids: torch.Tensor,
        *,
        out: torch.Tensor,
        stream: torch.cuda.Stream,
        producer_stream: torch.cuda.Stream,
        completion_event: torch.cuda.Event | None = None,
        graph_overlap: bool = False,
    ) -> _GatherTicket:
        if get_is_capture_mode():
            raise RuntimeError(
                "SSD Stream I/O must be prepared outside CUDA graph capture"
            )
        if self._ram_table_enabled and not self._ram_loaded:
            self._ensure_ram_table_loaded()
        row_count = input_ids.numel()
        if row_count > self._staging_capacity_rows:
            raise RuntimeError(
                f"PLE lookup needs {row_count} staging rows but the configured "
                f"capacity is {self._staging_capacity_rows}"
            )
        expected_shape = (*input_ids.shape, self.embedding_dim)
        if tuple(out.shape) != expected_shape:
            raise ValueError(
                f"invalid PLE prefetch output shape: {tuple(out.shape)} != "
                f"{expected_shape}"
            )
        if out.dtype != torch.bfloat16 or out.device != input_ids.device:
            raise ValueError("PLE prefetch output must be bfloat16 on the id device")
        if not out.is_contiguous():
            raise ValueError("PLE prefetch output must be contiguous")

        slot = self._acquire_slot()
        stream.wait_stream(producer_stream)
        with torch.cuda.stream(stream):
            flat_ids = input_ids.reshape(-1)
            if flat_ids.dtype != torch.long:
                flat_ids = flat_ids.long()
            if not flat_ids.is_contiguous():
                flat_ids = flat_ids.contiguous()
            slot.ids_cpu[:row_count].copy_(flat_ids, non_blocking=True)
            slot.ids_ready.record(stream)
        flat_ids.record_stream(stream)
        if graph_overlap and self._graph_overlap:
            signal = slot.host_signal
            generation = signal.next_generation()
            with torch.cuda.stream(stream):
                signal.enqueue_wait(stream, generation)
            self._launch_staged_rows(
                slot,
                row_count,
                out.reshape(row_count, self.embedding_dim),
                stream,
                completion_event,
            )
            slot.graph_row_count = row_count
            slot.graph_generation = generation
            slot.graph_error = None
            slot.graph_done.clear()
            slot.graph_pending = True
            self._graph_queue.put(slot)
            return _GatherTicket(None, stream)
        future = self._executor.submit(
            self._stage_rows_and_launch,
            slot,
            row_count,
            out.reshape(row_count, self.embedding_dim),
            stream,
            input_ids.device,
            completion_event,
        )
        slot.future = future
        return _GatherTicket(future, stream)

    def gather(
        self, input_ids: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        expected_shape = (*input_ids.shape, self.embedding_dim)
        output = (
            self.allocate_output(expected_shape, input_ids.device)
            if out is None
            else out
        )
        current_stream = torch.cuda.current_stream(input_ids.device)
        ticket = self.begin_gather(
            input_ids,
            out=output,
            stream=current_stream,
            producer_stream=current_stream,
        )
        ticket.wait_for_launch()
        return output

    def reduce(self, output: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1 and not get_attn_tp_context().input_scattered:
            if self.use_attn_tp_group:
                return attn_tp_all_reduce(output)
            return tensor_model_parallel_all_reduce(output)
        return output

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.gather(input_ids))
