"""Stream-ordered waits backed by a four-byte host-mapped CUDA allocation."""

from __future__ import annotations

import ctypes
import ctypes.util

import torch
import triton
import triton.language as tl

_ATOMIC_RELEASE = 3


@triton.jit(do_not_specialize=["address", "expected"])
def _wait_host_signal_kernel(address, expected):
    pointer = address.to(tl.int64).to(tl.pointer_type(tl.uint32))
    observed = tl.load(pointer, cache_modifier=".cv", volatile=True)
    while observed != expected:
        observed = tl.load(pointer, cache_modifier=".cv", volatile=True)


def _load_driver() -> ctypes.CDLL:
    driver = ctypes.CDLL("libcuda.so.1")
    driver.cuMemHostGetDevicePointer_v2.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    driver.cuMemHostGetDevicePointer_v2.restype = ctypes.c_int
    return driver


def _load_atomic_store():
    library = ctypes.util.find_library("atomic") or "libatomic.so.1"
    atomic = ctypes.CDLL(library)
    store = getattr(atomic, "__atomic_store_4")
    store.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
    ]
    store.restype = None
    return store


def _check(result: int, operation: str) -> None:
    if result:
        raise RuntimeError(f"{operation} failed with CUDA driver status {result}")


class StreamHostSignal:
    """Let a CUDA stream wait without delaying its host-side submission.

    The CUDA wait, the pinned-buffer consumer, and the completion event can all
    be queued immediately.  A CPU worker publishes a monotonically increasing
    value after it fills the buffer.  That permits unrelated CUDA-graph prefix
    work to execute while the CPU worker reads the SSD-backed rows.
    """

    def __init__(self) -> None:
        self._storage = torch.zeros(
            1, dtype=torch.int32, device="cpu", pin_memory=True
        )
        self._host_address = self._storage.data_ptr()
        self._driver = _load_driver()
        self._atomic_store = _load_atomic_store()
        device_address = ctypes.c_uint64()
        _check(
            self._driver.cuMemHostGetDevicePointer_v2(
                ctypes.byref(device_address),
                ctypes.c_void_p(self._host_address),
                0,
            ),
            "cuMemHostGetDevicePointer",
        )
        self._device_address = device_address.value
        self._generation = 0

    def next_generation(self) -> int:
        self._generation = (self._generation + 1) & 0xFFFFFFFF
        if self._generation == 0:
            self._generation = 1
        return self._generation

    def enqueue_wait(self, stream: torch.cuda.Stream, generation: int) -> None:
        with torch.cuda.stream(stream):
            _wait_host_signal_kernel[(1,)](
                self._device_address,
                generation,
                num_warps=1,
            )

    def publish(self, generation: int) -> None:
        self._atomic_store(
            ctypes.c_void_p(self._host_address), generation, _ATOMIC_RELEASE
        )




@triton.jit
def _signal_gpu_ready_kernel(done_ptr):
    tl.atomic_add(done_ptr, 1, sem="release", scope="gpu")


@triton.jit
def _wait_gpu_ready_kernel(done_ptr, cons_ptr):
    expected = tl.load(cons_ptr) + 1
    tl.store(cons_ptr, expected)
    observed = tl.load(done_ptr, cache_modifier=".cv", volatile=True)
    while (observed - expected) < 0:
        observed = tl.load(done_ptr, cache_modifier=".cv", volatile=True)
    tl.atomic_add(done_ptr, 0, sem="acquire", scope="gpu")


class GraphStreamReadySignal:
    """Low-latency pure-GPU counter wait for CUDA graph consumers on WSL2/WDDM.

    Replaces cross-stream cudaEventWait (~64 us WDDM wakeup penalty when the
    consumer arrives before the producer finishes) with a 1-warp GPU-flag wait
    (~1.5 us wakeup). Uses a GPU-side monotonic counter pair (done, cons) so it
    is 100% immune to host-ahead CPU graph pipelining and capture-safe.
    """

    def __init__(self, device: torch.device | str | None = None) -> None:
        dev = device or "cuda"
        self._done_gpu = torch.zeros(1, dtype=torch.int32, device=dev)
        self._cons_gpu = torch.zeros(1, dtype=torch.int32, device=dev)
        # Pre-warm Triton kernels eagerly so CUDA graph capture never JIT-compiles.
        cur = torch.cuda.current_stream(self._done_gpu.device)
        self.enqueue_producer_signal(cur)
        self.enqueue_consumer_wait(cur)
        cur.synchronize()
        self._done_gpu.zero_()
        self._cons_gpu.zero_()
        cur.synchronize()

    def enqueue_producer_signal(self, stream: torch.cuda.Stream) -> None:
        with torch.cuda.stream(stream):
            _signal_gpu_ready_kernel[(1,)](
                self._done_gpu,
                num_warps=1,
            )

    def enqueue_consumer_wait(self, stream: torch.cuda.Stream) -> None:
        with torch.cuda.stream(stream):
            _wait_gpu_ready_kernel[(1,)](
                self._done_gpu,
                self._cons_gpu,
                num_warps=1,
            )
