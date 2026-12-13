"""Host-monotonic clock that remains live inside freezegun contexts."""

import ctypes
import os
import time


def _windows_monotonic():
    frequency = ctypes.c_longlong()
    counter = ctypes.c_longlong()
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    if not kernel32.QueryPerformanceFrequency(ctypes.byref(frequency)):
        raise OSError(ctypes.get_last_error(), "QueryPerformanceFrequency failed")
    if not kernel32.QueryPerformanceCounter(ctypes.byref(counter)):
        raise OSError(ctypes.get_last_error(), "QueryPerformanceCounter failed")
    return counter.value / frequency.value


def monotonic_seconds():
    # freezegun replaces Python's time.perf_counter/time.monotonic functions.
    # Read the host clock directly instead of importing an external ACE package
    # that is not part of the ALFWorld Production PYTHONPATH contract.
    if hasattr(time, "clock_gettime") and hasattr(time, "CLOCK_MONOTONIC"):
        value = time.clock_gettime(time.CLOCK_MONOTONIC)
    elif os.name == "nt":
        value = _windows_monotonic()
    else:
        raise RuntimeError("No supported unpatched host-monotonic clock")
    if not isinstance(value, (int, float)):
        raise TypeError("Host monotonic clock returned a non-numeric value")
    return float(value)


def call_with_monotonic_latency(call, **kwargs):
    """Time one injected transport call without assuming a network transport."""
    if not callable(call):
        raise TypeError("transport must be callable")
    start = monotonic_seconds()
    result = call(**kwargs)
    elapsed = monotonic_seconds() - start
    if elapsed < 0:
        raise RuntimeError("monotonic clock moved backwards")
    return result, elapsed
