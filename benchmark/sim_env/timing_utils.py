"""Timing utilities. Set ENABLE_DETAILED_TIMING=1 to activate."""

import os
import time
from collections import defaultdict
from contextlib import contextmanager
from functools import wraps

ENABLE_DETAILED_TIMING = os.environ.get("ENABLE_DETAILED_TIMING", "0") == "1"

_timing_totals: dict = defaultdict(float)
_timing_counts: dict = defaultdict(int)


def print_timing_summary():
    if not _timing_totals:
        return
    print("\n[TIMING SUMMARY] ==============================")
    rows = sorted(_timing_totals.items(), key=lambda x: -x[1])
    for name, total in rows:
        n = _timing_counts[name]
        print(f"  {name:<50s}  total={total:8.2f}s  calls={n:4d}  avg={total/n:7.3f}s")
    print("[TIMING SUMMARY] ==============================\n", flush=True)


@contextmanager
def Timer(name: str):
    if not ENABLE_DETAILED_TIMING:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        _timing_totals[name] += dt
        _timing_counts[name] += 1


def timed(arg=None):
    def decorator(func):
        label = arg if isinstance(arg, str) else func.__qualname__

        @wraps(func)
        def wrapper(*args, **kwargs):
            if not ENABLE_DETAILED_TIMING:
                return func(*args, **kwargs)
            t0 = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                dt = time.perf_counter() - t0
                _timing_totals[label] += dt
                _timing_counts[label] += 1

        return wrapper

    if arg is None:
        return decorator
    elif callable(arg):
        return decorator(arg)
    else:
        return decorator
