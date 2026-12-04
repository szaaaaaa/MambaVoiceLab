"""Read Windows WDDM per-process GPU memory counters without spawning a profiler."""

import ctypes as ct
import os
import time
from contextlib import contextmanager

COUNTERS = {
    "dedicated_mib": "Dedicated Usage",
    "shared_mib": "Shared Usage",
}
INTERVAL_SECONDS = 0.5
PDH_MORE_DATA = 0x800007D2
PDH_FMT_LARGE_NOSCALE = 0x1400


class CounterValue(ct.Structure):
    _fields_ = [("status", ct.c_uint32), ("number", ct.c_int64)]


class CounterItem(ct.Structure):
    _fields_ = [("name", ct.c_wchar_p), ("value", CounterValue)]


def check_status(operation, status):
    if status:
        raise OSError(f"{operation} failed with PDH status 0x{status:08x}")


def process_total(items, pid):
    prefix = f"pid_{pid}_"
    matched = [(status, number) for name, status, number in items if name.startswith(prefix)]
    if not matched or any(status not in (0, 1) or number < 0 for status, number in matched):
        return None
    return sum(number for _, number in matched) / 2**20


def counter_items(read_array, counter):
    for _ in range(2):
        size, count = ct.c_uint32(), ct.c_uint32()
        status = read_array(counter, PDH_FMT_LARGE_NOSCALE, ct.byref(size), ct.byref(count), None)
        if status == 0 and not size.value:
            return []
        if status != PDH_MORE_DATA:
            check_status("Counter buffer sizing", status)
        data = ct.create_string_buffer(size.value)
        status = read_array(counter, PDH_FMT_LARGE_NOSCALE, ct.byref(size), ct.byref(count), data)
        if status == PDH_MORE_DATA:
            continue
        check_status("Counter array read", status)
        items = ct.cast(data, ct.POINTER(CounterItem))
        return [(items[i].name or "", items[i].value.status, items[i].value.number) for i in range(count.value)]
    raise OSError("GPU counter array grew during both attempts")


@contextmanager
def open_counters():
    lib = ct.WinDLL("pdh")
    handle, dword = ct.c_void_p, ct.c_uint32
    signatures = {
        "PdhOpenQueryW": (ct.c_wchar_p, ct.c_size_t, ct.POINTER(handle)),
        "PdhAddEnglishCounterW": (handle, ct.c_wchar_p, ct.c_size_t, ct.POINTER(handle)),
        "PdhCollectQueryData": (handle,),
        "PdhGetFormattedCounterArrayW": (handle, dword, ct.POINTER(dword), ct.POINTER(dword), ct.c_void_p),
        "PdhCloseQuery": (handle,),
    }
    for name, args in signatures.items():
        function = getattr(lib, name)
        function.argtypes = args
        function.restype = dword
    query = handle()
    check_status("PdhOpenQueryW", lib.PdhOpenQueryW(None, 0, ct.byref(query)))
    try:
        counters = {}
        for name, counter in COUNTERS.items():
            instance = handle()
            path = rf"\GPU Process Memory(*)\{counter}"
            check_status(counter, lib.PdhAddEnglishCounterW(query, path, 0, ct.byref(instance)))
            counters[name] = instance
        yield lib, query, counters
    finally:
        lib.PdhCloseQuery(query)


def collect(stop, report, pid=None):
    pid = pid if pid is not None else os.getpid()
    start = time.perf_counter()
    try:
        with open_counters() as (lib, query, counters):
            report["status"] = "sampling"
            while not stop.is_set():
                began = time.perf_counter()
                check_status("PdhCollectQueryData", lib.PdhCollectQueryData(query))
                values = {
                    name: process_total(counter_items(lib.PdhGetFormattedCounterArrayW, counter), pid)
                    for name, counter in counters.items()
                }
                report["samples"].append(
                    {"elapsed_s": began - start, "collection_ms": (time.perf_counter() - began) * 1000, **values}
                )
                stop.wait(max(0, INTERVAL_SECONDS - (time.perf_counter() - began)))
    except OSError as exc:
        report.update(status="unavailable", error=str(exc))
