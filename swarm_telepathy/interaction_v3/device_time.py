"""Sample the Windows GPU scheduler's cumulative engine time for a live policy PID."""

import argparse
import ctypes as ct
import json
import time
from ctypes import wintypes as w

from .common import CACHE


class RawCounter(ct.Structure):
    _fields_ = [
        ("status", w.DWORD),
        ("timestamp", w.FILETIME),
        ("first", ct.c_longlong),
        ("second", ct.c_longlong),
        ("multi", w.DWORD),
    ]


def monitor(pid, instance):
    pdh = ct.WinDLL("pdh")
    query = w.HANDLE()
    counter = w.HANDLE()
    path = "\\GPU Engine(" + instance + ")\\Utilization Percentage"
    assert instance.startswith(f"pid_{pid}_")
    assert pdh.PdhOpenQueryW(None, 0, ct.byref(query)) == 0
    assert pdh.PdhAddEnglishCounterW(query, ct.c_wchar_p(path), 0, ct.byref(counter)) == 0
    folder = CACHE / "isaac-policy"
    try:
        until = time.monotonic() + 120
        count = 0
        with (folder / "gpu-engine.jsonl").open("a", encoding="utf-8") as file:
            while not (CACHE / "isaac-complete.json").exists() or time.monotonic() < until:
                before = len((folder / "decisions.jsonl").read_bytes().splitlines())
                if pdh.PdhCollectQueryData(query):
                    break
                raw = RawCounter()
                counter_type = w.DWORD()
                ret = pdh.PdhGetRawCounterValue(counter, ct.byref(counter_type), ct.byref(raw))
                if ret or raw.status not in (0, 1):
                    break
                after = len((folder / "decisions.jsonl").read_bytes().splitlines())
                row = {
                    "pid": pid,
                    "instance": instance,
                    "counter_type": counter_type.value,
                    "raw_100ns": raw.first,
                    "seconds": raw.first / 10_000_000,
                    "calls_before": before,
                    "calls_after": after,
                    "unix_time": time.time(),
                }
                file.write(json.dumps(row) + "\n")
                file.flush()
                if count == 0:
                    print("Windows GPU engine sample", row, flush=True)  # noqa: T201
                count += 1
                if before == after and (CACHE / "isaac-complete.json").exists():
                    break
                time.sleep(2)
        if not count:
            raise RuntimeError("The live policy PID has no readable GPU engine counter")
    finally:
        pdh.PdhCloseQuery(query)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("pid", type=int)
    arg.add_argument("instance")
    args = arg.parse_args()
    monitor(args.pid, args.instance)
