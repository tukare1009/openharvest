"""Facts about this process and this checkout, for run manifests."""

from __future__ import annotations

import contextlib
import os
import platform
import subprocess
import sys
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path
from typing import Any


def _windows_memory() -> tuple[float, float]:
    """Peak working set and peak private (committed) bytes of this process."""
    if sys.platform != "win32":
        return float("nan"), float("nan")
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in (
                "PeakWorkingSetSize",
                "WorkingSetSize",
                "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage",
                "PagefileUsage",
                "PeakPagefileUsage",
            )
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(Counters),
        wintypes.DWORD,
    ]
    if not psapi.GetProcessMemoryInfo(
        kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        return float("nan"), float("nan")
    return (
        float(counters.PeakWorkingSetSize) / 2**20,
        float(counters.PeakPagefileUsage) / 2**20,
    )


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far, in MiB. NaN if it cannot be read.

    Pages of a memory-mapped panel that the process has touched are counted
    here although other processes share them.
    """
    if sys.platform == "win32":
        return _windows_memory()[0]
    import resource

    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def peak_private_mb() -> float:
    """Peak memory that is this process's alone (not shared file pages), in MiB.

    Windows only (peak commit charge); NaN elsewhere.
    """
    if sys.platform == "win32":
        return _windows_memory()[1]
    return float("nan")


def code_version() -> dict[str, Any]:
    """The git commit of this checkout and whether it has uncommitted changes."""
    root = Path(__file__).resolve().parents[3]

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, timeout=20, check=True
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip()

    sha = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"git_sha": sha or "unknown", "dirty": bool(status) if status is not None else None}


def versions() -> dict[str, str]:
    """Interpreter, platform, and the packages whose versions can change a result."""
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("openharvest", "numpy", "polars", "scipy", "clarabel"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


# Numerical libraries read these when they are first loaded.
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "POLARS_MAX_THREADS",
)


def thread_env(threads: int = 1) -> dict[str, str]:
    return dict.fromkeys(THREAD_VARS, str(threads))


@contextlib.contextmanager
def thread_cap(threads: int = 1) -> Iterator[None]:
    """Set the thread variables to ``threads`` for processes started inside the block.

    Set, not defaulted: whatever the caller's environment says is overridden,
    and put back afterwards.
    """
    before = {name: os.environ.get(name) for name in THREAD_VARS}
    os.environ.update(thread_env(threads))
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def threads_in_force() -> dict[str, Any]:
    """The thread settings this process actually runs under, for a manifest.

    The variables only bind a library loaded after they were set, so the size
    of the polars pool, which is fixed when polars loads, is reported too.
    """
    import polars as pl

    return {
        "env": {name: os.environ.get(name) for name in THREAD_VARS},
        "polars_pool": int(pl.thread_pool_size()),
    }


def capped(threads: int = 1) -> bool:
    """Whether this process started with every thread variable at ``threads``."""
    state = threads_in_force()
    return state["polars_pool"] == threads and all(
        value == str(threads) for value in state["env"].values()
    )


def physical_cores() -> int:
    """Physical cores, or the logical count where they cannot be told apart."""
    logical = os.cpu_count() or 1
    try:
        if sys.platform == "win32":
            return _windows_cores() or logical
        if sys.platform.startswith("linux"):
            seen = set()
            for path in Path("/sys/devices/system/cpu").glob(
                "cpu[0-9]*/topology/thread_siblings_list"
            ):
                seen.add(path.read_text(encoding="utf-8").strip())
            return len(seen) or logical
    except OSError:
        pass
    return logical


def _windows_cores() -> int:
    if sys.platform != "win32":
        return 0
    import ctypes
    from ctypes import wintypes

    class Info(ctypes.Structure):
        _fields_ = [
            ("mask", ctypes.c_size_t),
            ("relationship", wintypes.DWORD),
            ("detail", ctypes.c_ulonglong * 2),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    size = wintypes.DWORD(0)
    kernel.GetLogicalProcessorInformation(None, ctypes.byref(size))
    count = size.value // ctypes.sizeof(Info)
    if not count:
        return 0
    buffer = (Info * count)()
    if not kernel.GetLogicalProcessorInformation(buffer, ctypes.byref(size)):
        return 0
    return sum(1 for item in buffer if item.relationship == 0)  # RelationProcessorCore


def pid_alive(pid: int) -> bool:
    """Whether a process with this id exists on this machine."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
