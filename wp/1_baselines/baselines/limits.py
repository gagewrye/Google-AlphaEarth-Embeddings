"""Shared-machine limits: 3 CPU threads and below-normal priority for every WP1 job.
Import and call apply() before numpy/torch do any work."""
import os
import sys

THREADS = 3


def apply(threads=THREADS):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(threads)
    try:
        import torch
        torch.set_num_threads(threads)
    except Exception:
        pass
    try:
        if sys.platform == "win32":
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL
        else:
            os.nice(5)
    except Exception:
        pass
