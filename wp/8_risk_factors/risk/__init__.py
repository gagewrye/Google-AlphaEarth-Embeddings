"""WP8: mangrove risk factors from Sentinel-2 time series and the AlphaEarth annual embeddings."""
import os
import sys


def polite(threads=3):
    """Shared machine: cap math threads and drop this process to below-normal priority."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, str(threads))
    if sys.platform == "win32":
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass
