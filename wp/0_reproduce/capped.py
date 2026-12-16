"""Run a repo command under CPU caps (shared-machine limits; results-neutral except DataLoader
worker seeding).

  python capped.py -m mangrove_embed.cli <args>     or     python capped.py <script.py> <args>

Caps come from the environment: CPU_THREADS (BLAS / torch threads and sklearn n_jobs) and
LOADER_WORKERS (train-seg DataLoader workers; the repo default is 4). Unset = the repo's defaults.
LOW_PRIORITY=1 runs the command at below-normal priority on Windows.
"""
import os
import runpy
import sys

if __name__ == "__main__":
    threads, workers = os.environ.get("CPU_THREADS"), os.environ.get("LOADER_WORKERS")
    if os.environ.get("LOW_PRIORITY") and os.name == "nt":   # children inherit the class
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL_PRIORITY_CLASS
    if threads:
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[k] = threads
        try:
            import torch
            torch.set_num_threads(int(threads))
        except ImportError:
            pass
        from sklearn import neighbors
        for name in ("KNeighborsClassifier", "NearestNeighbors"):
            cls = getattr(neighbors, name)
            init = cls.__init__

            def capped(self, *a, _init=init, **kw):
                if kw.get("n_jobs") is not None:
                    kw["n_jobs"] = int(threads)
                _init(self, *a, **kw)
            cls.__init__ = capped
    if workers is not None:
        from mangrove_embed.seg import train
        loader = train._loader

        def _loader(paths, tc, is_train, device=None):
            from dataclasses import replace
            return loader(paths, replace(tc, workers=int(workers)), is_train, device)
        train._loader = _loader
    if sys.argv[1] == "-m":
        sys.argv = sys.argv[2:]
        runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
    else:
        sys.argv = sys.argv[1:]
        runpy.run_path(sys.argv[0], run_name="__main__")
