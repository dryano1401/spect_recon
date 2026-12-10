"""Launch the SPECT Poisson thinning / reconstruction GUI.

    python main.py [projection.dcm ...]
"""
import os
import sys

# One BLAS thread per call: the projector already parallelises over views (set before numpy is imported).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from gui import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
