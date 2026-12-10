"""Launch the projection-angle information explorer (separate window from the thinning GUI).

    python angles_main.py [projection.dcm | folder ...]
"""
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from angle_gui import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
