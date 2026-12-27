"""Pytest entrypoint for `tm2d/baselines/` (re-exports full suite from `paper_benchmark/test_baselines.py`)."""

import os
import sys

TM2D_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if TM2D_DIR not in sys.path:
    sys.path.insert(0, TM2D_DIR)

from paper_benchmark.test_baselines import *  # noqa: F401, F403
