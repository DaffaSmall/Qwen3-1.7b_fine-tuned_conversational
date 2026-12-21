#!/usr/bin/env python
"""Entry point: generate synthetic data and/or build the dataset."""

import argparse
import os
import random

from huggingface_hub import login

from dsgen.builder import run_build
from dsgen.config import PRESETS, SEED, SYNTH_FILE
from dsgen.synth import run_synth
from dsgen.utils import _detect_gpu_count

if __name__ == "__main__":
    random.seed(SEED)
    if os.environ.get("HF_TOKEN"):
        login(token=os.environ["HF_TOKEN"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synth", "build", "all"], default="all")
    ap.add_argument("--scale", choices=["standard", "full45"], default="full45")
    ap.add_argument("--gpus", type=int, default=0)
    a = ap.parse_args()
    preset = PRESETS[a.scale]
    n_gpus = a.gpus or _detect_gpu_count()
    if a.mode in ("synth", "all"):
        run_synth(preset["synth_counts"], n_gpus, SYNTH_FILE)
    if a.mode in ("build", "all"):
        run_build(preset, SYNTH_FILE)
