"""Resolve an existing SI run, never silently choose between multiple runs."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]

def formal():
    base = ROOT/"results"/"SI_10000"
    if not (base/"SI_all/clusters.csv").exists(): raise SystemExit("Run run_si.py migrate or all first")
    return base
