"""Resolve an existing SI run, never silently choose between multiple runs."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]

def formal():
    base = ROOT / "results" / "SI_10000" / "formal"
    run = os.getenv("SI_RUN", "").strip()
    choices = [base / run] if run else [base, *sorted(base.glob("*/"))]
    matches = [p for p in choices if (p / "SI_all" / "clusters.csv").is_file()]
    if len(matches) != 1:
        raise SystemExit(f"Set $env:SI_RUN to '.' or a run folder under {base}. Found: {matches}")
    print("SI results:", matches[0])
    return matches[0]
