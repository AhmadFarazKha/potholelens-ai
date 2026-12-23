"""Run the full PotholeLens demo: synthetic dataset -> validation
calibration -> test evaluation -> outputs/ (annotated frames, charts,
municipal report + repair queue)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from potholelens.cli import run_demo

if __name__ == "__main__":
    run_demo()
