from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.utils.benchmark import benchmark_main

if __name__ == "__main__":
    benchmark_main("windows")
