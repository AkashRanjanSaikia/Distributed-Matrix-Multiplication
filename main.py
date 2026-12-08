"""Terminal entry point for distributed matrix multiplication."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.cli import run_cli


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Distributed 2-D block matrix multiplication using MPI (terminal only)."
    )
    parser.add_argument("--size", type=int, help="matrix dimension, e.g. 100 or 1000")
    parser.add_argument("--processes", type=int, help="MPI process count: 1, 2, 4, or 8")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    return run_cli(project_root, args.size, args.processes)


if __name__ == "__main__":
    raise SystemExit(main())
