from __future__ import annotations

import argparse
from pathlib import Path

from drugtrace.evaluation import write_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the deterministic DrugTrace Replay evaluation"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evaluation/golden_dataset.json"),
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path("evaluation/results/day6-replay.json"),
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("evaluation/results/day6-replay.md"),
    )
    args = parser.parse_args()
    report = write_report(args.dataset, args.json_output, args.markdown_output)
    print("PASS" if report["passed"] else "FAIL")


if __name__ == "__main__":
    main()
