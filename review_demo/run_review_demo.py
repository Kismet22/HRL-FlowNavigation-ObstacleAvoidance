"""One-click launcher for the lightweight review demo package."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DEMO_ROOT = Path(__file__).resolve().parent

DEMO_COMMANDS = {
    "navigation_avoid": [
        "demo_navigation.py",
        "--task",
        "avoid",
        "--variant",
        "base",
        "--flow-id",
        "1",
    ],
    "navigation_avoid_virtual": [
        "demo_navigation.py",
        "--task",
        "avoid",
        "--variant",
        "virtual",
        "--flow-id",
        "1",
    ],
    "navigation_avoid_cylinder4": ["demo_multicylinder.py", "--flow-id", "4"],
    "navigation_free": [
        "demo_navigation.py",
        "--task",
        "free",
        "--variant",
        "base",
        "--flow-id",
        "1",
    ],
    "navigation_free_d8": ["demo_diameter_variation.py", "--case", "d8", "--flow-id", "1"],
    "navigation_free_d32": ["demo_diameter_variation.py", "--case", "d32", "--flow-id", "1"],
    "hover": ["demo_hover.py", "--flow-id", "1"],
    "tracking": ["demo_tracking.py", "--flow-id", "1"],
}

DEMO_SUITES = {
    "quick": ["navigation_avoid", "hover"],
    "core": ["navigation_avoid", "navigation_free", "hover", "tracking"],
    "review": [
        "navigation_avoid",
        "navigation_avoid_virtual",
        "navigation_avoid_cylinder4",
        "navigation_free",
        "navigation_free_d8",
        "navigation_free_d32",
        "hover",
        "tracking",
    ],
}


def run_named_demo(demo_name):
    command = [sys.executable] + DEMO_COMMANDS[demo_name]
    print("============================================================================================")
    print(f"[REVIEW DEMO] launching {demo_name}")
    subprocess.run(command, cwd=DEMO_ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "One-click launcher for the lightweight paper review demo. "
            "Default suite: review."
        )
    )
    parser.add_argument(
        "target",
        nargs="?",
        default="review",
        choices=sorted(set(DEMO_SUITES) | set(DEMO_COMMANDS)),
        help="Choose a named suite or a single demo.",
    )
    args = parser.parse_args()

    if args.target in DEMO_SUITES:
        for demo_name in DEMO_SUITES[args.target]:
            run_named_demo(demo_name)
        return

    run_named_demo(args.target)


if __name__ == "__main__":
    main()
