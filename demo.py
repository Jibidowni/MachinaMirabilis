"""Compare base, physics-midtrained, and physics-chat models on one physics task."""

import argparse
import math
import subprocess
import sys

from complete import ROOT
from physics_prompts import TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="photoelectric")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_tokens < 1 or args.top_k < 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Use --max-tokens >= 1, --top-k >= 0, and a finite --temperature >= 0.")
    settings = ["--task", args.task, "--max-tokens", str(args.max_tokens),
                "--temperature", str(args.temperature), "--top-k", str(args.top_k),
                "--seed", str(args.seed)]
    models = [
        ("BASE — step 10507 (completion)", ["complete.py", "--model", "base"]),
        ("MIDTRAINED — physics CLM, step 404 (completion)", ["complete.py", "--model", "midtrained"]),
        ("PHYSICS CHAT — Contradiction RL v11, step 630", ["chat.py"]),
    ]
    # Each child exits before the next loads, releasing its GPU memory.
    for label, command in models:
        print(f"\n{'=' * 72}\n{label}\n{'=' * 72}", flush=True)
        subprocess.run([sys.executable, *command, *settings], cwd=ROOT, check=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        sys.exit(130)
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
