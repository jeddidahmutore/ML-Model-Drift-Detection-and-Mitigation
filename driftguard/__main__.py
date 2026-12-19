"""Command line entry point: python -m driftguard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import SCENARIOS, generate_stream
from .mitigation import compare
from .report import render


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Simulate drift, compare mitigation strategies and build dashboards.")
    parser.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="all")
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    summary = {}
    for name in names:
        reference, batches = generate_stream(name, months=args.months, batch_size=args.batch_size, seed=args.seed)
        results = compare(reference, batches, seed=args.seed)
        path = render(name, results, args.out)
        summary[name] = {s: {"mean_auc": round(r.mean_auc, 4), "retrain_months": r.retrain_months}
                         for s, r in results.items()}
        print(f"{name:<10} report -> {path}")
        for s, r in results.items():
            print(f"   {s:<16} mean AUC {r.mean_auc:.3f}  retrains {r.retrains}")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
