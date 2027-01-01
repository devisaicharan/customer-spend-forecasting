"""Reproduce every artifact: python scripts/run_pipeline.py [--drop-cancelled-orders]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retail_spend import config, pipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drop-cancelled-orders", action="store_true",
                    help="also remove sales that were cancelled right away (experiment, changes results)")
    args = ap.parse_args()

    r = pipeline.run(drop_cancelled_orders=args.drop_cancelled_orders)
    print("Selected model :", r["best"])
    print(r["metrics"].round(3).to_string(index=False))
    print("\nArtifacts written to", config.REPORTS_DIR, "and", config.MODELS_DIR)


if __name__ == "__main__":
    main()
