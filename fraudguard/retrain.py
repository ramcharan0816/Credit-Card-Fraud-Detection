"""Controlled, labeled-data retraining entry point; promotion remains gated by train_model."""
import argparse
from pathlib import Path

from train_model import OUT, load_dataset, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="New verified labeled CSV")
    parser.add_argument("--minimum-rows", type=int, default=1000)
    parser.add_argument("--threshold", type=float, default=.5)
    args = parser.parse_args()
    data = load_dataset(args.csv)
    if len(data) < args.minimum_rows:
        parser.error(f"Need at least {args.minimum_rows} valid labeled rows; received {len(data)}")
    # train() writes through a candidate path and replaces the approved model only after its test gate passes.
    result = train(args.csv, output=Path(OUT), threshold=args.threshold)
    if not result["promotion_gate_passed"]:
        raise SystemExit("Candidate failed the promotion gate; previous approved model was retained")
    print(f"Promoted model {result['model_version']} after labeled-data quality gate")


if __name__ == "__main__":
    main()
