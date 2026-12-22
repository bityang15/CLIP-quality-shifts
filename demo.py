"""Show a saved example from the formal CLIP quality-shift evaluation."""

import argparse
import csv
import json
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data"
STATES = {"clean": "Clean", "corrupted": "Corrupted", "enhanced": "Enhanced"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("gamma", "blur"), default="gamma")
    args = parser.parse_args()

    cases = json.loads((DATA / "cases.json").read_text(encoding="utf-8"))
    case = cases[args.case]
    print(f'{case["image_id"]} | {case["group"].title()} | {case["method"]} | seed {case["seed"]}'
          f' | {case["corruption"]} L{case["level"]}')
    print(f'Ground truth: {case["ground_truth"]}')
    for key, label in STATES.items():
        prediction = case["predictions"][key]
        correctness = "correct" if prediction["correct"] else "wrong"
        print(f'{label:11} {prediction["top1"]:17} {prediction["confidence"]:7.1%}   {correctness}')

    quality = case["quality"]
    print(f'Image deltas: {quality["delta_psnr_db"]:+.2f} dB PSNR / {quality["delta_ssim"]:+.4f} SSIM')
    with (DATA / "condition_summary.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["dataset"], row["corruption"], int(row["level"])) == (
                case["dataset"], case["corruption"], case["level"]
            ):
                print(f'Condition means: H {float(row["delta_h_pp"]):+.2f} pp across four methods, '
                      f'PSNR {float(row["delta_psnr_db"]):+.2f} dB across {int(row["quality_n"]):,} image-condition rows.')
                return
    raise ValueError("No summary row for the selected condition")


if __name__ == "__main__":
    main()
