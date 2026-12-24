import argparse
import json
from pathlib import Path

import torch

from integrated_test import EXTS, FSL_DIRS, Birds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--anchor", required=True)
    p.add_argument("--images", required=True, help="folder with the N images")
    p.add_argument("--use", choices=["segmented", "detected"], default="segmented",
                   help="which model gives the final answer")
    p.add_argument("--threshold", type=float, help="override the no-match distance")
    p.add_argument("--out", default="individual_result.txt")
    args = p.parse_args()

    threshold = args.threshold
    if threshold is None:
        results = json.loads((FSL_DIRS[args.use] / "fsl_results.json").read_text())
        if "no_match_threshold" not in results:
            raise SystemExit(f"No threshold saved for '{args.use}'. Pass --threshold.")
        threshold = results["no_match_threshold"]

    anchor = Path(args.anchor).resolve()
    paths = sorted(x for x in Path(args.images).iterdir()
                   if x.suffix.lower() in EXTS and x.resolve() != anchor)
    if not paths:
        raise SystemExit(f"No images found in {args.images}")

    birds = Birds()

    def embed(path):
        return birds.embed(args.use, birds.inputs(path)[0][args.use])

    a = embed(anchor)
    scored = sorted((float(torch.dist(a, embed(x))), x.name) for x in paths)
    best_d, best_name = scored[0]
    answer = best_name if best_d <= threshold else "no match"

    lines = [f"anchor: {anchor.name}", f"result: {answer}",
             f"model: {args.use}, threshold: {threshold:.3f}", "", "distances (smaller = more similar):"]
    lines += [f"{name}\t{d:.3f}" for d, name in scored]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()