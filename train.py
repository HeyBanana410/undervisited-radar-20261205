"""Fit shallow boosted trees to the kit's public 30-day outcomes."""
import argparse
import json
from pathlib import Path
import numpy as np
from main import rank


def fit(kit):
    features, targets = [], []
    for path in sorted((kit / "examples/input").glob("p*.in")):
        outcomes = json.loads((kit/"examples/reference"/path.with_suffix(".out").name).read_text())["outcomes"]
        rows = rank(json.loads(path.read_text())["games"], training=True)
        for key, (values, _) in rows.items():
            features.append(values)
            targets.append(np.log1p(outcomes[key]))
    x, y = np.array(features), np.array(targets)
    splits = [(col, cut, x[:,col] <= cut) for col in range(x.shape[1])
              for cut in np.unique(np.quantile(x[:,col], np.arange(1,32)/32))]
    prediction = np.zeros(len(y)) + y.mean()
    trees = []
    for _ in range(90):
        residual = y - prediction
        def grow(indices, depth):
            avg = residual[indices].mean()
            best, gain = None, 0
            for col, cut, mask in splits if depth else ():
                left = indices[mask[indices]]
                n, m = len(left), len(indices)-len(left)
                if min(n,m) < 5:
                    continue
                improvement = (residual[left].mean()-avg)**2*n*len(indices)/m
                if improvement > gain:
                    best, gain = (col, cut, mask), improvement
            if best is None:
                step = round(.12*avg,6)
                prediction[indices] += step
                return step
            col, cut, mask = best
            return [col, float(cut), grow(indices[mask[indices]], depth-1),
                    grow(indices[~mask[indices]], depth-1)]
        trees.append(grow(np.arange(len(y)), 3))
    return trees


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kit", type=Path)
    Path("weights.json").write_text(json.dumps(fit(parser.parse_args().kit), separators=(",",":")))
