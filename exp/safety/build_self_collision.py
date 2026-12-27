"""Build portable link-local convex hulls from the EX001 USD collision export."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull


def build(source, output):
    model = json.loads(Path(__file__).with_name("x1-bounds.json").read_text())
    export = json.loads(source.read_text())
    if export["joints"] != model["joints"] or len(export["colliders"]) != len(model["colliders"]):
        raise ValueError("Robot description does not match x1-bounds.json")
    result = {}
    for i, (mesh, box) in enumerate(zip(export["colliders"], model["colliders"])):
        link = mesh["link"]
        if link != box["link"]:
            raise ValueError(f"Collider order mismatch at {i}")
        if i != 2 and link not in ("lift_link", "left_arm_link3", "left_arm_link4",
                                   "left_arm_link5", "right_arm_link3", "right_arm_link4",
                                   "right_arm_link5"):
            continue
        points = np.asarray(mesh["points"], dtype=float)
        if not (np.allclose(points.min(0), np.subtract(box["center"], box["half"]), atol=1e-6)
                and np.allclose(points.max(0), np.add(box["center"], box["half"]), atol=1e-6)):
            raise ValueError(f"Local geometry mismatch at {i}")
        result[str(i)] = points[ConvexHull(points).vertices]
    np.savez_compressed(output, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.output)
