"""Precompute all-around visible edge templates from the full Joy-Con CAD."""

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from optical_only import K, DIST
from tracker.edge_template_bank import build_bank
from tracker.cad_geometry import load_exterior_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subdivisions", type=int, default=2,
                        help="Icosphere level: 1=42 views, 2=162 views")
    parser.add_argument("--crease-deg", type=float, default=25.)
    args = parser.parse_args()
    if not 1 <= args.subdivisions <= 3 or not 0 < args.crease_deg < 180:
        parser.error("Use subdivisions 1..3 and crease angle 0..180 degrees")
    for side in ("left", "right"):
        start = time.perf_counter()
        mesh = load_exterior_mesh(str(ROOT / "models/switch.glb"), side)
        def progress(index, total, count):
            if index % 20 == 0 or index == total:
                print(f"{side} {index}/{total} views, latest {count} edges", flush=True)
        bank = build_bank(mesh, K, DIST, subdivisions=args.subdivisions,
                          crease_deg=args.crease_deg, progress=progress)
        output = ROOT / "models" / f"{side}_visible_edges.npz"
        bank.save(output)
        print(f"{side}: {len(bank.directions)} views, {len(bank.segments)} edges, "
              f"{time.perf_counter()-start:.1f}s, {output}", flush=True)


if __name__ == "__main__":
    main()
