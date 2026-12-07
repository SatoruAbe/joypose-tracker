"""Pre-render both full Joy-Con CAD meshes as flat-color view templates."""

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from optical_only import K
from tracker.color_template_bank import build_bank
from tracker.shaded_render import load_shaded_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subdivisions", type=int, default=2,
                        help="Icosphere level: 1=42 views, 2=162 views")
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()
    if not 1 <= args.subdivisions <= 3:
        parser.error("Use subdivisions 1..3")
    for side in ("left", "right"):
        start = time.perf_counter()
        mesh = load_shaded_mesh(str(ROOT / "models/switch.glb"), side)
        def progress(index, total):
            if index % 20 == 0 or index == total:
                print(f"{side} {index}/{total} views", flush=True)
        bank = build_bank(mesh, K, subdivisions=args.subdivisions,
                          size=args.size, progress=progress)
        path = ROOT / "models" / f"{side}_color_templates.npz"
        bank.save(path)
        print(f"{side}: {len(bank.images)} views, {path.stat().st_size/1e6:.1f} MB, "
              f"{time.perf_counter()-start:.1f}s, {path}", flush=True)


if __name__ == "__main__":
    main()
