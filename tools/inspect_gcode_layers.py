from __future__ import annotations

import argparse
from pathlib import Path

from src.gcode_ref import parse_layer_segments


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect parsed layer extrusion counts")
    parser.add_argument("--gcode", required=True)
    parser.add_argument("--max-layer", type=int, default=300)
    args = parser.parse_args()

    p = Path(args.gcode)
    if not p.exists():
        raise SystemExit(f"G-code file not found: {p}")

    non_empty = 0
    for layer in range(args.max_layer + 1):
        segs = parse_layer_segments(p, layer)
        if segs:
            non_empty += 1
            print(f"layer={layer:4d} segments={len(segs)}")

    if non_empty == 0:
        print("No layers with extrusion segments were detected in the inspected range.")


if __name__ == "__main__":
    main()
