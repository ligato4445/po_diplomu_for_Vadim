from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def run_render_batch(config: str, start: int, end: int, step: int) -> int:
    out_dir = Path("output/expected_batch")
    out_dir.mkdir(parents=True, exist_ok=True)

    report = []
    rc_fail = 0
    for layer in range(start, end + 1, step):
        out_path = out_dir / f"layer_{layer:05d}.png"
        cmd = [
            "python",
            "main.py",
            "--mode",
            "render-ref",
            "--layer",
            str(layer),
            "--config",
            config,
            "--out",
            str(out_path),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        ok = p.returncode == 0
        if not ok:
            rc_fail += 1
        report.append(
            {
                "layer": layer,
                "ok": ok,
                "stdout": p.stdout.strip(),
                "stderr": p.stderr.strip(),
                "output": str(out_path),
            }
        )

    rep_path = Path("output/expected_batch/report.json")
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved report: {rep_path}")
    print(f"Total: {len(report)}, failed: {rc_fail}")
    return 1 if rc_fail else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline G-code reference rendering batch")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()

    raise SystemExit(run_render_batch(args.config, args.start, args.end, args.step))


if __name__ == "__main__":
    main()
