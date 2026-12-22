#!/usr/bin/env python3
"""Build the Round 09 pre-check pod bundle: experiments/round09_check/release/round09-check.zip.

The submission files come from the working tree (what would be tagged), so the pod tests exactly the
bytes on disk. A manifest with SHA-256 of every packed file is included and printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "experiments/round09_check"
FIT = ROOT / "experiments/fit_round07"
SUBMISSION = ["prepare.sh", "serve.sh", "pyproject.toml", "uv.lock", "submission.yaml",
              "serving/lsm_visible_tokens.py", "scripts/smoke_submission.py"]


def sources():
    files = {name: CHECK / name for name in
             ("check.py", "mixed_load.py", "config.json", "round-09-thresholds.json", "round-10-thresholds.json",
              "START.sh", "README.md")}
    files["lib/screen.py"] = FIT / "screen.py"
    files["tools/run_lmeval.py"] = FIT / "tools/run_lmeval.py"
    for name in ("pyproject.toml", "uv.lock"):
        files[f"runtime/tools/{name}"] = FIT / "runtime/tools" / name
    for folder in ("nltk_data", "bundle/load", "bundle/speed-tokenizer"):  # untracked data, local only
        found = [p for p in sorted((FIT / folder).rglob("*")) if p.is_file() and p.name != ".DS_Store"]
        if not found:
            raise SystemExit(f"missing: {FIT / folder} is empty (data from the fit_round07 bundle)")
        files.update({str(p.relative_to(FIT)): p for p in found})
    for name in SUBMISSION:
        files[f"submission/{name}"] = ROOT / name
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing))
    return files


def build(out):
    files = sources()
    manifest = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sorted(files.items())}
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            info = zipfile.ZipInfo(f"round09_check/{name}", date_time=(2026, 1, 1, 0, 0, 0))
            info.external_attr = (0o755 if path.suffix == ".sh" else 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
        info = zipfile.ZipInfo("round09_check/manifest.json", date_time=(2026, 1, 1, 0, 0, 0))
        archive.writestr(info, json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=CHECK / "release/round09-check.zip")
    args = parser.parse_args()
    manifest = build(args.out)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"{args.out} {args.out.stat().st_size} bytes sha256 {digest}")
    for name in ("submission/serve.sh", "submission/serving/lsm_visible_tokens.py"):
        print(f"  {name} {manifest[name]}")


if __name__ == "__main__":
    main()
