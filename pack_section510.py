# -*- coding: utf-8 -*-
"""Packs the Section 5.10 results for Zenodo (results/ and *.zip are not in git, see .gitignore).

section510_results.zip - trained PPO-static / PPO-dist models, per-episode CSV files, Table 9,
                         control, reproducibility check, re-check summary and Fig. 12.
                         With --data also the hourly ERA5 files (era5_hourly_houston/*.nc, a few MB).

Run from the repository folder:  python pack_section510.py [--data] [--root FOLDER]
"""
import argparse
import glob
import os
import zipfile

PATTERNS = [
    "results/section510/*.csv", "results/section510/*.md", "results/section510/*.json",
    "results/section510/*.npz", "results/section510/models/ppo_*_seed?.zip",
    "results/section510/recheck/*.csv", "results/section510/recheck/*.md",
    "results/section510/recheck/fig12.*",
]
DATA = ["era5_hourly_houston/*.nc"]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=here)
    ap.add_argument("--data", action="store_true")
    a = ap.parse_args()
    out = os.path.join(here, "section510_results.zip")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in PATTERNS + (DATA if a.data else []):
            files = sorted(glob.glob(os.path.join(a.root, p)))
            if not files:
                print("not found:", p)
            for f in files:
                z.write(f, os.path.relpath(f, a.root).replace("\\", "/")); n += 1
    print(f"{n} files -> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
