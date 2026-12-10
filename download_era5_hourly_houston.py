"""
download_era5_hourly_houston.py  (standalone)
---------------------------------------------
Download hourly ERA5 single-level fields (u10, v10, swh) for the Houston bbox,
1 January - 30 June 2024, from the Copernicus CDS. One NetCDF file per month is
saved to the folder given by HDR_ERA5_HOURLY, else ./era5_hourly_houston.

This script is self-contained (no project imports). Needs only a working
~/.cdsapirc (you already have one) and `pip install cdsapi`. Files are read later
with h5py. Re-running skips months already present. The whole download is only a
few MB (the bbox is tiny); any wait is the CDS queue, not the transfer.

Run:
    python download_era5_hourly_houston.py
"""

import calendar
import os
import sys
from pathlib import Path

import cdsapi

# --- fixed parameters (must match the experiment's tv_config.py) -----------
ERA5_DIR = Path(os.environ.get("HDR_ERA5_HOURLY", Path(__file__).resolve().parent / "era5_hourly_houston"))
# bbox: 29.0-30.2 N, 95.5-94.0 W. CDS area order is [North, West, South, East].
AREA = [30.2, -95.5, 29.0, -94.0]
YEAR = 2024
MONTHS = [1, 2, 3, 4, 5, 6]
VARIABLES = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "significant_height_of_combined_wind_waves_and_swell",
]
HOURS = [f"{h:02d}:00" for h in range(24)]


def main():
    ERA5_DIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    for m in MONTHS:
        out = ERA5_DIR / f"era5_houston_{YEAR}_{m:02d}.nc"
        if out.exists() and out.stat().st_size > 0:
            print(f"[skip] {out.name} already present", flush=True)
            continue
        ndays = calendar.monthrange(YEAR, m)[1]
        days = [f"{d:02d}" for d in range(1, ndays + 1)]
        print(f"[download] {YEAR}-{m:02d}  ({ndays} days x 24 h) -> {out.name}", flush=True)
        # Download to a temp file and rename on success, so an interrupted month
        # (e.g. a reboot) never leaves a half-written .nc that would be skipped.
        tmp = out.with_suffix(".part")
        if tmp.exists():
            tmp.unlink()
        client.retrieve(
            "reanalysis-era5-single-levels",
            {
                "product_type": "reanalysis",
                "variable": VARIABLES,
                "year": str(YEAR),
                "month": f"{m:02d}",
                "day": days,
                "time": HOURS,
                "area": AREA,
                "data_format": "netcdf",
                "download_format": "unarchived",
            },
            str(tmp),
        )
        os.replace(tmp, out)
        print(f"[done] {out.name}  ({out.stat().st_size/1e6:.1f} MB)", flush=True)
    print("All months downloaded.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("If the request stalls in the CDS queue, just re-run later; finished "
              "months are skipped.", file=sys.stderr)
        raise
