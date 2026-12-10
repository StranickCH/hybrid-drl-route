"""
era5_hourly.py -- hourly ERA5 reader for Section 5.10 (wind u10/v10 and significant wave height on
their own CDS grids, bilinear interpolation to any target axes). Self-contained; reads the NetCDF files
written by download_era5_hourly_houston.py with h5py.

The folder is taken from the environment variable HDR_ERA5_HOURLY, else ./era5_hourly_houston next to
this file.
"""
import os
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

# Paper grid nodes (60 x 80, node convention of run_experiments.py), default target of fields_at
CELL_LAT = 29.0 + np.arange(60) / 59 * (30.2 - 29.0)
CELL_LON = -95.5 + np.arange(80) / 79 * (-94.0 - (-95.5))

ERA5_DIR = Path(os.environ.get("HDR_ERA5_HOURLY", Path(__file__).resolve().parent / "era5_hourly_houston"))


# ===========================================================================
# ERA5 hourly store (read with h5py -- netCDF4/xarray have DLL conflicts here)
# ===========================================================================
class Era5Store:
    """
    Loads hourly ERA5 single-level fields (u10, v10, swh) for the bbox into memory
    and bilinearly interpolates to the 60x80 cell centres on demand.

    Handles the current CDS layout, where `data_format=netcdf` returns a ZIP per
    request containing two NetCDF members on DIFFERENT grids:
      - the atmospheric stream with u10, v10 (0.25 deg grid);
      - the wave stream with swh (coarser 0.5 deg grid).
    Wind and wave are therefore stored separately, each with its own lat/lon, and
    each field is interpolated on its own source grid. Plain (unzipped) .nc/.h5
    files with all three variables on one grid are also supported.

    CDS names handled: time axis 'valid_time' (new) or 'time' (old);
    'latitude'/'longitude'; fields 'u10','v10','swh'.
    """

    def __init__(self, era5_dir=ERA5_DIR):
        self.era5_dir = Path(era5_dir)
        files = sorted(self.era5_dir.glob("*.nc")) + sorted(self.era5_dir.glob("*.h5"))
        if not files:
            raise FileNotFoundError(
                f"No ERA5 files in {self.era5_dir}. Run download_era5_hourly_houston.py first."
            )

        wt, u10, v10, wind_lat, wind_lon = [], [], [], None, None
        vt, swh, wave_lat, wave_lon = [], [], None, None
        for fp in files:
            for h in _iter_nc_members(fp):
                with h:
                    keys = set(h.keys())
                    lat = h["latitude"][:].astype(np.float64)
                    lon = h["longitude"][:].astype(np.float64)
                    lon = np.where(lon > 180.0, lon - 360.0, lon)  # 0..360 -> -180..180
                    tkey = "valid_time" if "valid_time" in keys else "time"
                    t = _decode_time(h[tkey][:], dict(h[tkey].attrs))
                    if "u10" in keys and "v10" in keys:
                        wt.append(t)
                        u10.append(_read_scaled(h, "u10"))
                        v10.append(_read_scaled(h, "v10"))
                        if wind_lat is None:
                            wind_lat, wind_lon = lat, lon
                    if "swh" in keys:
                        vt.append(t)
                        swh.append(_read_scaled(h, "swh"))
                        if wave_lat is None:
                            wave_lat, wave_lon = lat, lon

        if not wt or not vt:
            raise RuntimeError("ERA5 files missing wind (u10/v10) or wave (swh) streams.")

        self.wind_times, self.wind_lat, self.wind_lon, (self.u10, self.v10) = \
            _assemble(wt, wind_lat, wind_lon, [u10, v10])
        self.wave_times, self.wave_lat, self.wave_lon, (self.swh,) = \
            _assemble(vt, wave_lat, wave_lon, [swh])

        # The wave (swh) grid is coarse (0.5 deg) and has NaN over land / near shore;
        # bilinear with a NaN corner would poison navigable cells. Fill each slice
        # with the nearest finite value so Hs is defined everywhere in the bbox.
        self.u10 = _fill_nan_nearest(self.u10)
        self.v10 = _fill_nan_nearest(self.v10)
        self.swh = _fill_nan_nearest(self.swh)

        self.times = self.wind_times                       # master hourly axis
        self._index = {np.datetime64(t, "h"): i for i, t in enumerate(self.times)}
        print(f"[Era5Store] {len(self.times)} hourly steps "
              f"{self.times[0]} .. {self.times[-1]}  "
              f"wind {self.u10.shape[1]}x{self.u10.shape[2]}  "
              f"wave {self.swh.shape[1]}x{self.swh.shape[2]}")

    # -- time helpers -------------------------------------------------------
    def hours(self, month=None):
        """Sorted list of available hourly timestamps, optionally filtered by month."""
        ts = self.times
        if month is not None:
            ts = ts[(ts.astype("datetime64[M]").astype(int) % 12 + 1) == month]
        return list(ts)

    def months_hours(self, months):
        ts = self.times
        m = (ts.astype("datetime64[M]").astype(int) % 12 + 1)
        return list(ts[np.isin(m, months)])

    def nearest(self, t):
        """Nearest available hour index on the master (wind) axis."""
        return _nearest(self.times, t)

    # -- field access -------------------------------------------------------
    def fields_at(self, t):
        """Return (wind_speed[60,80], hs[60,80]) bilinearly interpolated at hour t.
        Wind and wave are looked up on their own grids and time axes."""
        iw = _nearest(self.wind_times, t)
        u = _bilinear(self.wind_lat, self.wind_lon, self.u10[iw], CELL_LAT, CELL_LON)
        v = _bilinear(self.wind_lat, self.wind_lon, self.v10[iw], CELL_LAT, CELL_LON)
        iv = _nearest(self.wave_times, t)
        hs = _bilinear(self.wave_lat, self.wave_lon, self.swh[iv], CELL_LAT, CELL_LON)
        wind_speed = np.sqrt(u * u + v * v).astype(np.float32)
        return wind_speed, hs.astype(np.float32)

    def iter_fields(self, t_lo, t_hi):
        """Yield (t, wind_speed[60,80], hs[60,80]) for timestamps in [t_lo, t_hi]."""
        sel = (self.times >= np.datetime64(t_lo, "h")) & (self.times <= np.datetime64(t_hi, "h"))
        for t in self.times[sel]:
            ws, hs = self.fields_at(t)
            yield t, ws, hs


def _iter_nc_members(path):
    """Yield open h5py.File handles for each NetCDF in `path`, whether `path` is a
    plain NetCDF4/HDF5 file or a ZIP of NetCDF members (current CDS behaviour)."""
    import io
    import zipfile
    import h5py

    if zipfile.is_zipfile(path):
        z = zipfile.ZipFile(path)
        for name in z.namelist():
            if name.lower().endswith((".nc", ".h5", ".hdf5", ".nc4")):
                yield h5py.File(io.BytesIO(z.read(name)), "r")
    else:
        yield h5py.File(path, "r")


def _assemble(times_list, lat, lon, field_lists):
    """Concat per-file arrays, sort by time, make lat/lon ascending.
    Returns (times, lat, lon, tuple_of_fields)."""
    times = np.concatenate(times_list).astype("datetime64[h]")
    order = np.argsort(times)
    times = times[order]
    fields = [np.concatenate(fl, axis=0)[order] for fl in field_lists]
    # Drop duplicate timestamps (e.g. April present both as a standalone month file
    # and inside a combined Apr-Jun file), keeping the first occurrence.
    times, keep = np.unique(times, return_index=True)
    fields = [f[keep] for f in fields]
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        fields = [f[:, ::-1, :] for f in fields]
    if lon[0] > lon[-1]:
        lon = lon[::-1]
        fields = [f[:, :, ::-1] for f in fields]
    return times, lat, lon, tuple(fields)


def _fill_nan_nearest(arr3d):
    """Fill NaNs in a [T, lat, lon] array, slice by slice, with the nearest finite
    value. An all-NaN slice is set to 0. Used for the coarse coastal wave grid."""
    from scipy import ndimage

    out = np.array(arr3d, dtype=np.float32, copy=True)
    for k in range(out.shape[0]):
        sl = out[k]
        mask = ~np.isfinite(sl)
        if not mask.any():
            continue
        if mask.all():
            out[k] = 0.0
            continue
        idx = ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True)
        out[k] = sl[tuple(idx)]
    return out


def _nearest(times, t):
    """Nearest index in a sorted datetime64 array for hour t."""
    t = np.datetime64(t, "h")
    i = int(np.searchsorted(times, t))
    i = min(max(i, 0), len(times) - 1)
    if i > 0 and abs((times[i - 1] - t).astype("timedelta64[h]").astype(int)) < \
            abs((times[i] - t).astype("timedelta64[h]").astype(int)):
        i -= 1
    return i


def _read_scaled(h, name):
    """Read a variable applying CDS scale_factor/add_offset if present.
    Attributes may be numpy scalars or 1-element arrays, so coerce defensively."""
    def _scalar(v, default):
        if v is None:
            return default
        return float(np.asarray(v).ravel()[0])

    ds = h[name]
    raw = ds[:]
    a = dict(ds.attrs)
    fill = a.get("_FillValue", a.get("missing_value", None))
    arr = raw.astype(np.float32)
    if fill is not None:
        arr = np.where(raw == np.asarray(fill).ravel()[0], np.nan, arr)
    sf = _scalar(a.get("scale_factor"), 1.0)
    off = _scalar(a.get("add_offset"), 0.0)
    if sf != 1.0 or off != 0.0:
        arr = arr * sf + off
    return arr


def _decode_time(t_raw, attrs):
    """Decode a CDS time axis to datetime64[h]."""
    units = attrs.get("units", b"")
    if isinstance(units, bytes):
        units = units.decode("utf-8", "ignore")
    t_raw = np.asarray(t_raw).astype("int64")
    if "since" in units:
        # e.g. "hours since 1900-01-01" or "seconds since 1970-01-01"
        step, _, epoch = units.partition(" since ")
        epoch = np.datetime64(epoch.strip().replace(" ", "T").split(".")[0])
        step = step.strip().lower()
        unit = {"seconds": "s", "hours": "h", "days": "D", "minutes": "m"}.get(step, "s")
        return (epoch + t_raw.astype(f"timedelta64[{unit}]")).astype("datetime64[h]")
    # Already an absolute epoch-seconds axis (common for 'valid_time').
    return (np.datetime64("1970-01-01T00:00:00") +
            t_raw.astype("timedelta64[s]")).astype("datetime64[h]")


def _bilinear(src_lat, src_lon, field, tgt_lat, tgt_lon):
    """Bilinear interpolation of `field` (on ascending src_lat/src_lon) to target axes."""
    # Indices of lower bracket for each target coordinate.
    def _idx(src, tgt):
        j = np.clip(np.searchsorted(src, tgt) - 1, 0, len(src) - 2)
        w = (tgt - src[j]) / (src[j + 1] - src[j])
        return j, np.clip(w, 0.0, 1.0)

    jr, wr = _idx(src_lat, tgt_lat)      # [60]
    jc, wc = _idx(src_lon, tgt_lon)      # [80]
    f00 = field[np.ix_(jr, jc)]
    f01 = field[np.ix_(jr, jc + 1)]
    f10 = field[np.ix_(jr + 1, jc)]
    f11 = field[np.ix_(jr + 1, jc + 1)]
    wr2 = wr[:, None]
    wc2 = wc[None, :]
    top = f00 * (1 - wc2) + f01 * wc2
    bot = f10 * (1 - wc2) + f11 * wc2
    return top * (1 - wr2) + bot * wr2
