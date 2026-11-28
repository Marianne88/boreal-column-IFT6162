"""Sensor QC for the Tasiapik profiles.

1. Drop broken sensors (spikes to -40, coverage < 25 %, or inconsistent with neighbours).
2. Offset correction: every spring, meltwater refreezing brings the whole profile to 0 degC
   for weeks (zero curtain). During that isothermal plateau each probe reads its own
   constant offset (0.1-0.6 degC, within the 5TM +-1 degC spec). Subtract the median
   plateau reading of each probe.
"""
import numpy as np, pandas as pd, json

BAD = {"LLS": [1.2, 1.4, 1.7, 1.8], "T": [0.4], "MS": [], "LH": []}
out = {}
for s in ["LH", "LLS", "MS", "T"]:
    d = pd.read_csv(f"proc/tasiapik_{s}_daily.csv", index_col=0, parse_dates=True)
    d.columns = [float(c) for c in d.columns]
    d = d.drop(columns=BAD[s])
    d = d.where(d > -30)
    spring = d.index.month.isin([4, 5, 6])
    roll = d.rolling(9, center=True).std()
    plateau = (roll < 0.03) & (d > -0.3) & (d < 1.0) & spring[:, None]
    # require the profile as a whole to be isothermal near 0 (not a deep sensor that is just slow)
    shallow = d[d.columns[d.columns <= 0.4]]
    surf_iso = (shallow.max(axis=1) < 1.0) & (shallow.min(axis=1) > -0.3)
    plateau = plateau & surf_iso.values[:, None]
    off, nday = {}, {}
    for c in d.columns:
        v = d.loc[plateau[c], c]
        nday[c] = int(v.size)
        froze = d[c].min() < -0.5          # only probes that froze sit in the zero curtain
        off[c] = float(v.median()) if (v.size >= 10 and froze) else np.nan
    off = pd.Series(off)
    print(s, "plateau days per probe:", nday)
    print(s, "offsets:", off.round(2).to_dict())
    fill = off.median()
    corr = d - off.fillna(fill)
    corr.index.name = "date"
    corr.to_csv(f"proc/obs_{s}.csv", float_format="%.3f")
    out[s] = {"dropped": BAD[s], "offsets": {str(k): (None if np.isnan(v) else round(v, 3)) for k, v in off.items()},
              "fill_offset": round(float(fill), 3), "plateau_days": {str(k): v for k, v in nday.items()}}
json.dump(out, open("proc/sensor_qc.json", "w"), indent=1)
