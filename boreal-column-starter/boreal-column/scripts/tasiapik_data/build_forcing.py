"""Daily forcing for the Tasiapik Valley, 1980-2024.

Air temperature: local station where available (VDTSILA, 136 m, next to the
profiles; else UMIROCA, 59 m, coast; else VDTBUTS, 182 m), each corrected to
VDTSILA by a monthly mean offset over the overlap, else ERA5 corrected the same
way. Shortwave and precipitation: ERA5 (Open-Meteo archive). Station snow
depth is kept separately for validation.
"""
import json, re
import numpy as np, pandas as pd

def station(path):
    rows = []
    for l in open(path, encoding="latin-1"):
        m = re.match(r"^(\d{5})(\w{7})([+-]\d{8})([+-]\d{8})(\d{8})\s*(\d+_CM)?\s*(-?[\d.]+(?:[eE][-+]?\d+)?)\s*$", l.rstrip())
        if m: rows.append((m.group(5), m.group(6) or "", float(m.group(7))))
    d = pd.DataFrame(rows, columns=["date", "label", "v"]); d["date"] = pd.to_datetime(d["date"])
    return d

def series(path):
    return station(path).set_index("date")["v"].sort_index()

era = json.load(open("raw/era5/tasiapik_1980_2024.json"))["daily"]
E = pd.DataFrame({k: v for k, v in era.items() if k != "time"}, index=pd.to_datetime(era["time"]))
idx = E.index
sil = series("raw/station/VDTSILA_airT/Jour_DLY.txt").reindex(idx)
but = series("raw/station/VDTBUTS_airT/Jour_DLY.txt").reindex(idx)
roc = series("raw/station/UMIROCA_airT/Jour_DLY.txt").reindex(idx)
era_t = E["temperature_2m_mean"]
sil[(sil < -50) | (sil > 40)] = np.nan; but[(but < -50) | (but > 40)] = np.nan; roc[(roc < -50) | (roc > 40)] = np.nan

def monthly_offset(target, src):
    both = pd.concat([target, src], axis=1).dropna()
    off = (both.iloc[:, 0] - both.iloc[:, 1]).groupby(both.index.month).mean()
    return src + src.index.month.map(off).values, len(both), off.round(2).to_dict()

airT = sil.copy()
report = {}
for name, src in [("UMIROCA", roc), ("VDTBUTS", but), ("ERA5", era_t)]:
    corr, n, off = monthly_offset(sil if name != "ERA5" else airT, src)
    report[name] = (n, off)
    airT = airT.fillna(corr)
source = pd.Series("ERA5", index=idx)
source[but.notna()] = "VDTBUTS"; source[roc.notna()] = "UMIROCA"; source[sil.notna()] = "VDTSILA"

F = pd.DataFrame({
    "T_air": airT,
    "T_air_era5_raw": era_t,
    "SW": E["shortwave_radiation_sum"] * 1e6 / 86400.0,          # W/m^2, daily mean
    "precip": E["precipitation_sum"] / 1000.0,                      # m water / day
    "snowfall_era5_cm": E["snowfall_sum"],
    "source": source,
})
F.index.name = "date"
F.to_csv("proc/forcing_tasiapik.csv", float_format="%.4f")
snow = series("raw/station/VDTSILA_snow/Jour_DLY.txt"); snow[(snow < -0.05) | (snow > 3)] = np.nan
snow.clip(lower=0).rename("snow_depth_m").to_frame().to_csv("proc/snow_VDTSILA.csv", float_format="%.3f")
for k, (n, off) in report.items(): print(f"{k}: overlap {n} days, monthly offset to VDTSILA {off}")
print(F["source"].value_counts().to_dict())
ann = F["T_air"].groupby(F.index.year).mean()
print("MAAT by decade:", {f"{d}s": round(ann[(ann.index >= d) & (ann.index < d + 10)].mean(), 2) for d in [1980, 1990, 2000, 2010, 2020]})
print("annual precip (mm):", round(F["precip"].groupby(F.index.year).sum().mean() * 1000), " mean SW W/m2:", round(F["SW"].mean(), 1))
