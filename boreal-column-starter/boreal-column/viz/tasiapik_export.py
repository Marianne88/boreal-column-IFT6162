"""results/tasiapik_outputs.npz -> viz/tasiapik.html (data inlined into the page).

  python viz/tasiapik_export.py
"""
import base64
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = np.load(os.path.join(ROOT, "results/tasiapik_outputs.npz"), allow_pickle=True)
SITES = ["LH", "LLS", "MS", "T"]
NAMES = {"LH": "Lichens and herbs", "LLS": "Lichens and low shrubs", "MS": "Medium shrubs", "T": "Spruce stand"}
DISP = np.round(np.arange(0.05, 4.2001, 0.05), 3)       # display depths of the heat maps (m)
T_LO, T_HI = -20.0, 20.0


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def q8(T):
    """Temperature -> uint8 (0..254), 255 = missing."""
    q = np.round((np.clip(T, T_LO, T_HI) - T_LO) / (T_HI - T_LO) * 254)
    return np.where(np.isfinite(T), q, 255).astype(np.uint8)


def q16(T):
    """Temperature -> int16 hundredths of a degree, -32768 = missing."""
    return np.where(np.isfinite(T), np.round(np.nan_to_num(T) * 100), -32768).astype(np.int16)


def measured_on_grid(obs, depths, max_gap=1.05):
    """Linear interpolation of the sensors to the display depths, day by day.

    Blank above nothing (the 0.1 m sensor is used up to the surface), blank below the deepest
    working sensor and across gaps wider than max_gap between working sensors.
    """
    out = np.full((obs.shape[0], len(DISP)), np.nan)
    for t in range(obs.shape[0]):
        ok = np.isfinite(obs[t])
        if ok.sum() < 2:
            continue
        d, v = depths[ok], obs[t, ok]
        row = np.interp(DISP, d, v, left=v[0], right=np.nan)
        row[DISP > d[-1] + 1e-9] = np.nan
        j = np.clip(np.searchsorted(d, DISP) , 1, len(d) - 1)
        wide = (d[j] - d[j - 1]) > max_gap
        inside = (DISP > d[0]) & (DISP < d[-1])
        row[wide & inside] = np.nan
        out[t] = row
    return out


def model_on_grid(profile, zc):
    return np.stack([np.interp(DISP, zc, p) for p in profile])


dates = [str(d) for d in R["dates"]]
split = dates.index("2017-07-01")
data = {
    "dates0": dates[0], "n": len(dates), "split": split, "disp": DISP.tolist(),
    "T_lo": T_LO, "T_hi": T_HI, "sites": [],
}
zc = R["zc"]
for s in SITES:
    depths = R[f"depths_{s}"]
    obs, model, band = R[f"obs_{s}"].astype(float), R[f"model_{s}"].astype(float), R[f"band_{s}"].astype(float)
    obs_ok = np.isfinite(obs).any(axis=1)
    rec = {
        "key": s, "name": NAMES[s], "depths": depths.tolist(),
        "heat_obs": b64(q8(measured_on_grid(obs, depths)).T),       # rows = depth, cols = day
        "heat_mod": b64(q8(model_on_grid(R[f"profile_{s}"], zc)).T),
        "obs": b64(q16(obs)), "lo": b64(q16(band[0])), "mid": b64(q16(band[1])), "hi": b64(q16(band[2])),
        "best": b64(q16(model)),
        "snow": [round(float(v), 3) for v in R[f"snow_{s}"]],
        "obs_days": [int(np.argmax(obs_ok)), int(len(obs_ok) - 1 - np.argmax(obs_ok[::-1]))],
    }
    data["sites"].append(rec)

# station snow, from Sep 2012
sd = [str(d) for d in R["station_dates"]]
i0 = sd.index("2012-09-01")
data["station"] = {"date0": sd[i0], "obs": [None if not np.isfinite(v) else round(float(v), 3) for v in R["station_obs"][i0:]],
                   "model": [round(float(v), 3) for v in R["station_model"][i0:]], "split": sd.index("2017-07-01") - i0}
data["snow_factor"] = np.round(R["post_snow"], 3).tolist()

# error table
data["rmse"] = {k[5:]: np.round(R[k], 2).tolist() for k in R.files if k.startswith("rmse_")}

# hindcast
H = R["hind"]                       # (pct, var, site, year)
data["hind"] = {"years": R["hind_years"].tolist(), "tair": np.round(R["hind_tair"], 2).tolist(),
                "magt": np.round(H[:, 0], 2).tolist(), "frost": np.round(H[:, 1], 2).tolist(),
                "snow": np.round(H[:, 2], 2).tolist()}

# phase map
data["phase"] = {"snow": np.round(R["phase_snow"], 4).tolist(), "warm": np.round(R["phase_warm"], 3).tolist(),
                 "mean": np.round(R["phase"][..., 0], 2).tolist(), "max": np.round(R["phase"][..., 1], 2).tolist()}

# parameter table
names = [str(n) for n in R["names"]]
Z = R["Z"]
LOGIT = {"theta", "f_inf", "evap"}
def inv(n, u):
    base = n.rsplit("_", 1)[0] if n.rsplit("_", 1)[-1] in SITES else n
    return 1 / (1 + np.exp(-u)) if base in LOGIT else u if base == "T_gw" else np.exp(u)
data["params"] = {n: [round(float(inv(n, R["z"][i])), 4)] + [round(float(v), 4) for v in np.quantile(inv(n, Z[:, i]), [0.05, 0.95])]
                  + [round(float(inv(n, R["mu"][i])), 4)] for i, n in enumerate(names)}


# ------------------------------------------------------------------
# Optimal-control results
# ------------------------------------------------------------------
control_path = os.path.join(ROOT, "results/tasiapik_control_outputs.npz")

def clean(a, nd=3):
    """Round, and turn NaN/inf into None so the JSON stays valid."""
    a = np.asarray(a, dtype=float)
    out = np.round(a, nd).astype(object)
    out[~np.isfinite(a)] = None
    return out.tolist()

control = None
if os.path.exists(control_path):
    with np.load(control_path, allow_pickle=True) as c:
        def scen(p):
            return {"names": [str(n) for n in c[f"{p}_names"]],
                    "cover": clean(c[f"{p}_cover"]), "snow": clean(c[f"{p}_snow"]),
                    "t1m": clean(c[f"{p}_t1m"]), "reward": clean(c[f"{p}_reward"], 4),
                    "J": clean(c[f"{p}_J"], 4), "disturbance": None}
        control = {"years": c["years"].tolist(), "t_thr": float(c["t_thr"]),
                   "scenarios": {"nominal": scen("nom"), "true": scen("true")},
                   "gains": {"groups": [str(g) for g in c["gain_groups"]],
                             "actions": [str(a) for a in c["gain_actions"]],
                             "norms": clean(c["gain_norms"], 6)}}
        control["scenarios"]["true"]["disturbance"] = clean(c["disturbance"])
    print("control results included")
else:
    print("no control results found, section will be hidden")
data["control"] = control


js = json.dumps(data, separators=(",", ":"))
assert "</script" not in js
tpl = open(os.path.join(HERE, "tasiapik_template.html")).read()
html = tpl.replace("/*__DATA__*/null", js)
open(os.path.join(HERE, "tasiapik.html"), "w").write(html)
print(f"wrote viz/tasiapik.html ({len(html) / 1e6:.2f} MB)")
