"""Everything the Tasiapik page shows, computed from the calibrated model.

  python scripts/07_tasiapik_outputs.py      # -> results/tasiapik_outputs.npz

  * best fit and a 40-member posterior ensemble on the observed window (2014-2018)
  * error table (calibration / held-out year) for the full model and the ablations
  * 1980-2024 hindcast of the ground at the four sites
  * "what would it take": ground temperature at 1 m as a function of snow and warming
"""
import sys, time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcc import tasiapik as tk

ROOT = Path(__file__).resolve().parents[1]
N_ENS = 40
HEAT_DEPTH = 4.2       # depth shown in the heat maps (m)


def rmse_table(z, P):
    at, _, _ = jax.jit(lambda z: tk.predict(z, P))(jnp.asarray(z))
    rows = []
    for k, (m, o) in enumerate(zip(at, P.obs)):
        e = np.asarray(m) - o
        rows.append([np.sqrt(np.nanmean(e[P.cal] ** 2)),
                     np.sqrt(np.nanmean(e[~P.cal] ** 2)) if np.isfinite(e[~P.cal]).any() else np.nan])
    return np.array(rows)


def main():
    t0 = time.time()
    D = tk.load(str(ROOT / "data/tasiapik"))
    P = tk.problem(D)
    fit = np.load(ROOT / "results/tasiapik_fit.npz")
    z, cov, mu = fit["z"], fit["cov"], fit["mu"]
    names = list(fit["names"])
    out = {}

    # ---- best fit on the observed window --------------------------------------------
    at, station, sims = jax.jit(lambda z: tk.predict(z, P))(jnp.asarray(z))
    cells = tk.ZC < HEAT_DEPTH
    for k, s in enumerate(tk.SITES):
        T, depth, ice = sims[k]
        out[f"model_{s}"] = np.asarray(at[k], np.float32)
        out[f"profile_{s}"] = np.asarray(T)[:, cells].astype(np.float32)
        out[f"snow_{s}"] = np.asarray(depth, np.float32)
        out[f"ice_{s}"] = np.asarray(ice, np.float32)
        out[f"obs_{s}"] = P.obs[k].astype(np.float32)
        out[f"depths_{s}"] = P.depths[k]
    out["zc"] = tk.ZC[cells]
    out["dates"] = np.array(D["dates"].strftime("%Y-%m-%d"), dtype="U10")
    out["station_model"] = np.asarray(station, np.float32)
    out["station_obs"] = P.snow_obs.astype(np.float32)
    out["station_dates"] = np.array(pd.date_range(D["dates"][0] - pd.Timedelta(days=len(D["W_spin"])),
                                                  D["dates"][-1]).strftime("%Y-%m-%d"), dtype="U10")
    print(f"best fit done ({time.time() - t0:.0f} s)")

    # ---- posterior ensemble -------------------------------------------------------------
    rng = np.random.default_rng(0)
    L = np.linalg.cholesky(cov + 1e-10 * np.eye(len(z)))
    Z = z + rng.standard_normal((N_ENS, len(z))) @ L.T
    out["Z"] = Z
    f_at = jax.jit(lambda z: tk.predict(z, P)[0])
    ens = [[] for _ in tk.SITES]
    for i in range(N_ENS):
        a = f_at(jnp.asarray(Z[i]))
        for k in range(len(tk.SITES)):
            ens[k].append(np.asarray(a[k], np.float32))
    for k, s in enumerate(tk.SITES):
        E = np.stack(ens[k])
        out[f"band_{s}"] = np.percentile(E, [5, 50, 95], axis=0).astype(np.float32)
    print(f"ensemble done ({time.time() - t0:.0f} s)")

    # ---- errors: prior, full model, ablations -----------------------------------------
    table = {"prior": rmse_table(mu, P), "full": rmse_table(z, P)}
    for tag in ["no_gw", "no_inf"]:
        f = ROOT / f"results/tasiapik_{tag}.npz"
        if f.exists():
            table[tag] = rmse_table(np.load(f)["z"], P)
    for k, v in table.items():
        out[f"rmse_{k}"] = v
        print(f"  rmse {k:7s}", np.round(v, 2).tolist())

    # ---- hindcast 1980-2024 (free-running snow model: no station data before 2012) ----
    F = D["F"]
    def arr(a, b):
        f = F.loc[a:b]
        return jnp.asarray(np.stack([f.T_air.values, f.SW.values, f.precip.values,
                                     f.index.dayofyear.values.astype(float), f.snow_obs.values], axis=1)), f.index
    W_spin, _ = arr("1980-01-01", "1989-12-31")
    W_h, idx = arr("1980-01-01", "2024-12-31")
    rec = lambda T, d: jnp.stack([tk.interp_depths(T[None], np.array([1.0]))[0, 0], tk.frost_depth(T), d])

    @jax.jit
    def hind(zz):
        prm = tk.decode(zz)
        return jnp.stack([tk.simulate(tk.site_params(prm, i), W_spin, W_h, assimilate=False, record=rec)
                          for i in range(len(tk.SITES))])          # (sites, days, 3)

    years = idx.year.values
    yrs = np.arange(1981, 2025)
    winter = np.where(idx.month >= 7, years + 1, years)            # winter labelled by its spring
    H = []
    for i in range(N_ENS):
        h = np.asarray(hind(jnp.asarray(Z[i])))
        magt = np.stack([[h[k, years == y, 0].mean() for y in yrs] for k in range(len(tk.SITES))])
        frost = np.stack([[h[k, winter == y, 1].max() for y in yrs] for k in range(len(tk.SITES))])
        snow = np.stack([[h[k, winter == y, 2].max() for y in yrs] for k in range(len(tk.SITES))])
        H.append(np.stack([magt, frost, snow]))
    H = np.stack(H)                                                # (ens, 3, sites, years)
    out["hind_years"] = yrs
    out["hind"] = np.percentile(H, [5, 50, 95], axis=0).astype(np.float32)   # (3 pct, 3 vars, sites, years)
    T_air = F.T_air
    out["hind_tair"] = np.array([T_air[T_air.index.year == y].mean() for y in yrs], np.float32)
    print(f"hindcast done ({time.time() - t0:.0f} s)")

    # ---- what would it take: MAGT at 1 m vs snow and warming --------------------------
    W_s, _ = arr("2014-07-01", "2024-06-30")                      # today's climate, cycled
    snows = np.geomspace(0.05, 1.6, 22)
    warms = np.linspace(-4.0, 3.0, 15)
    prm = tk.decode(jnp.asarray(z))
    k_lls = tk.SITES.index("LLS")
    rec1 = lambda T, d: tk.interp_depths(T[None], np.array([1.0]))[0, 0]

    @jax.jit
    def magt(s, dT):
        sp = dict(tk.site_params(prm, k_lls))
        sp["snow"] = s
        sp["T_gw"] = sp["T_gw"] + dT          # groundwater warms with the climate
        T1 = tk.simulate(sp, W_s, W_s, warming=dT, assimilate=False, record=rec1)
        last = T1[-730:]
        return jnp.stack([T1.mean(), last.max()])

    grid = jax.vmap(jax.vmap(magt, in_axes=(0, None)), in_axes=(None, 0))(jnp.asarray(snows), jnp.asarray(warms))
    out["phase_snow"] = snows
    out["phase_warm"] = warms
    out["phase"] = np.asarray(grid, np.float32)                     # (warm, snow, [mean, max of last 2 y])
    out["post_snow"] = np.array([np.exp(np.quantile(Z[:, names.index(f"snow_{s}")], [0.05, 0.5, 0.95]))
                                 for s in tk.SITES])
    print(f"phase map done ({time.time() - t0:.0f} s)")

    out["z"], out["cov"], out["names"], out["mu"], out["sd"] = z, cov, np.array(names), mu, fit["sd"]
    np.savez_compressed(ROOT / "results/tasiapik_outputs.npz", **out)

# from numpy import load
if __name__ == "__main__":
    # data = load('results/tasiapik_outputs.npz')
    # lst = data.files
    # for item in lst:
    #     print(item)
        # print(data[item])
    main()
