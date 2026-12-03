"""The column at a real site: Tasiapik Valley, Umiujaq, Nunavik (56.56 N, 76.48 W).

Four ground-temperature profiles under four vegetation covers (Lemieux et al. 2020,
Nordicana D70), driven by a merged daily forcing (on-site CEN stations, gap-filled
with ERA5). The same soil physics as `soil.py`; what changes:

  * the soil, snow and canopy coefficients are parameters (a flat vector `z`), so
    the whole simulation is differentiable with respect to them;
  * each site has its own snow catch (wind redistributes snow into shrubs and trees),
    canopy density and organic-layer thickness; the mineral soil and the snow
    physics are shared;
  * snowmelt water that infiltrates frozen ground refreezes and releases its latent
    heat. This is what brings the whole profile to 0 degC within days at the onset
    of melt, which pure conduction cannot do. The refrozen ice is tracked and has to
    melt again later (energy is conserved over the year).

Units: temperature degC, lengths m, snow water equivalent (swe) m of water.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import soil
from .forest import SIGMA, softplus, sturm_conductivity

RHO_W = soil.RHO_W
LV_W = soil.RHO_W * soil.L_FUSION           # J per m^3 of water
SITES = ("LH", "LLS", "MS", "T")
SITE_NAMES = {"LH": "lichens and herbs", "LLS": "lichens and low shrubs",
              "MS": "medium shrubs", "T": "spruce stand"}
EVERGREEN = np.array([0.0, 0.0, 0.0, 1.0])  # share of the canopy that keeps its leaves in winter

# ------------------------------------------------------------------------------------
# Parameters: name, prior median (physical units), prior sd (in the transformed space),
# transform. Per-site parameters give one median per site, in SITES order.
# 9 shared params + 5 per site * 4 sites = 29 params
# ------------------------------------------------------------------------------------
SHARED = [
    ("k_th", 1.5, 0.4, "log"),        # thawed mineral-soil conductivity (W/m/K)
    ("k_ratio", 1.3, 0.25, "log"),    # frozen / thawed conductivity
    ("theta", 0.20, 0.6, "logit"),    # water (or ice) content of the mineral soil above 5 m vs 0.35 in the simplified model
    ("rho_snow", 300.0, 0.25, "log"), # bulk snow density (kg/m^3) -> depth and conductivity
    ("ddf", 0.004, 0.4, "log"),       # degree-day melt factor (m water / degC / day)
    ("f_inf", 0.2, 1.0, "logit"),     # share of meltwater that infiltrates and refreezes logit = log(p/(1-p))
    ("s_station", 1.0, 0.5, "log"),   # snow catch at the weather station (snow-depth sensor)
    ("T_gw", 1.5, 1.0, "lin"),        # groundwater temperature (degC)
    ("lam_gw", 0.3, 1.5, "log"),      # heat exchange with flowing groundwater below the water table (W/m^3/K)
]
PER_SITE = [
    ("snow", [0.7, 0.7, 0.7, 0.7], 1.0, "log"),       # snow on the ground relative to the station sensor
    ("lai", [0.2, 0.4, 1.0, 2.0], 0.5, "log"),        # summer canopy (leaf + stem) area index
    ("d_org", [0.05, 0.05, 0.10, 0.15], 0.5, "log"),  # organic layer thickness (m) bigger species = bigger organic layer
    ("evap", [0.5, 0.5, 0.5, 0.5], 1.0, "logit"),     # share of snow-free net radiation used to evaporate water
    ("z_w", [2.5, 2.5, 2.5, 2.5], 0.5, "log"),        # depth of the water table (m) prior val, may change per site during parameter calibration
]


LOGIT = {"theta", "f_inf", "evap"}


LIN = {"T_gw"}


def transform(name):
    """'log', 'logit' or 'lin' for a parameter name (per-site names end in _SITE)."""
    base = name.rsplit("_", 1)[0] if name.rsplit("_", 1)[-1] in SITES else name
    return "logit" if base in LOGIT else "lin" if base in LIN else "log"


def _fwd(x, t):
    return jnp.log(x) if t == "log" else jnp.log(x / (1 - x)) if t == "logit" else jnp.asarray(x, float)


def _inv(u, t):
    return jnp.exp(u) if t == "log" else jax.nn.sigmoid(u) if t == "logit" else u


def prior():
    """Prior mean and sd of z (the unconstrained parameter vector) and the names of its entries."""
    mu, sd, names = [], [], []
    for n, m, s, t in SHARED:
        mu.append(float(_fwd(m, t))); sd.append(s); names.append(n)
    for n, ms, s, t in PER_SITE:
        for site, m in zip(SITES, ms):
            mu.append(float(_fwd(m, t))); sd.append(s); names.append(f"{n}_{site}")
    return np.array(mu), np.array(sd), names


def decode(z):
    """z (flat, unconstrained) -> dict of physical parameters (per-site ones have shape (4,))."""
    out, i = {}, 0
    for n, _, _, t in SHARED:
        out[n] = _inv(z[i], t); i += 1
    for n, _, _, t in PER_SITE:
        out[n] = _inv(z[i:i + len(SITES)], t); i += len(SITES)
    return out


# ------------------------------------------------------------------------------------
# Soil column for one site
# ------------------------------------------------------------------------------------
N_CELLS, DZ0, DEPTH = 40, 0.03, 25.0
_g0 = soil.make_grid(n=N_CELLS, dz0=DZ0, depth=DEPTH)
DZ, ZC = np.asarray(_g0.dz), np.asarray(_g0.z) # dz = cell thickness, z = cell centre depth
EPS = 0.25          # freezing interval of a sandy soil (degC)
T_REFREEZE = -0.05  # infiltrating water warms frozen ground up to this temperature
INFILT_DEPTH = 5.0  # meltwater percolates through the sandy upper layer only


# redefine soil grid with differentiable parameters and parameter values that better represent Tasiapik Valley
def grid(k_th, k_ratio, theta, d_org):
    """Column properties as differentiable functions of the soil parameters."""
    top = ZC - DZ / 2 # top of the cell depth
    f_org = jnp.clip((d_org - top) / DZ, 0.0, 1.0)          # share of each cell in the organic layer
    upper = ZC < INFILT_DEPTH
    poro_m = np.where(upper, 0.40, 0.30)                     # sand above, saturated silt below
    theta_m = jnp.where(upper, theta, 0.30)   # above 5 m. theta = 0.2, below = 0.3
    porosity = f_org * 0.85 + (1 - f_org) * poro_m # organic layer has high porosity: moss
    th = f_org * 0.6 + (1 - f_org) * theta_m
    C_solid = f_org * 2.5e6 + (1 - f_org) * 2.0e6
    C_th = (1 - porosity) * C_solid + th * soil.C_WATER
    C_fr = (1 - porosity) * C_solid + th * soil.C_ICE
    k_t = f_org * 0.25 + (1 - f_org) * k_th
    k_f = f_org * 0.90 + (1 - f_org) * k_th * k_ratio
    room = LV_W * jnp.clip(porosity - th, 0.0, None) * upper  # pore space left for refrozen water (J/m^3)
    g = soil.Grid(jnp.asarray(DZ), jnp.asarray(ZC), C_fr, C_th, k_f, k_t, LV_W * th,
                  EPS, 0.06, jnp.asarray(ZC < 5.0))
    return g, room


# ------------------------------------------------------------------------------------
# Surface: radiation, snow, melt
# ------------------------------------------------------------------------------------
class Fixed(NamedTuple):
    eps_sky: float = 0.80 # effective clear+cloudy sky emissivity
    k_ext: float = 0.5    # canopy extinction coefficient how much sun is bloqued by leaves
    h_rad: float = 4.5    # radiative part of the surface exchange coefficient (W/m^2/K)
    h_turb: float = 10.0  # turbulent part in the open
    canopy_wind: float = 0.6 # fraction of turbulent exchange removed under a closed canopy
    h_can: float = 100.0  # canopy-air exchange coefficient (W/m^2/K)
    alb_snow: float = 0.80
    alb_ground: float = 0.15


FIX = Fixed()


def leaves(doy):
    """Deciduous leaf display: on around 30 May (day 150), off around 22 September (day 265)."""
    return jax.nn.sigmoid((doy - 150.0) / 5.0) * jax.nn.sigmoid((265.0 - doy) / 5.0)


# redefinition of surface function from forest but with different input
def surface(T_air, SW, swe, doy, lai, evergreen, rho_s, evap_frac):
    """Sol-air temperature and surface resistance seen by the soil, given the snowpack swe (m)."""
    lai_today = lai * (evergreen + (1 - evergreen) * leaves(doy)) #only evergreen contribute to lai if winter and both evergreen and deciduous in summer
    tau = jnp.exp(-FIX.k_ext * (lai_today + 0.1 * lai)) # lai_eff = lai + sai, sai = lai * sai_frac = lai * 0.1 
    fc = 1.0 - tau
    alb_c = evergreen * 0.08 + (1 - evergreen) * 0.17
    dT_can = (1 - alb_c) * fc * SW / FIX.h_can

    sc = 1.0 - jnp.exp(-swe / 0.005)
    alb_g = sc * FIX.alb_snow + (1 - sc) * FIX.alb_ground
    Ta = T_air + 273.15
    lw_def = (1 - FIX.eps_sky) * SIGMA * Ta ** 4
    lw_can = SIGMA * ((Ta + dT_can) ** 4 - Ta ** 4)
    net_rad = (1 - alb_g) * tau * SW - (1 - fc) * lw_def + fc * lw_can
    evap = (1 - sc) * evap_frac * jax.nn.sigmoid(T_air / 1.0)
    h = FIX.h_rad + FIX.h_turb * (1 - FIX.canopy_wind * fc)
    T_sa = T_air + (1 - evap) * net_rad / h
    T_force = sc * (-softplus(-T_sa, 0.5)) + (1 - sc) * T_sa

    depth = swe * RHO_W / rho_s
    R_ext = 1.0 / h + depth / sturm_conductivity(rho_s)
    return T_force, R_ext, depth


def snow_step(swe, T_air, precip, snow_catch, ddf):
    """Degree-day snowpack at the weather station: returns (swe, melt) in m of water."""
    snow_in = snow_catch * precip * jax.nn.sigmoid(-T_air / 1.0)
    melt = jnp.minimum(swe + snow_in, ddf * softplus(T_air, 0.5))
    return swe + snow_in - melt, melt


def snow_only(swe, w, snow_catch, rho_s, ddf, warming=0.0):
    """Free-running station snow depth (no observations), for calibrating the snow model."""
    swe, _ = snow_step(swe, w[0] + warming, w[2], snow_catch, ddf)
    return swe, swe * RHO_W / rho_s


# ------------------------------------------------------------------------------------
# Meltwater refreezing
# ------------------------------------------------------------------------------------
def refreeze(H, D, E, g, room):
    """Deposit the latent heat E (J/m^2) of infiltrating meltwater, top-down, in frozen cells.

    Each cell takes what it needs to warm to T_REFREEZE, limited by its free pore space;
    whatever is left drains below. D (J/m^3) records the refrozen ice of each cell.
    """
    H_cap = soil.enthalpy(jnp.full_like(H, T_REFREEZE), g)
    need = jnp.minimum(jnp.clip(H_cap - H, 0.0, None), jnp.clip(room - D, 0.0, None)) * g.dz
    before = jnp.cumsum(need) - need
    got = jnp.clip(E - before, 0.0, None)
    got = jnp.minimum(got, need)
    return H + got / g.dz, D + got / g.dz


def melt_refrozen(H, D, g):
    """Thawed cells first melt their refrozen ice (held at 0 degC until it is gone); the water drains."""
    _, H_melt, _ = soil._consts(g)
    pay = jnp.minimum(jnp.clip(H - H_melt, 0.0, None), D)
    return H - pay, D - pay


# ------------------------------------------------------------------------------------
# Simulation
# ------------------------------------------------------------------------------------
def site_params(prm, i):
    return dict(k_th=prm["k_th"], k_ratio=prm["k_ratio"], theta=prm["theta"],
                rho_s=prm["rho_snow"], ddf=prm["ddf"], f_inf=prm["f_inf"], s_station=prm["s_station"],
                snow=prm["snow"][i], lai=prm["lai"][i], d_org=prm["d_org"][i], evap=prm["evap"][i],
                T_gw=prm["T_gw"], lam_gw=prm["lam_gw"], z_w=prm["z_w"][i],
                evergreen=EVERGREEN[i])


def simulate(sp, W_spin, W, warming=0.0, assimilate=True, record=None):
    """Run one site: spin-up on W_spin, then record daily output on W.

    sp: dict from site_params.
    W:  (days, 5) = [T_air, SW, precip, day of year, measured station snow depth or -1].
    The snowpack is the station's (degree-day model), replaced by the measured depth on
    days that have one (assimilate=True); the site holds `snow` times that much.
    Returns (T profile (days, n), site snow depth (days,), refrozen-ice energy (days,)) on W,
    or record(T profile, snow depth) for each day if `record` is given.
    """
    g, room = grid(sp["k_th"], sp["k_ratio"], sp["theta"], sp["d_org"])
    # The profiles are in piezometers: below the water table, flowing groundwater pulls
    # the soil toward its own (nearly constant) temperature.
    lam = sp["lam_gw"] * jax.nn.sigmoid((g.z - sp["z_w"]) / 0.1)
    gw = (lam, jnp.full(N_CELLS, sp["T_gw"]))

    def day(carry, w):
        H, D, sig = carry
        T_air, SW, precip, doy, d_obs = w[0] + warming, w[1], w[2], w[3], w[4]
        sig, melt = snow_step(sig, T_air, precip, sp["s_station"], sp["ddf"])
        if assimilate:
            sig = jnp.where(d_obs >= 0, d_obs * sp["rho_s"] / RHO_W, sig) # if assimilate is true and snow depth observation available, use this instead of model prediction
        swe = sp["snow"] * sig
        T_force, R_ext, depth = surface(T_air, SW, swe, doy, sp["lai"], sp["evergreen"], sp["rho_s"], sp["evap"])
        H, D = refreeze(H, D, sp["f_inf"] * LV_W * sp["snow"] * melt, g, room)
        H = soil.soil_step(H, T_force, R_ext, g, exchange=gw)
        H, D = melt_refrozen(H, D, g)
        T = soil.temperature(H, g)
        out = (T, depth, jnp.sum(D * g.dz)) if record is None else record(T, depth)
        return (H, D, sig), out

    H0 = soil.enthalpy(jnp.full(N_CELLS, sp["T_gw"]), g)
    carry = (H0, jnp.zeros(N_CELLS), jnp.asarray(0.0))
    carry, _ = jax.lax.scan(lambda c, w: (day(c, w)[0], None), carry, W_spin)
    _, out = jax.lax.scan(day, carry, W)
    return out


def frost_depth(T):
    """Thickness (m) of frozen ground connected to the surface (T < 0 in every cell above)."""
    frozen = jax.nn.sigmoid(-T / 0.02)
    connected = jnp.cumprod(frozen)
    return jnp.sum(connected * DZ * (ZC < 6.0))


def interp_depths(T, depths):
    """Linear interpolation of the cell-centre temperatures (days, n) to sensor depths."""
    idx = np.clip(np.searchsorted(ZC, depths) - 1, 0, N_CELLS - 2)
    w = (depths - ZC[idx]) / (ZC[idx + 1] - ZC[idx])
    w = np.clip(w, 0.0, 1.0)
    return T[:, idx] * (1 - w) + T[:, idx + 1] * w


# ------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------
def load(data_dir="data/tasiapik", spin_start="2004-07-01", start="2014-07-01", end="2018-06-30"):
    """Forcing arrays and observations aligned on the simulation window [start, end]."""
    import pandas as pd
    F = pd.read_csv(f"{data_dir}/forcing_tasiapik.csv", index_col=0, parse_dates=True)
    snow = pd.read_csv(f"{data_dir}/snow_VDTSILA.csv", index_col=0, parse_dates=True)
    F["snow_obs"] = snow.snow_depth_m.reindex(F.index).fillna(-1.0)

    def arr(a, b):
        f = F.loc[a:b]
        return np.stack([f.T_air.values, f.SW.values, f.precip.values,
                         f.index.dayofyear.values.astype(float), f.snow_obs.values], axis=1), f.index

    W_spin, _ = arr(spin_start, pd.Timestamp(start) - pd.Timedelta("1D"))
    W, dates = arr(start, end)
    obs = {}
    for s in SITES:
        o = pd.read_csv(f"{data_dir}/obs_{s}.csv", index_col=0, parse_dates=True).reindex(dates)
        obs[s] = (np.array([float(c) for c in o.columns]), o.values)
    return dict(F=F, W_spin=W_spin, W=W, dates=dates, obs=obs, snow=snow)


# ------------------------------------------------------------------------------------
# Calibration problem
# ------------------------------------------------------------------------------------
SPLIT = "2017-07-01"      # calibrate before, validate after
SIGMA_T, SIGMA_SNOW = 1.0, 0.15


class Problem(NamedTuple):
    W_spin: jnp.ndarray
    W: jnp.ndarray
    W_all: jnp.ndarray     # spin-up + window, for the station snow model
    depths: tuple          # per site: sensor depths
    obs: tuple             # per site: (days, sensors), NaN where missing
    snow_obs: np.ndarray   # station snow depth on W_all days (NaN where missing)
    cal: np.ndarray        # (days,) bool: calibration days of W
    cal_all: np.ndarray    # (days,) bool: calibration days of W_all


def problem(D):
    import pandas as pd
    dates = D["dates"]
    all_dates = pd.date_range(dates[0] - pd.Timedelta(days=len(D["W_spin"])), dates[-1])
    snow = D["snow"].snow_depth_m.reindex(all_dates).values
    return Problem(jnp.asarray(D["W_spin"]), jnp.asarray(D["W"]),
                   jnp.asarray(np.concatenate([D["W_spin"], D["W"]])),
                   tuple(D["obs"][s][0] for s in SITES), tuple(D["obs"][s][1] for s in SITES),
                   snow, np.asarray(dates < SPLIT), np.asarray(all_dates < SPLIT))


def predict(z, P, warming=0.0):
    """Model at the sensors of every site, and station snow depth."""
    prm = decode(z)
    sims = [simulate(site_params(prm, i), P.W_spin, P.W, warming=warming) for i in range(len(SITES))]
    at_sensors = [interp_depths(T, dep) for (T, _, _), dep in zip(sims, P.depths)]
    _, station = jax.lax.scan(lambda s, w: snow_only(s, w, prm["s_station"], prm["rho_snow"], prm["ddf"]),
                              jnp.asarray(0.0), P.W_all)
    return at_sensors, station, sims


def residuals(z, P, weights, mu, sd, which="cal"):
    """Stacked weighted residuals (data and prior) for least squares.

    weights: per site multiplier on temperature residuals, then one for snow.
    Missing observations contribute 0.
    """
    at_sensors, station, _ = predict(z, P)
    mask_days = P.cal if which == "cal" else ~P.cal
    parts = []
    for k, (m, o) in enumerate(zip(at_sensors, P.obs)):
        ok = np.isfinite(o) & mask_days[:, None]
        parts.append(jnp.where(ok, m - np.nan_to_num(o), 0.0).ravel() * weights[k] / SIGMA_T)
    mask_s = P.cal_all if which == "cal" else ~P.cal_all
    ok = np.isfinite(P.snow_obs) & mask_s
    parts.append(jnp.where(ok, station - np.nan_to_num(P.snow_obs), 0.0) * weights[-1] / SIGMA_SNOW)
    parts.append((z - mu) / sd)
    return jnp.concatenate(parts)
