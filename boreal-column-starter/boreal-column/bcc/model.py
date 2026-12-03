"""Annual decision step: the controlled dynamical system x_{t+1} = f(x_t, u_t, w_t).

State x (scaled for numerical conditioning):
    [stems_conifer/1000, stems_decid/1000, biomass_conifer, biomass_decid,
     10 * snow_water_equivalent, enthalpy/1e8 (one per soil cell)]
Control u in [-1, 1]^2 (conifer, deciduous): + plants, - thins, 100 stems/ha per unit.
Disturbance w: one year of daily weather, shape (365, 3).

f runs 365 daily steps of the soil column inside a lax.scan, so it is a
differentiable function of (x, u): jax.jacfwd / jax.grad work through it.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import forest, soil
from .forcing import DAYS

H_SCALE = 1e8
N_SCALE = 1000.0
SWE_SCALE = 10.0
N_STAND = 5  # number of non-soil state entries


class Outputs(NamedTuple):
    dC: jnp.ndarray          # carbon gain this year (kg C/m^2): biomass change + stored wood products
    alt: jnp.ndarray         # active-layer thickness (m): max thaw depth over the year
    npp: jnp.ndarray         # net primary production (kg C/m^2/yr)
    harvested: jnp.ndarray   # biomass removed by thinning (kg C/m^2)
    lai: jnp.ndarray         # summer leaf area index
    t_soil_1m: jnp.ndarray   # mean annual soil temperature near 1 m (degC)


def pack(stems_c, stems_d, bio_c, bio_d, swe, H):
    head = jnp.stack([stems_c / N_SCALE, stems_d / N_SCALE, bio_c, bio_d, swe * SWE_SCALE])
    return jnp.concatenate([head, H / H_SCALE])


def unpack(x):
    return (x[0] * N_SCALE, x[1] * N_SCALE, x[2], x[3], x[4] / SWE_SCALE, x[N_STAND:] * H_SCALE)


def annual_step(x, u, w, grid, p, freeze_stand=False, daily=False):
    """One year. Returns (x_next, Outputs), plus daily traces if daily=True:
    (soil temperature profile, thaw depth, snow water equivalent, surface forcing temperature)."""
    stems_c, stems_d, bio_c, bio_d, swe, H = unpack(x)
    stems_c, stems_d, bio_c0, bio_d0, harvested = forest.apply_action(stems_c, stems_d, bio_c, bio_d, u, p)
    bio_c, bio_d = bio_c0, bio_d0
    lai_c = forest.lai(stems_c, bio_c, p.lmax_conifer, p)
    lai_d = forest.lai(stems_d, bio_d, p.lmax_decid, p)
    sai = p.sai_frac * (lai_c + lai_d)
    k1m = jnp.argmin(jnp.abs(grid.z - 1.0))

    def day(carry, inp):
        H, swe, apar_c, apar_d, thaw_max, t1m = carry
        T_air, SW, P, doy = inp
        lai_d_today = lai_d * forest.leaf_on(doy, p)
        T_force, R_ext, swe, tau = forest.surface(T_air, SW, P, swe, lai_c, lai_d_today, sai, p)
        H = soil.soil_step(H, T_force, R_ext, grid, newton_iters=6)
        thaw_max = jnp.maximum(thaw_max, soil.thaw_depth(H, grid))
        # photosynthesis: absorbed PAR, split between species by leaf area
        par = 0.45 * SW * soil.SECONDS_PER_DAY / 1e6           # MJ/m^2/day
        lai_tot = lai_c + lai_d_today
        absorbed = par * (1 - jnp.exp(-p.k_ext * lai_tot)) * jax.nn.sigmoid((T_air - 3.0) / 1.0)
        share_c = lai_c / (lai_tot + 1e-6)
        apar_c = apar_c + absorbed * share_c # PAR: Photosynthetically active radiation, APAR = annual PAR
        apar_d = apar_d + absorbed * (1 - share_c)
        T_soil = soil.temperature(H, grid)
        t1m = t1m + T_soil[k1m] / DAYS
        trace = (T_soil, soil.thaw_depth(H, grid), swe, T_force) if daily else None
        return (H, swe, apar_c, apar_d, thaw_max, t1m), trace 

    doy = jnp.arange(DAYS, dtype=jnp.float64)
    init = (H, swe, 0.0, 0.0, 0.0, 0.0)
    (H, swe, apar_c, apar_d, alt, t1m), traces = jax.lax.scan(day, init, (w[:, 0], w[:, 1], w[:, 2], doy))

    if freeze_stand:
        npp = jnp.zeros(())
    else:
        stems_c, stems_d, bio_c, bio_d, npp = forest.grow(stems_c, stems_d, bio_c, bio_d, apar_c, apar_d, p)
    bio_before = x[2] + x[3]
    dC = (bio_c + bio_d) - bio_before + p.hwp_frac * harvested # thinning costs only 30%, since the rest is stored in the wood that is cut down
    out = Outputs(dC=dC, alt=alt, npp=npp, harvested=harvested, lai=lai_c + lai_d, t_soil_1m=t1m)
    x_next = pack(stems_c, stems_d, bio_c, bio_d, swe, H)
    if daily:
        return x_next, out, traces
    return x_next, out


def rollout(x0, U, W, grid, p, checkpoint=True):
    """Apply a control sequence U (T, 2) under weather W (T, 365, 3)."""
    step = lambda x, uw: annual_step(x, uw[0], uw[1], grid, p)
    if checkpoint:  # store only year boundaries for reverse mode; recompute days
        step = jax.checkpoint(step)
    xT, outs = jax.lax.scan(lambda x, uw: step(x, uw), x0, (U, W))
    return xT, outs


def initial_state(grid, p, site, stems_c=300.0, stems_d=100.0, bio_c=1.0, bio_d=0.3,
                  spinup_years=100):
    """Spin the soil up to equilibrium under climatology with the initial stand held fixed."""
    from .forcing import climatology
    T0 = site.T_mean + 2.0 + 0.03 * grid.z                  # rough initial profile
    x = pack(stems_c, stems_d, bio_c, bio_d, 0.1, soil.enthalpy(T0, grid))
    w = climatology(site, 0)
    zero = jnp.zeros(2)
    # print(stems_c, stems_d,bio_c, bio_d, soil.enthalpy(T0, grid))
    @jax.jit
    def body(x, _):
        x, out = annual_step(x, zero, w, grid, p, freeze_stand=True)
        return x, out.alt

    x, alts = jax.lax.scan(body, x, None, length=spinup_years)
    return x, alts
