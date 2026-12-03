"""Annual control problem on the calibrated Tasiapik column (task 3)."""
from typing import NamedTuple
import jax, jax.numpy as jnp, numpy as np, optax
import pandas as pd

from . import soil, tasiapik as T
from .forest import softplus
from .model import Outputs

HS, SS = 1e8, 10.0                        # state scaling (enthalpy, snow)
N = T.N_CELLS
K1M = int(np.argmin(np.abs(T.ZC - 1.0)))  # cell nearest 1 m
I_LLS, I_MS = T.SITES.index("LLS"), T.SITES.index("MS")


class Context(NamedTuple):                # plays the role of `p`
    g: soil.Grid
    room: jnp.ndarray
    lam: jnp.ndarray                      # groundwater exchange (W/m^3/K)
    a: dict                               # site parameters at u1 = 0 (LLS)
    b: dict                               # site parameters at u1 = 1 (MS)
    s_max: float                          # max share of snow removed
    t_thr: float                          # threshold on mean T at 1 m (degC)
    c_change: float                       # cost of changing the shrub cover
    c_snow: float                         # cost of snow management


def make_context(z, s_max=0.5, t_thr=0.0, c_change=0.02, c_snow=0.02):
    prm = T.decode(jnp.asarray(z))
    a, b = T.site_params(prm, I_LLS), T.site_params(prm, I_MS)
    # Organic layer fixed at LLS: H is tied to the grid, so d_org cannot change with u (see notes).
    g, room = T.grid(a["k_th"], a["k_ratio"], a["theta"], a["d_org"])
    lam = a["lam_gw"] * jax.nn.sigmoid((g.z - a["z_w"]) / 0.1)
    return Context(g, room, lam, a, b, s_max, t_thr, c_change, c_snow)


def pack(H, D, sig, c):
    return jnp.concatenate([H / HS, D / HS, jnp.stack([sig * SS, c])])

def unpack(x):
    return x[:N] * HS, x[N:2 * N] * HS, x[2 * N] / SS, x[2 * N + 1]


def annual_step(x, u, w, grid, p):
    """x_{t+1} = f(x_t, u_t, w_t). u in [-1,1]^2; w: (365, 7). `p` is the Context, `grid` unused."""
    ctx = p
    H, D, sig, c_prev = unpack(x)
    u1, s = 0.5 * (u[0] + 1.0), 0.5 * (u[1] + 1.0)
    a, b = ctx.a, ctx.b
    snow = (jnp.exp((1 - u1) * jnp.log(a["snow"]) + u1 * jnp.log(b["snow"]))
            * (1 - ctx.s_max * s) * w[0, 6])
    sp = dict(a, snow=snow,
              lai=(1 - u1) * a["lai"] + u1 * b["lai"],
              evap=(1 - u1) * a["evap"] + u1 * b["evap"])
    gw = (ctx.lam, jnp.full(N, a["T_gw"]) + w[0, 4])        # groundwater warms with the air
    g, room = ctx.g, ctx.room

    def day(carry, wd):                                     # same day as tasiapik.simulate, no assimilation
        H, D, sig, tsum = carry
        T_air, SW, precip, doy = wd
        sig, melt = T.snow_step(sig, T_air, precip, sp["s_station"], sp["ddf"])
        swe = sp["snow"] * sig
        T_force, R_ext, _ = T.surface(T_air, SW, swe, doy, sp["lai"], sp["evergreen"],
                                      sp["rho_s"], sp["evap"])
        H, D = T.refreeze(H, D, sp["f_inf"] * T.LV_W * sp["snow"] * melt, g, room)
        H = soil.soil_step(H, T_force, R_ext, g, exchange=gw)
        H, D = T.melt_refrozen(H, D, g)
        return (H, D, sig, tsum + soil.temperature(H, g)[K1M]), None

    (H, D, sig, tsum), _ = jax.lax.scan(day, (H, D, sig, jnp.zeros(())), w[:, :4])
    t1m = tsum / w.shape[0]                                  # annual mean temperature at 1 m
    dC = -(ctx.c_change * (u1 - c_prev) ** 2 + ctx.c_snow * s ** 2)
    alt = jnp.sqrt(w[0, 5]) * softplus(t1m - ctx.t_thr, 0.25)   # smooth hinge, weighted by year
    out = Outputs(dC=dC, alt=alt, npp=jnp.zeros(()), harvested=jnp.zeros(()),
                  lai=sp["lai"], t_soil_1m=t1m)
    return pack(H, D, sig, u1), out


def rollout(x0, U, W, grid, p, checkpoint=True):
    step = lambda x, uw: annual_step(x, uw[0], uw[1], grid, p)
    if checkpoint:
        step = jax.checkpoint(step)
    return jax.lax.scan(step, x0, (U, W))


def install(planners):
    """Point the planners to this system (no edit of planners.py)."""
    planners._orig = (planners.annual_step, planners.rollout)
    planners.annual_step, planners.rollout = annual_step, rollout

def uninstall(planners):
    planners.annual_step, planners.rollout = planners._orig


# ----------------------------------------------------------------------------
# forcing
# ----------------------------------------------------------------------------
def year_blocks(D, first_year=2014, last_year=2023):
    """Measured years from 1 July, 365 days each (leap day dropped): (n, 365, 4) = T, SW, P, doy."""
    out = []
    for y in range(first_year, last_year + 1):
        i = D["dates"].get_loc(pd.Timestamp(y, 7, 1))
        out.append(D["W"][i:i + 365, :4])
    blocks = jnp.asarray(np.stack(out))
    assert bool(jnp.isfinite(blocks).all()), "gaps in the forcing"
    return blocks


def make_forcing(blocks, years, warming=0.05, order=None, snow_sd=0.0, key=None,
                 decade=10, decade_only=True):
    """(years, 365, 7). Measured years repeated (or resampled via `order`), linear warming in
    air and groundwater, lognormal year-to-year snow catch factor (mean 1), thaw weight 1 in the
    last `decade` years (or in all years)."""
    n = blocks.shape[0]
    idx = jnp.arange(years) % n if order is None else order
    base = blocks[idx]
    t = jnp.arange(years, dtype=float)[:, None]
    ones = jnp.ones((years, 365))
    wt = (t[:, 0] >= years - decade).astype(float) if decade_only else jnp.ones(years)
    sf = (jnp.exp(snow_sd * jax.random.normal(key, (years,)) - 0.5 * snow_sd ** 2)
          if snow_sd > 0 else jnp.ones(years))
    return jnp.stack([base[..., 0] + warming * t, base[..., 1], base[..., 2], base[..., 3],
                      warming * t * ones, wt[:, None] * ones, sf[:, None] * ones], axis=-1)


def initial_state(ctx, blocks, cycles=3):
    """Spin up with LLS cover and no trend, cycling the measured years."""
    n = blocks.shape[0]
    W = make_forcing(blocks, n, warming=0.0, decade_only=False)
    x = pack(soil.enthalpy(jnp.full(N, ctx.a["T_gw"]), ctx.g), jnp.zeros(N),
             jnp.zeros(()), jnp.zeros(()))
    means = []
    for _ in range(cycles):
        x, outs = rollout(x, -jnp.ones((n, 2)), W, None, ctx, checkpoint=False)
        means.append(float(outs.t_soil_1m.mean()))
    print("spin-up, mean T(1 m) per cycle:", np.round(means, 3))   # should stop drifting
    return x


# ----------------------------------------------------------------------------
# evaluation and robust planning
# ----------------------------------------------------------------------------
def evaluate(U, x0, W, ctx, obj, planners):
    """Score actions U (T,2 in [-1,1]) on a true system (W, ctx), from x0."""
    _, outs = rollout(x0, U, W, None, ctx)
    r = planners.rewards(outs, U, obj)
    return dict(J=float(r.sum()), r=np.asarray(r), t1m=np.asarray(outs.t_soil_1m),
                cover=np.asarray(0.5 * (U[:, 0] + 1)), snow_mgmt=np.asarray(0.5 * (U[:, 1] + 1)))


def constant_policy(u1, s, T):
    return jnp.tile(jnp.array([2 * u1 - 1, 2 * s - 1]), (T, 1))


def robust_shooting(x0s, ctxs, W, obj, planners, V0, iters=100, lr=0.05):
    """Maximise the average J over posterior draws (one spun-up state per draw)."""
    opt = optax.adam(lr)
    def mean_J(V):
        return jnp.mean(jnp.stack([planners.total_reward(V, x, W, None, c, obj)[0]
                                   for x, c in zip(x0s, ctxs)]))
    @jax.jit
    def step(V, st):
        J, g = jax.value_and_grad(mean_J)(V)
        upd, st = opt.update(-g, st, V)
        return optax.apply_updates(V, upd), st, J
    V, st = V0, opt.init(V0)
    for _ in range(iters):
        V, st, J = step(V, st)
    return V, float(J)
