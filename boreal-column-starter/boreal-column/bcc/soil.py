"""1D soil column with freeze/thaw, enthalpy formulation, implicit daily step.

Governing equation (per unit area, depth z positive downward):

    dH/dt = d/dz ( k(H) dT/dz ),     T = T(H)

H is volumetric enthalpy (J/m^3), with H = 0 at the fully frozen point
T = -eps. Latent heat of the pore water is released linearly over the
freezing interval [-eps, 0] degC. Top boundary: Robin condition with an
external resistance (air layer + snow). Bottom boundary: geothermal flux.

Everything is written with jax.numpy so the whole column is differentiable.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.lax.linalg import tridiagonal_solve

jax.config.update("jax_enable_x64", True)

RHO_W = 1000.0        # kg/m^3
L_FUSION = 3.34e5     # J/kg fusion enthalpy (necessary energy to go from solid state to liquid state)
C_WATER = 4.18e6      # J/m^3/K specific heat capacity (amount of energy needed to increase temperature of water by 1 celsius)
C_ICE = 1.9e6         # J/m^3/K specific heat capacity at 0 deg, before : 2.1
SECONDS_PER_DAY = 86400.0


class Grid(NamedTuple):
    dz: jnp.ndarray        # cell thickness (m)
    z: jnp.ndarray         # cell centre depth (m)
    C_fr: jnp.ndarray      # frozen volumetric heat capacity (J/m^3/K)
    C_th: jnp.ndarray      # thawed volumetric heat capacity
    k_fr: jnp.ndarray      # frozen thermal conductivity (W/m/K)
    k_th: jnp.ndarray      # thawed thermal conductivity
    Lv: jnp.ndarray        # volumetric latent heat of pore water (J/m^3)
    eps: float             # width of the freezing interval (degC)
    geo_flux: float        # geothermal heat flux at the bottom (W/m^2)
    alt_mask: jnp.ndarray  # cells counted in the active-layer depth


def make_grid(n=30, dz0=0.05, depth=25.0, organic_depth=0.25, eps=0.5, geo_flux=0.06, alt_depth=5.0):
    """Geometric grid: thin cells near the surface (rapid variation), thick ones at depth (less variation).

    Two soil types: a peat/moss organic layer on top (porous, wet, very
    different conductivity frozen vs thawed) and mineral soil below.
    """
    lo, hi = 1.0001, 2.0
    for _ in range(200):  # find the growth ratio so that the cells sum to depth
        r = 0.5 * (lo + hi)
        total = dz0 * (r ** n - 1) / (r - 1)
        lo, hi = (r, hi) if total < depth else (lo, r)
    dz = dz0 * r ** np.arange(n)
    z = np.cumsum(dz) - dz / 2

    # soil type divided in 3 categories: organic soil at the top, high porosity and water content (low density)
    # between organic and 5m: intermediary porosity and water content
    # below 5m: dense mineral soil, few pores and water content
    organic = z < organic_depth   # z is positive (gets bigger as we get lower in the ground, so the organic layer is at the bottom)
    porosity = np.where(organic, 0.9, np.where(z < 5.0, 0.40, 0.25)) # 3 porosity values, highest in organic layer
    theta = np.where(organic, 0.6, np.where(z < 5.0, 0.35, 0.22))  # water (or ice) content
    C_solid = np.where(organic, 2.5e6, 2.0e6)
    C_th = (1 - porosity) * C_solid + theta * C_WATER
    C_fr = (1 - porosity) * C_solid + theta * C_ICE
    k_th = np.where(organic, 0.25, 1.3)   # wet peat conducts poorly when thawed...
    k_fr = np.where(organic, 0.90, 2.0)   # ...and much better when frozen (thermal offset)
    Lv = RHO_W * L_FUSION * theta # cumulative latent heat depending on water content (heat required for phase change in the cell)

    a = lambda v: jnp.asarray(v, dtype=jnp.float64)
    return Grid(a(dz), a(z), a(C_fr), a(C_th), a(k_fr), a(k_th), a(Lv),
                float(eps), float(geo_flux), a(z < alt_depth))


# ----------------------------------------------------------------------------
# Enthalpy <-> temperature (piecewise linear, with a linear "mushy" zone)
# ----------------------------------------------------------------------------
def _consts(g):
    Cm = 0.5 * (g.C_fr + g.C_th)        # average heat capacity for thawed and frozen
    H_melt = Cm * g.eps + g.Lv          # enthalpy at T = 0 (fully thawed) \approx latent heat
    C_app = Cm + g.Lv / g.eps           # apparent heat capacity in the mushy zone
    return Cm, H_melt, C_app


def temperature(H, g):
    # H = C * T => T = H/C
    # H is the enthalpy for each grid cell, so C depends on H
    Cm, H_melt, C_app = _consts(g)
    T_frozen = H / g.C_fr - g.eps
    T_mushy = -g.eps + H / C_app
    T_thawed = (H - H_melt) / g.C_th
    return jnp.where(H <= 0, T_frozen, jnp.where(H < H_melt, T_mushy, T_thawed)) # linear by part: T_frozen (completely frozen), T_mushy (between) and T_thawed (unfrozen top)


def dT_dH(H, g):
    # H = C * T => dH/dT = C => dT/dH = C^-1
    Cm, H_melt, C_app = _consts(g)
    return jnp.where(H <= 0, 1 / g.C_fr, jnp.where(H < H_melt, 1 / C_app, 1 / g.C_th)) # linear by part: dT/dH = 1/C_frozen, between -0.5->0, apparent capacity = 2e8


def enthalpy(T, g):
    '''
    at constant pression, enthalpy = heat = integral TdS = integral (T * C/T dT) = heat capacity * temperature
    '''
    Cm, H_melt, C_app = _consts(g)
    return jnp.where(T <= -g.eps, g.C_fr * (T + g.eps), jnp.where(T < 0, C_app * (T + g.eps), H_melt + g.C_th * T)) # H = heat capacity * T, heat capacity different for fully frozen, mushy zone, fully melted


def liquid_fraction(H, g):
    _, H_melt, _ = _consts(g)
    return jnp.clip(H / H_melt, 0.0, 1.0) # if H > Hmelt => completely thawed, if H < 0 => completely frozen


def conductivity(H, g): # thermal conductivity
    f = liquid_fraction(H, g)
    return f * g.k_th + (1 - f) * g.k_fr # average of thawed and frozen conductivity weighted by proportion of liquid


def thaw_depth(H, g):
    """Thickness (m) of thawed ground connected to the surface, in the upper part of the column.

    Each cell counts for its liquid fraction times its thickness, but only if
    every cell above it is (almost) fully thawed. The partly melted cell at the
    front therefore moves the depth smoothly as it melts, while warm permafrost
    sitting inside the freezing interval below the front (partly liquid, but
    below 0 degC) does not count as thawed. The active-layer thickness is the
    maximum of this depth over the year.

    In autumn, once the surface refreezes, the thawed layer below it is no
    longer connected and the depth drops to 0; use the temperature profile if
    you need the position of a buried thawed layer.
    """
    f = liquid_fraction(H, g) # array: liquid fraction for all grid cells
    open_above = jnp.clip((f - 0.9) / 0.1, 0.0, 1.0)                          # 1 when fully thawed, = 0 when liquid fraction < 90%
    connected = jnp.concatenate([jnp.ones(1), jnp.cumprod(open_above)[:-1]])  # all cells above thawed (min 90% melted)
    return jnp.sum(f * g.dz * g.alt_mask * connected) # alt_mask: 1 when thawed, 0 when frozen


# ----------------------------------------------------------------------------
# One implicit (backward Euler) step, solved by Newton on the enthalpy
# ----------------------------------------------------------------------------
def soil_step(H_old, T_force, R_ext, g, dt=SECONDS_PER_DAY, newton_iters=6, exchange=None):
    """Advance the column by dt.

    T_force : temperature the surface "sees" (degC), e.g. sol-air temperature
    R_ext   : resistance between T_force and the soil surface (m^2 K / W),
              i.e. 1/h + snow_depth / k_snow
    exchange: optional (lam, T_ext): each cell also exchanges lam * (T_ext - T) W/m^3
              with an external reservoir (e.g. flowing groundwater); lam, T_ext per cell not used in simplified model. but used for Tasiapik
    Residual for cell i (backward Euler, finite volumes):
        R_i(H) = H_i - H_i^old - dt/dz_i * (q_in,i - q_out,i)
    The Jacobian is tridiagonal because T depends on H cell by cell.
    """
    a = dt / g.dz

    def newton(H, _):
        T = temperature(H, g)
        s = dT_dH(H, g)
        r_half = g.dz / (2.0 * conductivity(H, g))
        g_int = 1.0 / (r_half[:-1] + r_half[1:])        # interface conductances
        g_top = 1.0 / (R_ext + r_half[0])               # conductance at the top             
        q_int = g_int * (T[:-1] - T[1:])                # downward flux at interfaces
        q_in = jnp.concatenate([jnp.atleast_1d(g_top * (T_force - T[0])), q_int]) # heat flux entering from the cell on top of the current cell
        q_out = jnp.concatenate([q_int, jnp.atleast_1d(-g.geo_flux)]) # heat flux leaving from the cell on top of the current cell
        res = H - H_old - a * (q_in - q_out)
        if exchange is not None:
            lam, T_ext = exchange
            res = res - dt * lam * (T_ext - T)

        g_above = jnp.concatenate([jnp.atleast_1d(g_top), g_int])
        g_below = jnp.concatenate([g_int, jnp.zeros(1)])
        diag = 1.0 + a * (g_above + g_below) * s
        if exchange is not None:
            diag = diag + dt * exchange[0] * s
        lower = jnp.concatenate([jnp.zeros(1), -a[1:] * g_int * s[:-1]])
        upper = jnp.concatenate([-a[:-1] * g_int * s[1:], jnp.zeros(1)])
        dH = tridiagonal_solve(lower, diag, upper, res[:, None])[:, 0]
        H_new = H - dH
        # Phase-change correction (Swaminathan & Voller, 1992): the Newton step uses
        # the slope dT/dH of the current phase; if a cell crosses a kink of T(H) during
        # the iteration, stop it at the kink so the next iteration uses the right slope.
        # Without this, Newton overshoots at the thaw front and needs many iterations.
        _, H_melt, _ = _consts(g)
        tiny = 1e-6 * H_melt
        H_new = jnp.where((H <= 0) & (H_new > 0), tiny, H_new)
        H_new = jnp.where((H > 0) & (H < H_melt) & (H_new >= H_melt), H_melt + tiny, H_new)
        H_new = jnp.where((H > 0) & (H < H_melt) & (H_new <= 0), -tiny, H_new)
        H_new = jnp.where((H >= H_melt) & (H_new < H_melt), H_melt - tiny, H_new)
        return H_new, None

    H, _ = jax.lax.scan(newton, H_old, None, length=newton_iters)
    return H


def residual(H, H_old, T_force, R_ext, g, dt=SECONDS_PER_DAY):
    """Energy-balance residual of a step (for checking Newton convergence)."""
    a = dt / g.dz
    T = temperature(H, g)
    r_half = g.dz / (2.0 * conductivity(H, g))
    g_int = 1.0 / (r_half[:-1] + r_half[1:])
    g_top = 1.0 / (R_ext + r_half[0])
    q_int = g_int * (T[:-1] - T[1:])
    q_in = jnp.concatenate([jnp.atleast_1d(g_top * (T_force - T[0])), q_int])
    q_out = jnp.concatenate([q_int, jnp.atleast_1d(-g.geo_flux)])
    return H - H_old - a * (q_in - q_out)
