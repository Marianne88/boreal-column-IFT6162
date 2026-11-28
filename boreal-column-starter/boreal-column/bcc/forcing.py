"""Synthetic daily climate for a site: air temperature, shortwave, precipitation.

Each year is an array of shape (365, 3): [T_air (degC), SW (W/m^2), precip (m/day)].
Weather noise = annual temperature anomaly + AR(1) daily anomaly + noisy
transmissivity and precipitation. Replace this with ERA5 or station data
for a real site.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

DAYS = 365


class Site(NamedTuple):
    T_mean: float      # mean annual air temperature (degC)
    T_amp: float       # half the annual range (degC)
    lat: float         # latitude (deg)
    precip: float      # mean precipitation (m water / day)
    warming: float     # trend (degC / year)


COLD = Site(T_mean=-8.0, T_amp=21.0, lat=67.5, precip=0.0007, warming=0.05)   # ~ Inuvik (north of North-West Territories)
WARM = Site(T_mean=-4.5, T_amp=19.0, lat=61.5, precip=0.0010, warming=0.05)   # marginal permafrost, ~ Fort Simpson latitude (south of North-West territories)
TASIAPIK = Site(T_mean=-4.0, T_amp=18.0, lat=56.5, precip=0.0177, warming=0.03)   # marginal permafrost, ~ Fort Simpson latitude (south of North-West territories)


def toa_daily_mean(lat_deg, doy):
    """Daily-mean top-of-atmosphere insolation (W/m^2)."""
    phi = jnp.deg2rad(lat_deg)
    delta = 0.409 * jnp.sin(2 * jnp.pi * (doy - 80) / 365.0)
    cos_h0 = jnp.clip(-jnp.tan(phi) * jnp.tan(delta), -1.0, 1.0)
    h0 = jnp.arccos(cos_h0)
    return 1361.0 / jnp.pi * (h0 * jnp.sin(phi) * jnp.sin(delta) + jnp.cos(phi) * jnp.cos(delta) * jnp.sin(h0))


def climatology(site, year):
    """Noise-free forcing for one year (year index sets the warming trend)."""
    doy = jnp.arange(DAYS)
    T = site.T_mean + site.warming * year - site.T_amp * jnp.cos(2 * jnp.pi * (doy - 15) / 365.0) # temperature follows shofted cos with mean Tmean + warming and amplitude T_amp. Coldest day is january 15
    SW = 0.45 * toa_daily_mean(site.lat, doy)
    P = site.precip * jnp.ones(DAYS) # constant precipitation every day = mean
    return jnp.stack([T, SW, P], axis=-1)


def weather(site, year, key, sd_year=1.0, sd_day=4.0, ar=0.75):
    """One stochastic year of forcing."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    base = climatology(site, year)
    doy = jnp.arange(DAYS)
    # seasonal std of daily anomalies: about 6 C in winter, 3 C in summer
    sd_day = 4.5 - 1.5 * jnp.sin(2 * jnp.pi * (doy - 80) / 365.0) 
    # unit-variance AR(1): u_d = ar * u_{d-1} + sqrt(1 - ar^2) * z_d
    z = jnp.sqrt(1 - ar ** 2) * jax.random.normal(k2, (DAYS,))

    # eps = sd_day * jnp.sqrt(1 - ar ** 2) * jax.random.normal(k2, (DAYS,))
    
    def ar1(a, e):  # create longer temperature anomalies
        a = ar * a + e
        return a, a

    _, daily = jax.lax.scan(ar1, jax.random.normal(k1), z)
    daily = daily * sd_day
    T = base[:, 0] + sd_year * jax.random.normal(k3) + daily # climatology + standard variation over the year + daily variation
    k5, k6 = jax.random.split(k4)
    SW = base[:, 1] * jnp.clip(1 + 0.25 * jax.random.normal(k5, (DAYS,)), 0.3, 1.6)
    P = base[:, 2] * jax.random.gamma(k6, 0.5, (DAYS,)) / 0.5
    return jnp.stack([T, SW, P], axis=-1)


def scenario(site, years, key, start_year=0, noise=True):
    """Forcing for a run of `years` years, shape (years, 365, 3)."""
    idx = jnp.arange(years) + start_year
    if not noise:
        return jax.vmap(lambda y: climatology(site, y))(idx)
    keys = jax.random.split(key, years)
    return jax.vmap(lambda y, k: weather(site, y, k))(idx, keys)