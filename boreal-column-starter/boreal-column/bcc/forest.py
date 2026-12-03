"""Canopy, snow and stand dynamics.

Daily: how the canopy changes what the soil "sees" at its surface.
Annual: how stems and biomass of conifers and deciduous trees evolve.

The canopy acts on the ground thermal regime through competing pathways:
  cooling : shading in summer, snow interception by conifers (thinner snow),
            later snowmelt under the canopy
  warming : longwave emission of the canopy toward the ground, canopy heating
            by absorbed sunlight (dark conifers), softer, less dense snow
            under trees (better insulation in winter)
Which one wins depends on the climate and on the species mix. Every
coefficient here is a simple, documented parameterisation that can be
replaced by a better one.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

SIGMA = 5.670e-8 #J/s/m^2/K^4 Stephan-Boltzmann's constant
RHO_W = 1000.0


class ForestParams(NamedTuple):
    # radiation / turbulence
    eps_sky: float = 0.80        # effective clear+cloudy sky emissivity
    k_ext: float = 0.5           # canopy extinction coefficient how much sun is bloqued by leaves
    h_rad: float = 4.5           # radiative part of the surface exchange coefficient (W/m^2/K)
    h_turb: float = 10.0         # turbulent part in the open
    canopy_wind: float = 0.6     # fraction of turbulent exchange removed under a closed canopy
    h_can: float = 100.0         # canopy-air exchange coefficient (W/m^2/K)
    alb_conifer: float = 0.08    # albedo (reflecting % of light/energy) https://agupubs.onlinelibrary.wiley.com/doi/10.1029/96JD03876 
    alb_decid: float = 0.17
    alb_stem: float = 0.12
    alb_snow: float = 0.80
    alb_ground: float = 0.15
    le_frac: float = 0.5         # share of summer ground net radiation used by evaporation (only in summer)
    sai_frac: float = 0.10       # stem area index per unit leaf area index
    # snow
    rho_snow_open: float = 330.0     # wind-packed tundra snow (kg/m^3)
    rho_snow_forest: float = 250.0   # soft taiga snow under a closed canopy
    intercept_max: float = 0.6       # max share of snowfall held (then sublimated) by conifers
    intercept_lai: float = 2.0
    ddf: float = 0.004               # degree-day melt factor (m water / degC / day)
    # deciduous phenology (day of year)
    leaf_on: float = 150.0   # in north west territories, deciduous trees have leaves from june to august https://ivangaetz.wixsite.com/sahtudene/flora-of-the-sahtu?utm_source=chatgpt.com
    leaf_off: float = 265.0  # before: 265 vs 250
    # stand
    lmax_conifer: float = 3.0
    lmax_decid: float = 3.0
    lai_biomass: float = 2.0     # kg C/m^2 scale for canopy closure
    lai_stems: float = 400.0     # stems/ha scale for canopy closure
    lue_conifer: float = 0.35e-3     # kg C per MJ absorbed PAR
    lue_decid: float = 0.45e-3
    turnover_conifer: float = 0.035  # fraction of conifer biomass lost in a year due to natural processes (other than harvesting or crowding deaths)  
    turnover_decid: float = 0.05     # not converted to carbon 
    crowd_stems: float = 2500.0  # stems/ha at which crowding mortality becomes strong
    crowd_mort: float = 0.03
    stem_mort: float = 0.01      # fraction of stem mortality
    seedling_c: float = 0.05     # kg C per planted seedling
    hwp_frac: float = 0.7        # share of thinned biomass stored in 'harvested wood products'
    stems_per_action: float = 100.0  # stems/ha planted or thinned for |u| = 1


def softplus(x, s=1.0):
    # s * log(1 + exp(x/s))
    return s * jnp.logaddexp(0.0, x / s)


def sturm_conductivity(rho):
    """Effective snow thermal conductivity (W/m/K), Sturm et al. (1997), rho in kg/m^3."""
    r = rho / 1000.0
    return 0.138 - 1.01 * r + 3.233 * r ** 2 # formula for rho between 0.156 and 0.6 rho is in g/cm^-3


def leaf_on(doy, p):
    return jax.nn.sigmoid((doy - p.leaf_on) / 5.0) * jax.nn.sigmoid((p.leaf_off - doy) / 5.0) # high val if day of year is after leaf_on and before leaf_off, sigmoid for smooth transition


def lai(stems, biomass, lmax, p): 
    # leaf area index = area of leafs per unit on the ground 
    # related to amount of light intercepted by plants
    # P = Pmax * (1-exp(-c*LAI)), 
    # Pmax = max primary production (synthesis of organic compund from CO2)
    # c = growth coefficient specific to plant
    # between 0 - 10 (dense connifer forest)
    return lmax * (1 - jnp.exp(-biomass / p.lai_biomass)) * (1 - jnp.exp(-stems / p.lai_stems))


def surface(T_air, SW, precip, swe, lai_c, lai_d_today, sai, p):
    """Daily surface coupling.

    Returns
      T_force : sol-air temperature seen by the soil (degC); capped at 0 under snow
      R_ext   : resistance between T_force and the soil surface (1/h + snow)
      swe_new : snow water equivalent at the end of the day (m)
      tau     : canopy transmission of sunlight (for photosynthesis)
    """
    lai_eff = lai_c + lai_d_today + sai
    tau = jnp.exp(-p.k_ext * lai_eff)
    fc = 1.0 - tau                                     # canopy fraction of the sky = fraction of what is seen by ground that is canopy
    alb_c = (p.alb_conifer * lai_c + p.alb_decid * lai_d_today + p.alb_stem * sai) / (lai_eff + 1e-6) # not different under snow
    dT_can = (1 - alb_c) * fc * SW / p.h_can           # canopy warmer than air when sunlit

    sc = 1.0 - jnp.exp(-swe / 0.005)                   # snow-covered fraction if swe = 0 (no snow), sc = 0, the bigger swe, the more snow (more volume)
    alb_g = sc * p.alb_snow + (1 - sc) * p.alb_ground  # averaged albedo between snow and ground
    Ta = T_air + 273.15 # temperature in kelvin for Stephan-Boltzmann's law
    lw_sky_deficit = (1 - p.eps_sky) * SIGMA * Ta ** 4 # thermal flux aborbed by cloudy+clear sky
    lw_canopy_excess = SIGMA * ((Ta + dT_can) ** 4 - Ta ** 4) # thermal flux difference between open sky and canopy on the ground
    # Net radiation at the ground, relative to a surface at air temperature:
    #   sunlight through the canopy
    #   minus the longwave deficit of the (cold) open sky
    #   plus the extra longwave from a canopy warmer than the air.
    # Under a canopy the ground sees trees (at ~T_air + dT_can) instead of the sky.
    # radiation fraction that reach the ground = absorption * canopy transmission - what is absorbed by the sky and by the canopy
    net_rad = (1 - alb_g) * tau * SW - (1 - fc) * lw_sky_deficit + fc * lw_canopy_excess 

    evap = (1 - sc) * p.le_frac * jax.nn.sigmoid(T_air / 1.0) # if T=0 and no snow, 50% of max evaporation ground radiation fraction
    h = p.h_rad + p.h_turb * (1 - p.canopy_wind * fc) # radiative part of surface exchange
    T_sa = T_air + (1 - evap) * net_rad / h  # net_rad / h = total radiation that reach the ground
    T_force = sc * (-softplus(-T_sa, 0.5)) + (1 - sc) * T_sa   # snow surface cannot exceed 0 degC, if T<0 and snow, the softplus does not change T much but forces 0 if positive

    rho_s = p.rho_snow_open - (p.rho_snow_open - p.rho_snow_forest) * fc
    depth = swe * RHO_W / rho_s   # depth of snow
    R_ext = 1.0 / h + depth / sturm_conductivity(rho_s)

    snow_in = precip * jax.nn.sigmoid(-T_air / 1.0) # qty of snow is precipitation * sigmoid of inverse temperature in celsius
    intercepted = snow_in * p.intercept_max * (1 - jnp.exp(-(lai_c + 0.3 * sai) / p.intercept_lai)) # interception of snow is intercept_max * available leaf area
    melt_pot = p.ddf * softplus(T_air, 0.5) * (0.4 + 0.6 * tau)
    available = swe + snow_in - intercepted
    melt = jnp.minimum(available, melt_pot)
    swe_new = jnp.maximum(available - melt, 0.0)
    return T_force, R_ext, swe_new, tau


def apply_action(stems_c, stems_d, bio_c, bio_d, u, p):
    """u in [-1, 1]^2: positive plants, negative thins (conifer, deciduous)."""
    def one(N, B, ui):
        plant = p.stems_per_action * jnp.maximum(ui, 0.0)
        cut   = p.stems_per_action * jnp.maximum(-ui, 0.0)
        frac = jnp.minimum(cut / (N + 1e-3), 1.0) # fraction of stems removed
        harvested = frac * B  # qty of biomass removed by thinning (assuming biomass is spread evenly among harvested and not havested)
        N = N * (1 - frac) + plant
        B = B * (1 - frac) + plant * p.seedling_c / 1e4 # convertion stems/ha to stems/m2
        return N, B, harvested

    stems_c, bio_c, hc = one(stems_c, bio_c, u[0])
    stems_d, bio_d, hd = one(stems_d, bio_d, u[1])
    return stems_c, stems_d, bio_c, bio_d, hc + hd


def grow(stems_c, stems_d, bio_c, bio_d, apar_c, apar_d, p):
    """Annual growth, turnover and self-thinning."""
    crowd = ((stems_c + stems_d) / p.crowd_stems) ** 2 # quadratic overcrowding penalty when going over crowding max
    npp_c = p.lue_conifer * apar_c
    npp_d = p.lue_decid * apar_d
    bio_c = bio_c + npp_c - (p.turnover_conifer + p.crowd_mort * crowd) * bio_c
    bio_d = bio_d + npp_d - (p.turnover_decid + p.crowd_mort * crowd) * bio_d
    surv = 1 - p.stem_mort - p.crowd_mort * crowd
    return stems_c * surv, stems_d * surv, bio_c, bio_d, npp_c + npp_d
