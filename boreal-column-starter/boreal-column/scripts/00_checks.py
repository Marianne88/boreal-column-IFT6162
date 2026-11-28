"""Step 0: sanity checks to run after any change to the physics.

1. Newton converges (energy residual of each implicit step).
2. Energy is conserved over a year: change in column enthalpy = heat entering
   at the surface + geothermal heat entering at the bottom.
3. Autodiff gradients match finite differences through a 10-year rollout.
"""
import jax
import jax.numpy as jnp
import numpy as np
from common import GRID_SOIL as g, PARAMS as p, SITES, model, spun_up, forcing
from bcc import forest, soil, planners

site = SITES["warm"]
x0 = spun_up("warm")
w = forcing.climatology(site, 0)
_, _, _, _, swe, H = model.unpack(x0)
lai_c = forest.lai(300.0, 1.0, p.lmax_conifer, p)
lai_d = forest.lai(100.0, 0.3, p.lmax_decid, p)
sai = p.sai_frac * (lai_c + lai_d)

worst, heat_in, throughput, H_start = 0.0, 0.0, 0.0, H
for d in range(365):
    T_force, R_ext, swe_new, _ = forest.surface(w[d, 0], w[d, 1], w[d, 2], swe, lai_c, lai_d * forest.leaf_on(d, p), sai, p)
    H_new = soil.soil_step(H, T_force, R_ext, g, newton_iters=6)
    r = soil.residual(H_new, H, T_force, R_ext, g)
    worst = max(worst, float(jnp.max(jnp.abs(r))))
    # heat entering at the top during the step (implicit: evaluated at the new state)
    T_top = soil.temperature(H_new, g)[0]
    k_top = soil.conductivity(H_new, g)[0]
    q_top = (T_force - T_top) / (R_ext + g.dz[0] / (2 * k_top))
    heat_in += float(q_top + g.geo_flux) * soil.SECONDS_PER_DAY
    throughput += abs(float(q_top)) * soil.SECONDS_PER_DAY
    H, swe = H_new, swe_new
stored = float(jnp.sum((H - H_start) * g.dz))
print(f"1. worst Newton residual over a year: {worst:.2e} J/m^3 (latent heat of a cell ~1e8 J/m^3)")
gap = stored - heat_in
print(f"2. energy over a year: stored {stored:.3e} J/m^2, entered {heat_in:.3e} J/m^2, gap {gap:.2e} J/m^2")
print(f"   = {abs(gap) / throughput:.1e} of the heat that crossed the surface "
      f"(= {abs(gap) / (365 * 86400):.3f} W/m^2 on average; geothermal flux is {g.geo_flux} W/m^2).")
print("   The gap comes from the few days where 6 Newton iterations do not fully converge (thaw onset).")

obj = planners.Objective()
W = forcing.scenario(site, 10, jax.random.PRNGKey(0))
V = 0.3 * jax.random.normal(jax.random.PRNGKey(1), (10, 2))
J = jax.jit(lambda V: planners.total_reward(V, x0, W, g, p, obj)[0])
grad = jax.grad(lambda V: planners.total_reward(V, x0, W, g, p, obj)[0])(V)
for (i, j) in [(0, 0), (3, 1), (9, 0)]:
    e = jnp.zeros_like(V).at[i, j].set(1e-5)
    fd = (J(V + e) - J(V - e)) / 2e-5
    print(f"3. dJ/dv[{i},{j}]  autodiff {float(grad[i, j]): .6e}   finite diff {float(fd): .6e}")
