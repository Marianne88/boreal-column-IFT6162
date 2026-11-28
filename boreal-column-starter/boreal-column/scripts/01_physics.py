"""Step 1: check the physics before optimising anything.

Figure 1: temperature envelope with depth ("trumpet curve") and thaw depth over a year.
Figure 2: how the stand (species, density) changes the active layer, today and +2.5 degC.
"""
import jax
import jax.numpy as jnp
import numpy as np
from common import C1, C2, FIG, GRID_SOIL as g, INK2, PARAMS as p, SITES, model, plt, spun_up, forcing

# --- Figure 1 -----------------------------------------------------------------
# fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
# z = np.asarray(g.z)
# for (name, site), col in zip(SITES.items(), [C1, C2]):
#     x0 = spun_up(name)
#     w = forcing.climatology(site, 0)
#     _, out, (T, thaw, swe, Tf) = jax.jit(
#         lambda x: model.annual_step(x, jnp.zeros(2), w, g, p, freeze_stand=True, daily=True))(x0)
#     T = np.asarray(T)
#     sel = z < 12
#     ax = axes[0]
#     ax.fill_betweenx(z[sel], T.min(0)[sel], T.max(0)[sel], color=col, alpha=0.18, lw=0)
#     ax.plot(T.mean(0)[sel], z[sel], color=col, label=f"{name} site (MAAT {site.T_mean:.1f} °C)")
#     ax = axes[1]
#     ax.plot(np.arange(365), np.asarray(thaw), color=col, label=f"{name}: ALT = {float(out.alt):.2f} m")
#     ax.plot(np.arange(365), np.asarray(swe) * 10, color=col, lw=1.0, ls=":")

# ax = axes[0]
# ax.axvline(0, color=INK2, lw=0.8)
# ax.invert_yaxis()
# ax.set_xlabel("soil temperature (°C)")
# ax.set_ylabel("depth (m)")
# ax.set_title("Annual min / mean / max with depth")
# ax.legend(loc="lower left")
# ax = axes[1]
# ax.set_xlabel("day of year")
# ax.set_ylabel("thaw depth (m)\ndotted: snow water equiv. ×10 (m)")
# ax.set_title("Thaw depth and snowpack over one year")
# ax.legend(loc="upper left")
# fig.tight_layout()
# fig.savefig(f"{FIG}/01_physics.png")
# print("saved 01_physics.png")

# --- Figure 2 -----------------------------------------------------------------
stems = np.linspace(0, 2000, 9)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, (name, site) in zip(axes, SITES.items()):
    H0 = model.unpack(spun_up(name))[5] # initial enthalpy

    def alt_after(sc, sd, warming):
        bc = 7.0 * (1 - jnp.exp(-sc / 800.0)) # stems between 0 and 7 
        bd = 5.0 * (1 - jnp.exp(-sd / 800.0))
        x = model.pack(sc, sd, bc, bd, 0.0, H0)
        w = forcing.climatology(site, warming / site.warming) # year 50

        def body(x, _):
            x, o = model.annual_step(x, jnp.zeros(2), w, g, p, freeze_stand=True)
            return x, o.alt
        _, a = jax.lax.scan(body, x, None, length=40)
        return a[-1]

    f = jax.jit(jax.vmap(alt_after, in_axes=(0, 0, None)))
    zero = jnp.zeros_like(stems)
    for warming, ls in [(0.0, "-"), (2.5, "--")]:
        tag = "today" if warming == 0 else "+2.5 °C"
        ax.plot(stems, f(jnp.asarray(stems), zero, warming), color=C1, ls=ls, label=f"conifer, {tag}")
        ax.plot(stems, f(zero, jnp.asarray(stems), warming), color=C2, ls=ls, label=f"deciduous, {tag}")
    ax.set_title(f"{name} site (MAAT {site.T_mean:.1f} °C)")
    ax.set_xlabel("stand density (stems/ha), mature stand")
axes[0].set_ylabel("active-layer thickness after 40 yr (m)")
axes[1].legend(loc="center right")
fig.tight_layout()
fig.savefig(f"{FIG}/02_leverage.png")
print("saved 02_leverage.png")
