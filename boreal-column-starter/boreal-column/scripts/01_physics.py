"""Step 1: check the physics before optimising anything.

Figure 1: temperature envelope with depth ("trumpet curve") and thaw depth over a year.
Figure 2: how the stand (species, density) changes the active layer, today and +2.5 degC.
"""
import jax
import jax.numpy as jnp
import numpy as np
from common import C1, C2, C_warm, C_cold, FIG, GRID_SOIL as g, INK2, PARAMS as p, SITES, model, plt, spun_up, forcing
from scipy.optimize import curve_fit
import pandas as pd

y = []
y2 = []
x_next = spun_up("warm")
for i in range(100):
    print(i)
    x_next, out = jax.jit(lambda x: model.annual_step(x, jnp.zeros(2), forcing.climatology(SITES["warm"], i), g, p, freeze_stand=False, daily=False))(x_next)
    y.append(x_next[0]); y2.append(x_next[1])

plt.plot(range(100), y)
plt.plot(range(100), y2)
plt.savefig(f"{FIG}/test.png")
# --- Figure 1 -----------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax2 = axes[1].twinx()  # instantiate a second Axes that shares the same x-axis
# Hide axes ticks
ax2.grid(False)
# ax2.set_xticks([])
# ax2.set_yticks([])
z = np.asarray(g.z)
rename = False
for (name, site), col in zip(SITES.items(), [C_cold, C_warm]):
    x0 = spun_up(name)
    w = forcing.climatology(site, 0)
    _, out, (T, thaw, swe, Tf) = jax.jit(lambda x: model.annual_step(x, jnp.zeros(2), w, g, p, freeze_stand=True, daily=True))(x0)
    T = np.asarray(T)
    sel = z < 12
    ax = axes[0]
    ax.fill_betweenx(z[sel], T.min(0)[sel], T.max(0)[sel], color=col, alpha=0.36, lw=0)
    ax.plot(T.mean(0)[sel], z[sel], color=col, label=f"{name} site (MAAT {site.T_mean:.1f} "+r"$^\circ$C)")
    ax = axes[1]
    ax.plot(np.arange(365), np.asarray(thaw), color=col, label=f"{name}: ALT = {float(out.alt):.2f} m")
    # ax.plot(np.arange(365), np.asarray(swe) * 10, color=col, lw=1.0, ls=":")
    ax2.plot(np.arange(365), np.asarray(forcing.climatology(site, 0)[:,0]), color=col, lw=3.0, ls=":", zorder = 1)
    if rename == False:
        ax2.set_ylabel("temperature forcing")
        rename = True
ax2.axhline(0, color=INK2, lw=1.2)
ax = axes[0]
ax.axvline(0, color=INK2, lw=1.2)
ax.invert_yaxis()
ax.set_xlabel(r"soil temperature ($^\circ$C)")
ax.set_ylabel("depth (m)")
ax.set_title("Annual min / mean / max with depth")
ax.legend(loc="lower left")
ax = axes[1]
ax.set_xlabel("day of year")
ax.set_ylabel("thaw depth (m)")#\ndotted: snow water equiv. ×10 (m)")
ax.set_title("Thaw depth and snowpack over one year")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(f"{FIG}/01_physics.png", transparent=True)
print("saved 01_physics.png")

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
    ax.set_title(f"{name} site (MAAT {site.T_mean:.1f}" +r"$^\circ$C)")
    ax.set_xlabel("stand density (stems/ha), mature stand")
axes[0].set_ylabel("active-layer thickness after 50 yr (m)")
axes[1].legend(loc="center right")
fig.tight_layout()
fig.savefig(f"{FIG}/02_leverage.png", transparent=True)
print("saved 02_leverage.png")


stems = np.linspace(0, 2000, 9)
fig, axes = plt.subplots(1, 1, figsize=(5, 4), sharey=True)
for col, (name, site) in zip([C_cold, C_warm], SITES.items()):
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
        tag = "today" if warming == 0 else r"$+2.5 ^\circ$C)"
        axes.plot(stems, f(jnp.asarray(stems), zero, warming), color=col, ls=ls, label=f"{name} site, {tag}")
        # ax.plot(stems, f(zero, jnp.asarray(stems), warming), color=C2, ls=ls, label=f"deciduous, {tag}")
    # axes.set_title(f"{name} site (MAAT {site.T_mean:.1f} °C)")
axes.set_title(f"ALT for warm and cold sites")
axes.set_xlabel("conifer density (stems/ha)")
axes.set_ylabel("ALT now and after 50 yrs (m)")
axes.legend(loc="center right")
fig.tight_layout()
fig.savefig(f"{FIG}/02_leverage_v2.png", transparent=True)
print("saved 02_leverage_v2.png")



# ============================================================
# DATA
# ============================================================

df = pd.read_csv("C:/Users/ericb/Documents/uni Marianne/doc/IFT6162/boreal-column-starter/boreal-column/data/tasiapik/forcing_tasiapik.csv")

df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
df["day"] = df["date"].dt.strftime("%m-%d")

daily = df.groupby("day")["T_air"].agg(["mean", "std"])

x = np.arange(len(daily))
y = daily["mean"].values


# ============================================================
# COSINE FIT
# ============================================================

# Période fixe = 365 jours
# Minimum fixe = jour 15 (15 janvier)

def cosine(t, A, C):
    return C - A * np.cos(2 * np.pi * (t - 15) / 365)

p0 = [15, np.mean(y)]

popt, pcov = curve_fit(cosine, x, y, p0=p0)

A, C = popt

print(f"Amplitude : {A:.2f} °C")
print(f"Période : 365 jours")
print(f"Offset : {C:.2f} °C")
print("Minimum : jour 15 (15 janvier)")


# ============================================================
# PLOT
# ============================================================

x_fit = np.linspace(0, len(x)-1, 1000)
y_fit = cosine(x_fit, *popt)

fig, ax = plt.subplots(figsize=(5, 4))
fig.patch.set_alpha(0)
ax.patch.set_alpha(0)

plt.plot(x, y, color="#30661C", label="Daily mean")

plt.fill_between(
    x,
    daily["mean"] - daily["std"],
    daily["mean"] + daily["std"],
    alpha=0.40,
    color="#4EA72E",
    label=r"$\pm$1 standard deviation"
)

plt.plot(
    x_fit,
    y_fit,
    linestyle="--",
    color="k",
    linewidth=2,
    label="Model approximation"
)

plt.xlabel("Day of year")
plt.ylabel(r"Temperature ($^\circ$C)")
plt.xlim(0, len(daily)-1)

plt.grid(alpha=0.8)
plt.legend()
plt.tight_layout()

plt.savefig(f"{FIG}/02_temperature_model_vs_data.png", transparent=True, bbox_inches="tight", dpi=600)

# plt.show()
