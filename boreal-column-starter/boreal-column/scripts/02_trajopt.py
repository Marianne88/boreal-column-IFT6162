"""Step 2: trajectory optimisation through the differentiable simulator.

Warm site, 50 years, deterministic forecast (climatology + warming trend).
Single shooting: gradient ascent (Adam) on the whole control sequence, with
the gradient backpropagated through 50 x 365 daily steps of the soil column.
Compares the optimised plan with simple fixed rules.
"""
import time

import jax
import jax.numpy as jnp
import numpy as np
from common import C1, C2, C3, C4, C1_ilqr, C2_ilqr, C3_ilqr, FIG, INK2, RES, GRID_SOIL as g, PARAMS as p, SITES, model, plt, spun_up, forcing
from bcc import planners

SITE, T = "warm", 50
# SITE, T = "tasiapik", 50

fast = True # for fast testing, run on less iterations
factor = 0.1 if fast else 1

compute_MPC = False

obj = planners.Objective(w_carbon=1.0, w_thaw=0.05, w_effort=0.002)
# obj = planners.Objective(w_carbon=0.0, w_thaw=0.05, w_effort=0.002)
x0 = spun_up(SITE)
W = forcing.scenario(SITES[SITE], T, None, noise=False)

t_ini = time.time()

key = jax.random.PRNGKey(153)
# Vinit = jax.random.uniform(key, shape=(T, 2), minval=0.0, maxval=1.0)
# Vinit = jnp.tile(jnp.array([0.0, 1.0]), (T, 1))
Vinit = jnp.tile(jnp.array([0.0, 0.0]), (T, 1))

# ----------------------------------------------------------------------------
# Benchmark. Open-loop with gradient descent
# ----------------------------------------------------------------------------

V_shoot, h_shoot = planners.shooting(x0, W, g, p, obj, V0 = Vinit, iters=int(150*factor), lr=0.05, verbose=True)
t_shoot = time.time()
print(f"shooting J={h_shoot[-1]:.3f} in {t_shoot - t_ini:.0f}s")

# ----------------------------------------------------------------------------
# TASK 1. iLQR
# ----------------------------------------------------------------------------
V_ilqr, K_ilqr, X_ilqr, h_ilqr = planners.ilqr(x0, W, g, p, obj, V0 = Vinit, iters = int(30*factor), verbose=True)
t_ilqr = time.time() 
print(f"ilqr J={h_ilqr[-1]:.3f} in {t_ilqr- t_shoot:.0f}s")

# ----------------------------------------------------------------------------
# TASK 2. Model predictive control
# ----------------------------------------------------------------------------
if compute_MPC:

    W_true = forcing.scenario(SITES[SITE], T, key, noise=True) # noisy weather to evaluate the model on "real" data
    p_true = p._replace(rho_snow_forest=300.0, intercept_max = 0.3) # mismatch: the real system has denser forest snow than the planner believes

    W_ext = jnp.concatenate([W, W[-T:]], axis=0)  
    V_mpc, outs_mpc, h_mpc = planners.mpc(x0, W_true, lambda t, h: W_ext[t:t+h], g, p, obj, p_true = p_true, V0 = V_shoot,
                                        iters = int(5), lr = 0.1, step_size = 2, verbose = True)
    t_mpc = time.time() 
    print(f"mpc J={h_mpc.sum():.3f} in {t_mpc- t_ilqr:.0f}s")

    ### === compare MPC to open loop to clairvoyance === ###

    # 1. open loop: use the planned shooting trained on noise-free data, then apply on "true" weather

    # refine open loop to use as many gradient steps as MPC
    # V_shoot, _ = planners.shooting(x0, W, g, p, obj, V0 = V_shoot, iters=100, lr=0.05, verbose=True) # refine single shooting to make sure MPC advantage is due to feedback, not extra gradient steps
    res = {"Open loop": planners.evaluate(V_shoot, x0, W_true, g, p_true, obj)}

    # 2. MPC: replan every year from the observed true state, warm-started at V_ol
    res["MPC"] = planners.evaluate(V_mpc, x0, W_true, g, p_true, obj)

    # 3. clairvoyant: single shooting on the TRUE weather and TRUE parameters.
    V_clairevoyance, _ = planners.shooting(x0, W_true, g, p_true, obj, V0=V_shoot, iters=50, lr=0.1, verbose = True)
    res["Clairvoyant"] = planners.evaluate(V_clairevoyance, x0, W_true, g, p_true, obj)


    def plot_trajectories(res, title=""):
        COL = {"Open loop": "tab:blue", "MPC": "tab:orange", "Clairvoyant": "tab:green"}
        T = len(res["MPC"]["alt"])
        yrs = np.arange(1, T + 1)
        fig, ax = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)

        for k, v in res.items():
            ax[0, 0].plot(yrs, v["cum"], color=COL[k], label=f"{k} (J={v['J']:.3f})")
            ax[0, 1].plot(yrs, v["cum_carbon"], color=COL[k])
            ax[0, 2].plot(yrs, v["alt"], color=COL[k])
            ax[1, 0].step(yrs, v["U"][:, 0], where="post", color=COL[k])
            ax[1, 1].step(yrs, v["U"][:, 1], where="post", color=COL[k])

        ax[0, 0].set(title="Cumulative reward J", xlabel="year"); ax[0, 0].legend(fontsize=8)
        ax[0, 1].set(title="Cumulative carbon term", xlabel="year")
        ax[0, 2].set(title="Active-layer thickness (m)", xlabel="year")
        ax[1, 0].set(title="Conifer action u (+ plant, - thin)", xlabel="year", ylim=(-1.05, 1.05))
        ax[1, 1].set(title="Deciduous action u (+ plant, - thin)", xlabel="year", ylim=(-1.05, 1.05))

        # decomposition of J (bars)
        names = list(res)
        w = 0.25
        x = np.arange(3)
        for i, k in enumerate(names):
            v = res[k]
            ax[1, 2].bar(x + (i - 1) * w, [v["carbon"], v["alt_pen"], v["effort"]],
                        width=w, color=COL[k], label=k)
        ax[1, 2].set_xticks(x); ax[1, 2].set_xticklabels(["carbon", "- ALT penalty", "- effort"])
        ax[1, 2].axhline(0, color="k", lw=0.5)
        ax[1, 2].set_title("Decomposition of J")
        fig.suptitle(title)
        return fig

    fig = plot_trajectories(res, title="Noisy Weather + snow-density mismatch")
    fig.savefig(f"{FIG}/04_mpc_{SITE}.png")
    print("saved 04_mpc.png")


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

roll = jax.jit(lambda U: model.rollout(x0, U, W, g, p))
rules = {
    "do nothing": jnp.zeros((T, 2)),
    "plant conifers (max)": jnp.tile(jnp.array([1.0, 0.0]), (T, 1)),
    "plant deciduous (max)": jnp.tile(jnp.array([0.0, 1.0]), (T, 1)),
}
runs = {k: roll(U) for k, U in rules.items()}
runs["optimised plan (shooting)"] = roll(jnp.tanh(V_shoot))
runs["optimised plan (iLQR)"] = roll(jnp.tanh(V_ilqr))

J_of = lambda U, o: float(jnp.sum(planners.rewards(o, U, obj)))
for k, U in list(rules.items()) + [("optimised plan (shooting)", jnp.tanh(V_shoot)), ("optimised plan (iLQR)", jnp.tanh(V_ilqr))]:#,("optimised plan (MPC)", jnp.tanh(V_mpc))]:
    o = runs[k][1]
    print(f"{k:28s} J={J_of(U, o):6.3f}  carbon={float(o.dC.sum()):5.2f}  ALT end={float(o.alt[-1]):4.2f}")

np.savez(f"{RES}/trajopt_{SITE}.npz", V_shoot=np.asarray(V_shoot), h_shoot=h_shoot)

# --- figure ---------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.4))
yrs = np.arange(T)
ax = axes[0, 0]
ax.plot(np.linspace(0,1,len(h_shoot)), h_shoot, color=C1, label=f"single shooting + Adam ({t_shoot - t_ini:.0f} s)")
ax.plot(np.linspace(0,1,len(h_ilqr)), h_ilqr, color=C1_ilqr, label=f"iLQR ({t_ilqr - t_shoot:.0f} s)")
ax.set_xlabel("iteration fraction")
ax.set_ylabel("objective J")
ax.set_title("Convergence")
ax.legend(loc="lower right")

ax = axes[0, 1]
U = np.tanh(np.asarray(V_shoot))
U_ilqr = np.tanh(np.asarray(V_ilqr))
ax.plot(yrs, 100 * U[:, 0], color=C2, label="conifers shooting")
ax.plot(yrs, 100 * U[:, 1], color=C3, label="deciduous shooting")
ax.plot(yrs, 100 * U_ilqr[:, 0], color=C2_ilqr, label="conifers iLQR")
ax.plot(yrs, 100 * U_ilqr[:, 1], color=C3_ilqr, label="deciduous iLQR")
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel("year")
ax.set_ylabel("planted (+) / thinned (−), stems/ha/yr")
ax.set_title("Optimised plan (shooting)")
ax.legend(loc="upper right")

cols = [C4, C2, C3, C1, C1_ilqr]
for ax, field, lab in [(axes[1, 0], "alt", "active-layer thickness (m)"),
                       (axes[1, 1], "dC", "cumulative carbon gain (kg C/m²)")]:
    for (k, (_, o)), c in zip(runs.items(), cols):
        y = np.asarray(getattr(o, field))
        y = np.cumsum(y) if field == "dC" else y
        ax.plot(yrs, y, color=c, label=k, lw=2.5 if "optimised" in k else 1.5)
    ax.set_xlabel("year (warming +0.05 °C/yr)")
    ax.set_ylabel(lab)
axes[1, 0].set_title("Thaw")
axes[1, 1].set_title("Carbon")
axes[1, 0].legend(loc="upper left")
fig.suptitle(f"{SITE} site, 50-year plan, w_thaw = {obj.w_thaw}", fontsize=10.5, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{FIG}/03_trajopt_{SITE}.png")
print("saved 03_trajopt.png")