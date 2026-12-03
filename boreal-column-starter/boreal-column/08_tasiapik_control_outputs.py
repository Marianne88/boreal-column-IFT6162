import jax, jax.numpy as jnp, numpy as np
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bcc import planners, tasiapik as T
from bcc import tasiapik_control as tc
from common import FIG
tc.install(planners)
D = T.load(start="2014-07-01", end="2024-06-30")       # needs forcing through 2024
blocks = tc.year_blocks(D, 2014, 2023)
fit = np.load("results/tasiapik_fit.npz"); print(fit.files)
z_hat, cov = fit["z"], fit["cov"]                       # adjust the key names if they differ

TH = 30
obj = planners.Objective(w_carbon=1.0, w_thaw=1.0, w_effort=0.0)
ctx = tc.make_context(z_hat)
x0 = tc.initial_state(ctx, blocks)
W_fc = tc.make_forcing(blocks, TH, warming=0.05)
V0 = jnp.full((TH, 2), -2.0)             # start near LLS cover and no snow removal (V=0 means 50% shrubs)

# print(tc.initial_state(tc.make_context(rng.multivariate_normal(z_hat, cov)), blocks).size, tc.initial_state(ctx, blocks).size, tc.make_forcing(blocks, TH, warming=0.05, order=jax.random.randint(k1, (TH,), 0, blocks.shape[0]), snow_sd=0.25, key=k2).size)
factor = 1
# open loop, iLQR
V_ol, h = planners.shooting(x0, W_fc, None, ctx, obj, V0=V0, iters=int(factor*100), lr=0.05, verbose=True)
V_il, K, X, hi = planners.ilqr(x0, W_fc, None, ctx, obj, V0=V0, iters=int(factor*20), mu=1.0, verbose=True)

# baselines
base = {"LLS, no management": tc.constant_policy(0, 0, TH),
        "shrubs": tc.constant_policy(1, 0, TH),
        "snow removal": tc.constant_policy(0, 1, TH),
        "open loop": jnp.tanh(V_ol)}
for k, U in base.items():
    r = tc.evaluate(U, x0, W_fc, ctx, obj, planners)
    print(f"{k:20s} J={r['J']:.3f}  final-decade T1m={r['t1m'][-10:].mean():.2f}")

# truth different from the planner: posterior draw + bootstrapped years + snow-catch noise

rng = np.random.default_rng(0)
ctx_true = tc.make_context(rng.multivariate_normal(z_hat, cov))
x0_true = tc.initial_state(ctx_true, blocks)
k1, k2 = jax.random.split(jax.random.PRNGKey(1))
order = jax.random.randint(k1, (TH,), 0, blocks.shape[0])
W_true = tc.make_forcing(blocks, TH, warming=0.05, order=order, snow_sd=0.25, key=k2)
W_ext = jnp.concatenate([W_fc, W_fc[-TH:]])

V_mpc, outs, r = planners.mpc(x0_true, W_true, lambda t, h: W_ext[t:t + h], None, ctx, obj,
                              p_true=ctx_true, V0=V_ol, iters=10, lr=0.05, step_size=2)
for k, U in {"open loop": jnp.tanh(V_ol), "MPC": jnp.tanh(V_mpc)}.items():
    print(k, tc.evaluate(U, x0_true, W_true, ctx_true, obj, planners)["J"])

# nominal vs robust plan over posterior draws, scored on held-out draws
draws = [rng.multivariate_normal(z_hat, cov) for _ in range(5)]
ctxs = [tc.make_context(z) for z in draws]; x0s = [tc.initial_state(c, blocks) for c in ctxs]
V_rob, _ = tc.robust_shooting(x0s, ctxs, W_fc, obj, planners, V0=V_ol, iters=int(factor*60))
test = [tc.make_context(rng.multivariate_normal(z_hat, cov)) for _ in range(10)]
for name, V in {"nominal": V_ol, "robust": V_rob}.items():
    J = [tc.evaluate(jnp.tanh(V), tc.initial_state(c, blocks), W_fc, c, obj, planners)["J"] for c in test]
    print(name, "mean", np.mean(J), "worst", np.min(J))


n = blocks.shape[0]
W5 = lambda b: jnp.concatenate([b.reshape(-1, 4), -jnp.ones((b.shape[0] * 365, 1))], axis=1)
sp = T.site_params(T.decode(jnp.asarray(z_hat)), tc.I_LLS)
Tsim, _, _ = T.simulate(sp, W5(jnp.tile(blocks, (3, 1, 1))), W5(blocks), assimilate=False)
_, outs = tc.rollout(x0, -jnp.ones((n, 2)), tc.make_forcing(blocks, n, warming=0.0), None, ctx)
print(Tsim[:, tc.K1M].mean(), outs.t_soil_1m.mean())     # should agree to numerical precision

import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
from bcc import tasiapik_control as tc

COL = {"open loop": "tab:blue", "iLQR": "tab:red", "MPC": "tab:orange",
       "robust": "tab:purple", "nominal": "tab:blue",
       "LLS, no management": "0.35", "shrubs": "#173526", "snow removal": "white"}



def plot_mpc_full(U_ol, U_mpc, x0_true, W_true, ctx_true, obj, planners):

    res = {
        "Open-loop": tc.evaluate(
            U_ol, x0_true, W_true, ctx_true, obj, planners
        ),
        "MPC": tc.evaluate(
            U_mpc, x0_true, W_true, ctx_true, obj, planners
        ),
    }

    T = len(res["MPC"]["r"])
    yrs = np.arange(1, T + 1)

    colors = {
        "Open-loop": "#000000",
        "MPC": "#30661C",
    }

    fig, ax = plt.subplots(
        1, 3,
        figsize=(15, 4),
        constrained_layout=True,
    )

    # ---------------------------------------------------------
    # A. Environmental disturbance
    # ---------------------------------------------------------
    disturbance = np.asarray(W_true[:, 0, 6])

    ax[0].bar(yrs, disturbance,  color="0.7",  width=0.8,    label="Snow-catch factor",   )

    ax[0].axhline(
        2.0,
        color="black",
        linestyle="--",
        linewidth=1,
        label="Nominal value",
    )

    ax[0].set(
        title="Environmental disturbance",
        xlabel="Year",
        ylabel="Snow-catch factor",
    )

    ax[0].legend(frameon=False, fontsize=10)

    # ---------------------------------------------------------
    # B. Management decisions
    # ---------------------------------------------------------
    for name, r in res.items():

        c = colors[name]

        # Solid line: shrub cover
        ax[1].step(
            yrs,
            r["cover"],
            where="post",
            color=c,
            linewidth=2.5,
            label=f"{name}: shrub cover",
        )

        # Dashed line: snow removal
        ax[1].step(
            yrs,
            r["snow_mgmt"],
            where="post",
            color=c,
            linewidth=2.5,
            linestyle="--",
            label=f"{name}: snow removal",
        )

    ax[1].set(
        title="Management decisions",
        xlabel="Year",
        ylabel="Control intensity",
        ylim=(-0.05, 1.05),
    )

    ax[1].legend(frameon=False, fontsize=10)

    # ---------------------------------------------------------
    # C. Physical response
    # ---------------------------------------------------------
    # for name, r in res.items():

    #     ax[2].plot(
    #         yrs,
    #         r["t1m"],
    #         color=colors[name],
    #         linewidth=2.5,
    #         label=name,
    #     )

    # ax[2].axhline(
    #     ctx_true.t_thr,
    #     color="black",
    #     linestyle=":",
    #     linewidth=1.5,
    #     label="Temperature threshold",
    # )

    # ax[2].set(
    #     title="Permafrost response",
    #     xlabel="Year",
    #     ylabel=r"Mean annual soil temperature at 1 m ($^\circ$C)",
    # )

    # ax[2].legend(frameon=False, fontsize=10)

    # ---------------------------------------------------------
    # D. Cumulative reward
    # ---------------------------------------------------------
    for name, r in res.items():

        ax[2].plot(
            yrs,
            np.cumsum(r["r"]),
            color=colors[name],
            linewidth=2.5,
            label=f"{name} (J = {r['J']:.2f})",
        )

    ax[2].set(
        title="Cumulative objective",
        xlabel="Year",
        ylabel="Cumulative reward",
    )

    ax[2].legend(frameon=False, fontsize=10)

    # ---------------------------------------------------------
    # Formatting
    # ---------------------------------------------------------
    for a in ax.flat:
        a.grid(alpha=0.5)
        a.set_axisbelow(True)

    fig.suptitle(
        "Adaptive forest management under uncertain conditions",
        fontsize=15,
        fontweight="bold",
    )

    fig.savefig(
        f"{FIG}/tasiapik_mpc_comparison.png",
        dpi=600,
        bbox_inches="tight", transparent = True
    )

    fig.savefig(
        f"{FIG}/tasiapik_mpc_comparison.pdf",
        bbox_inches="tight"
    )


plot_mpc_full(np.tanh(V_ol), np.tanh(V_mpc), x0_true, W_true, ctx_true, obj, planners)



# ----------------------------------------------------------------------------
# 1. convergence of the optimizers
# ----------------------------------------------------------------------------
def plot_convergence(h_shoot, h_ilqr, J_base):
    """h_*: J per iteration (maximised). J_base: dict name -> J of a baseline policy."""
    J_best = max(np.max(h_shoot), np.max(h_ilqr))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)

    ax[0].plot(h_shoot, color="black", label=f"single shooting (Adam), {len(h_shoot)} it")
    ax[0].plot(h_ilqr, color="#30661C", marker="o", ms=3, label=f"iLQR, {len(h_ilqr) - 1} it")
    for k, J in J_base.items():
        if k != "open loop":
            ax[0].axhline(J, color=COL.get(k, "k"), ls="--", lw=2, label=k)
    ax[0].set(xlabel="iteration", ylabel="J", title="Objective during optimisation" )
    ax[0].legend(fontsize=10)

    # gap to the best J found, log scale: shows the rate of convergence
    for h, c, lab in ((h_shoot, "black", "shooting"), (h_ilqr, "#30661C", "iLQR")):
        gap = np.maximum(J_best - np.asarray(h), 1e-8)
        ax[1].semilogy(gap, color=c, label=lab)
    ax[1].set(xlabel="iteration", ylabel="J* - J (log)", title="Gap to the best J found")
    ax[1].legend(fontsize=10)
    plt.savefig(f"{FIG}/08_plot_convergence.png", transparent = True)
    return fig


# ----------------------------------------------------------------------------
# 2. optimised policy and its outcome (nominal model)
# ----------------------------------------------------------------------------
def plot_policy(policies, x0, W, ctx, obj, planners):
    """policies: dict name -> U (T, 2) in [-1, 1]."""
    res = {k: tc.evaluate(U, x0, W, ctx, obj, planners) for k, U in policies.items()}
    T = len(next(iter(res.values()))["r"]); yrs = np.arange(1, T + 1)
    fig, ax = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for k, r in res.items():
        c, lw = COL.get(k, None), 2.2 if k in ("open loop", "iLQR", "MPC") else 1.2
        ax[0, 0].step(yrs, r["cover"], where="post", color=c, lw=lw, label=f"{k} (J={r['J']:.2f})")
        ax[0, 1].step(yrs, r["snow_mgmt"], where="post", color=c, lw=lw)
        ax[0, 2].plot(yrs, r["t1m"], color=c, lw=lw)
        ax[1, 0].plot(yrs, np.cumsum(r["r"]), color=c, lw=lw)
        ax[1, 1].plot(yrs, r["r"], color=c, lw=lw)
    ax[0, 0].set(title="Shrub fraction u (0 = LLS, 1 = MS)", ylim=(-0.05, 1.05), xlabel="year")
    ax[0, 0].legend()
    ax[0, 1].set(title="Snow removal s", ylim=(-0.05, 1.05), xlabel="year")
    ax[0, 2].axhline(ctx.t_thr, color="k", lw=0.8, ls=":")
    ax[0, 2].set(title="Mean annual soil temperature at 1 m (°C)", xlabel="year")
    ax[1, 0].set(title="Cumulative reward", xlabel="year")
    ax[1, 1].set(title="Reward per year", xlabel="year")

    # decomposition of J over the horizon: thaw damage vs management cost
    names = list(res); x = np.arange(len(names))
    thaw, mgmt = [], []
    for k, U in policies.items():
        _, o = tc.rollout(x0, U, W, None, ctx)
        thaw.append(float((-0.5 * obj.w_thaw * o.alt ** 2).sum()))
        mgmt.append(float(o.dC.sum()))
    ax[1, 2].bar(x - 0.2, thaw, 0.4, label="thaw damage", color="tab:red")
    ax[1, 2].bar(x + 0.2, mgmt, 0.4, label="management cost", color="tab:gray")
    ax[1, 2].set_xticks(x); ax[1, 2].set_xticklabels(names, rotation=30, ha="right")
    ax[1, 2].axhline(0, color="k", lw=0.5); ax[1, 2].legend()
    ax[1, 2].set_title("Decomposition of J")
    plt.savefig(f"{FIG}/08_plot_policy.png")
    return fig, res


# ----------------------------------------------------------------------------
# 3. open loop vs MPC on the TRUE system (posterior draw + bootstrapped weather + snow noise)
# ----------------------------------------------------------------------------
def plot_mpc(U_ol, U_mpc, x0_true, W_true, ctx_true, obj, planners):
    res = {"open loop": tc.evaluate(U_ol, x0_true, W_true, ctx_true, obj, planners),
           "MPC": tc.evaluate(U_mpc, x0_true, W_true, ctx_true, obj, planners)}
    T = len(res["MPC"]["r"]); yrs = np.arange(1, T + 1)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4), constrained_layout=True)
    ax[0].bar(yrs, W_true[:, 0, 6], color="0.8")
    ax[0].axhline(1.0, color="k", lw=0.8)
    ax[0].set(title="Disturbance: snow-catch factor", xlabel="year")
    for k, r in res.items():
        ax[1].step(yrs, r["snow_mgmt"], where="post", color=COL[k], label=f"{k} (J={r['J']:.2f})")
        ax[2].plot(yrs, r["t1m"], color=COL[k])
        ax[3].plot(yrs, np.cumsum(r["r"]), color=COL[k])
    ax[1].set(title="Snow removal s", xlabel="year", ylim=(-0.05, 1.05)); ax[1].legend(fontsize=8)
    ax[2].axhline(ctx_true.t_thr, color="k", lw=0.8, ls=":")
    ax[2].set(title="T at 1 m on the true system (°C)", xlabel="year")
    ax[3].set(title="Cumulative reward on the true system", xlabel="year")
    plt.savefig(f"{FIG}/08_plot_mpc.png")
    return fig


# ----------------------------------------------------------------------------
# 4. nominal vs robust plan over held-out posterior draws
# ----------------------------------------------------------------------------
def plot_robust(J_by_plan):
    """J_by_plan: dict name -> list of J over the same test draws (paired)."""
    names = list(J_by_plan); J = np.array([J_by_plan[k] for k in names])   # (plans, draws)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for j in range(J.shape[1]):
        ax[0].plot(range(len(names)), J[:, j], color="0.7", lw=0.8, marker="o", ms=3)   # paired draws
    ax[0].bar(range(len(names)), J.mean(1), color=[COL[k] for k in names], alpha=0.6)
    ax[0].plot(range(len(names)), J.min(1), "kv", label="worst draw")
    ax[0].set_xticks(range(len(names))); ax[0].set_xticklabels(names)
    ax[0].set(ylabel="J", title="J on held-out posterior draws"); ax[0].legend()
    if len(names) == 2:
        d = J[1] - J[0]
        ax[1].bar(range(len(d)), d, color=np.where(d >= 0, "tab:green", "tab:red"))
        ax[1].axhline(0, color="k", lw=0.5)
        ax[1].set(title=f"{names[1]} minus {names[0]}, per draw", xlabel="draw", ylabel="ΔJ")
    plt.savefig(f"{FIG}/08_plot_robust.png")
    return fig


# ----------------------------------------------------------------------------
# 5. iLQR feedback gains by state group
# ----------------------------------------------------------------------------
def plot_gains(K):
    K = np.asarray(K); N = tc.N                           # (T, 2, 82)
    groups = {"enthalpy H": slice(0, N), "refrozen ice D": slice(N, 2 * N),
              "station snow": slice(2 * N, 2 * N + 1), "previous cover": slice(2 * N + 1, 2 * N + 2)}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True, sharey=True)
    for a, (j, nm) in zip(ax, enumerate(["shrub cover", "snow removal"])):
        for g, s in groups.items():
            a.semilogy(np.linalg.norm(K[:, j, s], axis=-1) + 1e-12, label=g)
        a.set(title=f"Gain norm, action: {nm}", xlabel="year")
    ax[0].set_ylabel("‖K‖ (scaled state units)"); ax[0].legend(fontsize=8)
    plt.savefig(f"{FIG}/08_plot_gains.png")

    return fig


# ----------------------------------------------------------------------------
# usage 
# ----------------------------------------------------------------------------
J_base = {k: tc.evaluate(U, x0, W_fc, ctx, obj, planners)["J"] for k, U in base.items()}
plot_convergence(h, hi, J_base)

pol = dict(base); pol["iLQR"] = jnp.tanh(V_il)
fig, res_nom = plot_policy(pol, x0, W_fc, ctx, obj, planners)

plot_mpc(jnp.tanh(V_ol), jnp.tanh(V_mpc), x0_true, W_true, ctx_true, obj, planners)

J_by_plan = {n: [tc.evaluate(jnp.tanh(V), tc.initial_state(c, blocks), W_fc, c, obj, planners)["J"]
                 for c in test] for n, V in {"nominal": V_ol, "robust": V_rob}.items()}
plot_robust(J_by_plan)

plot_gains(K)




# control problem for the website


# ----------------------------------------------------------------------------
# Save control results for the interactive website
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# Save control results for the interactive website
# ----------------------------------------------------------------------------
control_path = "results/tasiapik_control_outputs.npz"

pol_nom = dict(base); pol_nom["iLQR"] = jnp.tanh(V_il)         # scored on the planning model
pol_true = dict(pol_nom); pol_true["MPC"] = jnp.tanh(V_mpc)    # scored on the uncertain system

res_nominal = {k: tc.evaluate(U, x0, W_fc, ctx, obj, planners) for k, U in pol_nom.items()}
res_true = {k: tc.evaluate(U, x0_true, W_true, ctx_true, obj, planners) for k, U in pol_true.items()}
for k, r in res_true.items():
    print(f"true system  {k:20s} J={r['J']:.3f}")          # MPC and open loop should match the earlier printout

def pack(res):
    names = list(res)
    st = lambda key: np.stack([np.asarray(res[n][key]) for n in names])
    return dict(names=np.asarray(names), cover=st("cover"), snow=st("snow_mgmt"),
                t1m=st("t1m"), reward=st("r"), J=np.asarray([res[n]["J"] for n in names]))

# iLQR gains by state group, per action: (2, 4, TH)
Kn, N_ = np.nan_to_num(np.asarray(K)), tc.N
groups = {"enthalpy H": slice(0, N_), "refrozen ice D": slice(N_, 2 * N_),
          "station snow": slice(2 * N_, 2 * N_ + 1), "previous cover": slice(2 * N_ + 1, 2 * N_ + 2)}
gain_norms = np.stack([[np.linalg.norm(Kn[:, a, s], axis=-1) for s in groups.values()] for a in range(2)])

np.savez_compressed(
    control_path,
    years=np.arange(1, TH + 1), t_thr=float(ctx.t_thr),
    **{f"nom_{k}": v for k, v in pack(res_nominal).items()},
    **{f"true_{k}": v for k, v in pack(res_true).items()},
    disturbance=np.asarray(W_true[:, 0, 6]),
    gain_norms=gain_norms, gain_groups=np.asarray(list(groups)),
    gain_actions=np.asarray(["shrub cover", "snow removal"]),
)
print(f"Saved control results to {control_path}")


# control_path = "results/tasiapik_control_outputs.npz"

# # Nominal policies (including iLQR)
# policy_names = list(pol)
# policy_results = [res_nom[k] for k in policy_names]

# # MPC evaluated on the true system
# mpc_results = {
#     "open loop": tc.evaluate(
#         jnp.tanh(V_ol), x0_true, W_true, ctx_true, obj, planners
#     ),
#     "MPC": tc.evaluate(
#         jnp.tanh(V_mpc), x0_true, W_true, ctx_true, obj, planners
#     ),
# }

# def stack_results(results, key):
#     return np.stack([np.asarray(r[key]) for r in results])

# np.savez_compressed(
#     control_path,

#     years=np.arange(1, TH + 1),

#     # Nominal management strategies
#     policy_names=np.asarray(policy_names),
#     cover=stack_results(policy_results, "cover"),
#     snow_mgmt=stack_results(policy_results, "snow_mgmt"),
#     t1m=stack_results(policy_results, "t1m"),
#     reward=stack_results(policy_results, "r"),
#     J=np.asarray([r["J"] for r in policy_results]),

#     # MPC comparison on the true system
#     mpc_names=np.asarray(list(mpc_results)),
#     mpc_cover=stack_results(list(mpc_results.values()), "cover"),
#     mpc_snow=stack_results(list(mpc_results.values()), "snow_mgmt"),
#     mpc_t1m=stack_results(list(mpc_results.values()), "t1m"),
#     mpc_reward=stack_results(list(mpc_results.values()), "r"),
#     mpc_J=np.asarray([r["J"] for r in mpc_results.values()]),

#     # Environmental disturbance
#     disturbance=np.asarray(W_true[:, 0, 6]),

#     # iLQR feedback gains
#     gain_norm=np.stack([
#         np.linalg.norm(np.asarray(K)[:, j, :], axis=-1)
#         for j in range(2)
#     ]),

#     # Robust optimization
#     robust_names=np.asarray(list(J_by_plan)),
#     robust_J=np.asarray(list(J_by_plan.values())),
# )

# print(f"Saved control results to {control_path}")