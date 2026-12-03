"""Planning on the differentiable column.

Provided: single shooting. To write: iLQR and MPC (see README, section 5).

Objective (to maximise over the control sequence u_0..u_{T-1}):

    J = sum_t  w_carbon * dC_t  -  (w_thaw / 2) * ALT_t^2  -  w_effort * |u_t|^2

dC_t: carbon gained in year t (kg C/m^2); ALT_t: active-layer thickness (m),
penalised quadratically (convex damage); w_effort: cost of planting/thinning.
Controls are parameterised as u = tanh(v) so that v is unconstrained.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
# from functools import partial

from .model import annual_step, rollout  # noqa: F401  (annual_step: you will need it)

class Objective(NamedTuple):
    w_carbon: float = 1.0
    w_thaw: float = 0.05
    w_effort: float = 0.002


def rewards(outs, U, obj):
    return obj.w_carbon * outs.dC - 0.5 * obj.w_thaw * outs.alt ** 2 - obj.w_effort * jnp.sum(U ** 2, axis=-1)


def total_reward(V, x0, W, grid, p, obj, mask=None):
    """J for one weather sequence W (T, 365, 3). `mask` zeroes rewards past the episode end."""
    U = jnp.tanh(V)
    _, outs = rollout(x0, U, W, grid, p)
    r = rewards(outs, U, obj)
    if mask is not None:
        r = r * mask
    return jnp.sum(r), outs

def total_cost(V, x0, W, grid, p, obj, mask=None):
    """J for one weather sequence W (T, 365, 3). `mask` zeroes rewards past the episode end."""
    U = jnp.tanh(V)
    _, outs = rollout(x0, U, W, grid, p)
    r = rewards(outs, U, obj)
    if mask is not None: r = r * mask
    return -jnp.sum(r)

# ----------------------------------------------------------------------------
# 0. Single shooting: gradient ascent on the whole control sequence
# ----------------------------------------------------------------------------
def make_shooting(grid, p, obj, lr=0.1):
    """Returns (init, step). W may carry a leading scenario axis (K, T, 365, 3):
    then the objective is the average over scenarios (sample-average approximation)."""
    opt = optax.adam(lr)

    def mean_J(V, x0, W, mask):
        if W.ndim == 4: # for Tasiapik
            J = jax.vmap(lambda w: total_reward(V, x0, w, grid, p, obj, mask)[0])(W)
            return jnp.mean(J)
        return total_reward(V, x0, W, grid, p, obj, mask)[0]

    @jax.jit
    def step(V, opt_state, x0, W, mask):
        J, g = jax.value_and_grad(mean_J)(V, x0, W, mask)
        updates, opt_state = opt.update(-g, opt_state, V)   # ascent
        return optax.apply_updates(V, updates), opt_state, J

    return opt.init, step


def shooting(x0, W, grid, p, obj, V0=None, iters=200, lr=0.1, mask=None, verbose=False):
    T = W.shape[-3]
    V = jnp.zeros((T, 2)) if V0 is None else V0
    mask = jnp.ones(T) if mask is None else mask
    init, step = make_shooting(grid, p, obj, lr)
    st = init(V)
    hist = []
    for i in range(iters):
        V, st, J = step(V, st, x0, W, mask)
        hist.append(float(J))
        if verbose and (i % 25 == 0 or i == iters - 1):
            print(f"  shooting it {i:4d}  J = {float(J):.4f}")
    return V, np.array(hist)


# ----------------------------------------------------------------------------
# TASK 1. iLQR 
# ----------------------------------------------------------------------------
def state_rollout(x0, V, W, grid, p):
    def step(x, data):
        v, w = data
        xn, _ = annual_step(x, jnp.tanh(v), w, grid, p)
        return xn, xn
    _, xs = jax.lax.scan(step, x0, (V, W))
    return jnp.concatenate((x0[None], xs))


def make_feedback_rollout(grid, p):
    @jax.jit
    def run(X, V, W, k, K, alpha):
        def advance(x, data):
            xb, vb, kt, Kt, w = data
            v = vb + alpha * kt + Kt @ (x - xb)
            xn, _ = annual_step(x, jnp. tanh(v), w, grid, p)
            return xn, (xn, v)
        _, (xx, vv) = jax.lax.scan(advance, X[0], (X[:-1], V, k, K, W))
        return jnp.concatenate((X[:1], xx)), vv
    return run

def backward_pass(derivatives, controls, regularization=0.0):
    """Eliminate controls backward; keep original curvature in tail updates.

    Regularization affects the control solve only. Substituting the resulting
    affine correction into the original quadratic model gives the full tail
    formulas, which also apply when some controls are fixed at their bounds.
    """
    F, c, C, p, P = derivatives
    nx, nu, horizon = len(p), controls.shape[1], len(controls)
    k, K = np.zeros((horizon, nu)), np.zeros((horizon, nu, nx))
    linear_change, quadratic_change = 0.0, 0.0
    for t in range(horizon - 1, -1, -1):
        q = c[t] + F[t].T @ p        # algorithm 1 step 1.1
        M = C[t] + F[t].T @ P @ F[t] # algorithm 1 step 1.1
        M = 0.5 * (M + M.T) # symmetrize M
        qx, qu = q[:nx], q[nx:]
        Mxx, Mux, Muu = M[:nx, :nx], M[nx:, :nx], M[nx:, nx:]
        stabilized = Muu + regularization * np.eye(nu)  # Q_vv + mu * I to keep the step small
        k_t = np.linalg.solve(stabilized, -qu)  # algorithm 1 step 1.2
        K_t = np.linalg.solve(stabilized, -Mux) # algorithm 1 step 1.2
        # if np.any(free): K[free] = np.linalg.solve(stabilized[np.ix_(free, free)], -Hux[free])
        k[t], K[t] = k_t, K_t
        linear_change += qu @ k_t
        quadratic_change += 0.5 * k_t @ Muu @ k_t
        p = qx + Mux.T @ k_t + K_t.T @ qu + K_t.T @ Muu @ k_t    # algorithm 1 step 1.3 eq. 21 for nonlinear iLQR 
        P = Mxx + Mux.T @ K_t + K_t.T @ Mux + K_t.T @ Muu @ K_t  # algorithm 1 step 1.3 eq. 21 for nonlinear iLQR 
        P = 0.5 * (P + P.T)    # symmetrize P 
        if not np.all(np.isfinite(P)) or not np.all(np.isfinite(p)): raise np.linalg.LinAlgError("nonfinite quadratic tail")
    return k, K, linear_change, quadratic_change

def make_linearizer(grid, p, obj, nx):
    effort = lambda v: obj.w_effort * jnp.sum(jnp.tanh(v) ** 2)

    def f_aug(z, w):
        x, v = z[:nx], z[nx:]
        xn, outs = annual_step(x, jnp.tanh(v), w, grid, p)
        out = jnp.concatenate([xn, jnp.stack([outs.dC, outs.alt])])
        return out, out                      # (thing to differentiate, aux)

    def one(z, w):
        J, out = jax.jacfwd(f_aug, has_aux=True)(z, w)
        F, gC, gA, alt = J[:nx], J[nx], J[nx + 1], out[nx + 1]
        v = z[nx:]
        c = -obj.w_carbon * gC + obj.w_thaw * alt * gA
        c = c.at[nx:].add(jax.grad(effort)(v))
        C = obj.w_thaw * jnp.outer(gA, gA)                    # Gauss-Newton
        C = C.at[nx:, nx:].add(jax.hessian(effort)(v))        # exact, cheap
        return F, c, C

    batched = jax.jit(jax.vmap(one))
    def linearize(X, V, W):
        z = jnp.concatenate((X[:-1], V), axis=1)
        F, c, C = map(np.asarray, batched(z, W))
        return F, c, C, np.zeros(nx), np.zeros((nx, nx))      # no terminal cost, initial p, P = 0
    return linearize


def ilqr(x0, W, grid, p, obj, V0=None, iters=30, mu=1.0, verbose=False):
    """Iterative LQR on the annual system x_{t+1} = f(x_t, tanh(v_t), w_t).

    Return the optimised V (T, 2), the feedback gains K (T, 2, n_x), the
    nominal states X (T, n_x) and the history of J.

    Hints
    - Minimise the cost l_t = -w_c dC_t + (w_t / 2) ALT_t^2 + w_e |tanh v_t|^2. (non linear)
    - Linearise with forward-mode autodiff: jax.jacfwd of annual_step with
      respect to (x, v) gives f_x, f_v, and the same for dC and ALT. Each call
      goes through 365 days of the soil column, so vmap over the years and jit.
    - Gauss-Newton: take the curvature of l from its quadratic terms only
      (w_t * a a^T for the ALT term). Never differentiate the simulator twice.
    - Backward pass: the usual Riccati recursion on q_x, q_v, M_xx, M_vv, M_vx,
      with M_vv + mu * I to keep the step small. Forward pass with a line search
      on alpha, then adapt mu (smaller after a success, larger after a failure).
    - Start with a large mu (about 1): the first full step can saturate tanh,
      and the algorithm then stays stuck with zero gradients.
    """

    T = W.shape[-3]
    x0 = jnp.asarray(x0); T, nx, nu = len(W), len(x0), 2
    V = jnp.zeros((T, nu)) if V0 is None else jnp.asarray(V0)
    linearize = make_linearizer(grid, p, obj, nx)
    fb = make_feedback_rollout(grid, p)
    X = state_rollout(x0, V, W, grid, p)
    cost = float(total_cost(V, x0, W, grid, p, obj))
    if not np.isfinite(cost) or not np.all(np.isfinite(X)): raise ValueError("initial rollout must have finite states and cost")
    history = [-float(cost)]
    maximum_regularization = 1e12

    for it in range(iters):
        if verbose and (it % 10 == 0 or it == iters - 1):
                    print(f"  iLQR     it {it:3d}  J = {-float(cost):.4f}")
        derivs = linearize(X, V, W)
        accepted = False
        while mu <= maximum_regularization and not accepted:
            try: k, K, d1, d2 = backward_pass(derivs, np.asarray(V), mu)
            except np.linalg.LinAlgError: mu *= 10.; continue
            for e in range(12):
                alpha = 0.5 ** e
                Xc, Vc = fb(X, V, W, jnp.asarray(k), jnp.asarray(K), alpha)
                cand = float(total_cost(Vc, x0, W, grid, p, obj))
                predicted = -(alpha * d1 + alpha**2 * d2)
                if (np.all(np.isfinite(Xc)) and np.isfinite(cand) and cand < cost and cost - cand >= 1e-4 * max(predicted, 0.)):
                    X, V, cost = Xc, Vc, cand
                    history.append(-float(cost))
                    mu = max(1e-6, mu / 3.)
                    accepted = True
                    break
            if not accepted:  mu *= 10.
        if not accepted:  break  

    # Return gains about the final accepted trajectory, not its predecessor.
    derivs = linearize(X, V, W)
    gain_mu = min(mu, maximum_regularization)
    while True:
        try: _, K, _, _ = backward_pass(derivs, np.asarray(V), gain_mu); break
        except np.linalg.LinAlgError:
            gain_mu = max(1e-8, gain_mu * 10.)
            if gain_mu > maximum_regularization:
                K = np.full((T, nu, nx), np.nan); break

    return V, K, X, history


# ----------------------------------------------------------------------------
# TASK 2. Model predictive control
# ----------------------------------------------------------------------------
def mpc(x0, W_true, plan_forcing, grid, p_plan, obj, p_true=None, V0 = None, horizon = 50,
        iters_first = 100, lr_first = 0.05, iters = 10, lr = 0.05, step_size = 1, verbose=False):
    """Receding-horizon control.

    Every year t: observe the true state x_t, re-optimise the next `horizon`
    years with the planner's model (forest parameters p_plan, forecast function
    plan_forcing(t, horizon)), apply the first action, then advance the true
    system with the true weather W_true[t] and the true parameters p_true
    (p_plan if None).

    Hints
    - Warm-start each re-plan with the previous plan shifted by one year: a few
      gradient steps per year are then enough.
    - Near the end of the episode, mask the years past T in the objective.
    - Return the actions applied and the Outputs of the true system.
    """
    p_true = p_plan if p_true is None else p_true
    T = int(W_true.shape[0])
    x = jnp.asarray(x0)

    H = T if (horizon is None or horizon > T) else int(horizon)
    # Fixed-shape problems so each jitted function compiles once.
    # The first plan gets a larger learning rate and more iterations; later re-plans
    # are warm-started, so a few small steps are enough.

    init_first, step_first = make_shooting(grid, p_plan, obj, lr_first)
    init_warm, step_warm = make_shooting(grid, p_plan, obj, lr)
    true_step = jax.jit(lambda x, u, w: annual_step(x, u, w, grid, p_true))

    V_applied, outs_list = [], []
    V = jnp.zeros((H, 2)) if V0 is None else jnp.asarray(V0)[:H]

    for t in range(0, T, step_size):             
        W_plan = jnp.asarray(plan_forcing(t, H))
        # mask the years of the planning window that fall past the end of the episode
        mask = (t + jnp.arange(H) < T).astype(x.dtype)

        cold = (t == 0 and V0 is None)
        init, step, n_it = (init_first, step_first, iters_first) if cold else (init_warm, step_warm, iters)
        opt_state = init(V)
        for _ in range(n_it):
            V, opt_state, J = step(V, opt_state, x, W_plan, mask) # make prediction based on planned weather
        
        for i in range(min(step_size, T - t)):
            x, out = true_step(x, jnp.tanh(V[i]), W_true[t+i])
        
            outs_list.append(out); V_applied.append(V[i])

        # shift the plan by one year; repeat the last row for the new final year. 
        # the last row repeated can cause some issue if the horizon is short
        V = jnp.concatenate([V[step_size:], V[-step_size:]], axis=0)

        if verbose and (t % 10 == 0 or t >= T - step_size):
            print(f"  MPC      it {t:4d}  J = {float(J):.4f}")

    V_ = jnp.stack(V_applied)
    outs = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *outs_list)

    return V_, outs, rewards(outs, jnp.tanh(V_), obj)


def evaluate(V, x0, W_true, grid, p_true, obj):
    U = jnp.tanh(V)
    _, outs = rollout(x0, U, W_true, grid, p_true)
    r = rewards(outs, U, obj)
    return dict(
        J=float(r.sum()),
        carbon=float(obj.w_carbon * outs.dC.sum()),
        carbon_arr = outs.dC,
        alt_pen=float((0.5 * obj.w_thaw * outs.alt ** 2).sum()),
        effort=float((obj.w_effort * (U ** 2).sum(-1)).sum()),
        alt=np.asarray(outs.alt),
        cum=np.asarray(jnp.cumsum(r)), #iter 1 has just iter 1, iter 50 has sum of 50 years, every one starts close to 0 (no carbon accumulated and ALT close to 0)
        cum_carbon=np.asarray(jnp.cumsum(obj.w_carbon * outs.dC)),
        U=np.asarray(U),
    )
