"""Calibrate the column on the four Tasiapik profiles (Levenberg-Marquardt), then a Laplace posterior.

  python scripts/06_calibrate.py           # writes results/tasiapik_fit.npz

Stage 1: equal weight per site, nominal 1 degC error.
Stage 2: per-site error scale and lag-1 autocorrelation estimated from the stage-1
residuals; each site's weight uses its effective number of independent days.
Stage 3: Laplace (Gauss-Newton) posterior at the optimum.


`--tag=no_gw --prior=lam_gw:0.0001:0.01` (no underground water) et `--tag=no_inf --prior=f_inf:0.0005:0.01` (no refreeze of infiltrated melting water).
"""
import sys, time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcc import tasiapik as tk

ROOT = Path(__file__).resolve().parents[1]

# Levenberg-Marquardt iterative algorithm for non-linear least squares
# needs to start from prior p ideally close to solution
# p->p+q, where f(p+q) is linearised \approx f(p) + Jq, J = jacobian
# the minimum is attained when grad_q S = 0. q is found by solving amortized eq (J.T J + lmb diag (J.T J)^-1)q = -J.T f(p)
# reference: https://fr.wikipedia.org/wiki/Algorithme_de_Levenberg-Marquardt
def lm(fun, jac, z, iters=30, lam=1.0, max_step=1.0, log=print):
    r = np.asarray(fun(z)); cost = r @ r
    for it in range(iters):
        J = np.asarray(jac(z))
        A, b = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -b)
            step *= min(1.0, max_step / np.abs(step).max())     # trust region in z (log/logit units)
            z_new = z + step
            r_new = np.asarray(fun(z_new)); c_new = r_new @ r_new
            if np.isfinite(c_new) and c_new < cost:
                z, r, lam = z_new, r_new, max(lam / 3, 1e-6)
                break
            lam *= 4
            if lam > 1e6:
                return z, r, J
        log(f"  it {it:2d}  cost {cost:12.2f} -> {c_new:12.2f}  lam {lam:.1e}  |step| {np.linalg.norm(step):.3f}")
        rel = (cost - c_new) / cost
        cost = c_new
        if rel < 1e-5:
            break
    return z, r, np.asarray(jac(z))


def site_stats(z, P):
    """RMSE, bias, error sd and lag-1 autocorrelation of residuals per site (calibration days)."""
    at, station = jax.jit(lambda z: tk.predict(z, P)[:2])(jnp.asarray(z))
    out = []
    for m, o in zip(at, P.obs):
        e = np.asarray(m) - o
        e[~P.cal] = np.nan
        ok = np.isfinite(e)
        e0 = e[:-1][ok[:-1] & ok[1:]]; e1 = e[1:][ok[:-1] & ok[1:]]
        rho = np.corrcoef(e0, e1)[0, 1]
        out.append(dict(n=int(ok.sum()), rmse=float(np.sqrt(np.nanmean(e ** 2))), bias=float(np.nanmean(e)),
                        sd=float(np.nanstd(e)), rho=float(rho)))
    es = np.asarray(station) - P.snow_obs
    es[~P.cal_all] = np.nan
    ok = np.isfinite(es)
    rho = np.corrcoef(es[:-1][ok[:-1] & ok[1:]], es[1:][ok[:-1] & ok[1:]])[0, 1]
    out.append(dict(n=int(ok.sum()), rmse=float(np.sqrt(np.nanmean(es ** 2))), bias=float(np.nanmean(es)),
                    sd=float(np.nanstd(es)), rho=float(rho)))
    return out


def _t(nm):
    return tk.transform(nm)


def show(z, mu, sd, names, psd=None):
    for i, nm in enumerate(names):
        extra = f"   sd(z) {psd[i]:.3f} (prior {sd[i]:.2f})" if psd is not None else ""
        print(f"  {nm:10s} {float(tk._inv(z[i], _t(nm))):9.4f}   prior {float(tk._inv(mu[i], _t(nm))):9.4f}{extra}")


def arg(name, default=None):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


def main():
    """Options: --fresh (redo stage 1), --tag=NAME (output name),
    --prior=k_ratio:1.3:0.02,f_inf:0.001:0.01  (override prior median:sd, physical median)."""
    D = tk.load(str(ROOT / "data/tasiapik"))
    P = tk.problem(D)
    mu, sd, names = tk.prior()
    tag = arg("tag", "fit")
    # tag = "no_gw"
    # tag = "no_inf"
    prior = filter(None, arg("prior", "").split(","))
    # prior = ["lam_gw:0.0001:0.01"]
    # prior = ["f_inf:0.0005:0.01"]
    for item in prior:
        nm, m, s_ = item.split(":")
        i = names.index(nm)
        mu[i], sd[i] = float(tk._fwd(float(m), _t(nm))), float(s_)
    n = [int((np.isfinite(o) & P.cal[:, None]).sum()) for o in P.obs]
    n.append(int((np.isfinite(P.snow_obs) & P.cal_all).sum()))
    print("calibration observations per site (+ snow):", dict(zip(list(tk.SITES) + ["snow"], n)))

    # stage 1: nominal errors (1 degC, 0.15 m) and a guessed effective sample size: daily
    # residuals are autocorrelated (lag-1 ~0.97, variance inflation ~65) and the sensors of a
    # profile share most of their error, so a site carries far less information than n suggests.
    n_sens = np.array([len(dp) for dp in P.depths] + [1])
    w1 = 1.0 / np.sqrt(65.0 * n_sens)
    fun = jax.jit(lambda z, w: tk.residuals(z, P, w, mu, sd))
    jac = jax.jit(jax.jacfwd(lambda z, w: tk.residuals(z, P, w, mu, sd)))
    t = time.time()
    cache = ROOT / f"results/tasiapik_{tag}_stage1.npy"
    if cache.exists() and "--fresh" not in sys.argv:
        z = np.load(cache)
    else:
        z, r, J = lm(lambda z: fun(z, w1), lambda z: jac(z, w1), mu.copy())
        (ROOT / "results").mkdir(exist_ok=True); np.save(cache, z)
    print(f"stage 1 done in {time.time() - t:.0f} s")
    show(z, mu, sd, names)
    st = site_stats(z, P)
    for s, d in zip(list(tk.SITES) + ["snow"], st):
        print(f"  {s:5s} rmse {d['rmse']:.2f}  bias {d['bias']:+.2f}  rho {d['rho']:.3f}  n {d['n']}")

    # stage 2: honest weights. Residuals of the same site are strongly correlated in time
    # (and across depths); count each site as its effective number of independent days.
    sig = np.array([d["sd"] for d in st]) * np.r_[np.ones(len(tk.SITES)) / tk.SIGMA_T, 1 / tk.SIGMA_SNOW]
    rho = np.clip([d["rho"] for d in st], 0, 0.995)
    infl = (1 + rho) / (1 - rho)                          # variance inflation of an AR(1) mean
    w2 = 1.0 / (sig * np.sqrt(infl * n_sens))             # sensors at one site are not independent either
    print("stage 2 weights:", np.round(w2, 4), " inflation:", np.round(infl, 1))
    z, r, J = lm(lambda z: fun(z, w2), lambda z: jac(z, w2), z)
    st = site_stats(z, P)

    # stage 3: Laplace / Gauss-Newton posterior
    cov = np.linalg.inv(J.T @ J)
    psd = np.sqrt(np.diag(cov))
    prm = {k: np.asarray(v) for k, v in tk.decode(jnp.asarray(z)).items()}
    print("\nposterior median, and sd in the transformed (log / logit) space:")
    show(z, mu, sd, names, psd)
    for s, d in zip(list(tk.SITES) + ["snow"], st):
        print(f"  {s:5s} rmse {d['rmse']:.2f}  bias {d['bias']:+.2f}  rho {d['rho']:.3f}")
    (ROOT / "results").mkdir(exist_ok=True)
    np.savez(ROOT / f"results/tasiapik_{tag}.npz", z=z, cov=cov, mu=mu, sd=sd, names=np.array(names),
             w1=w1, w2=w2, stats=np.array([[d["rmse"], d["bias"], d["sd"], d["rho"]] for d in st]))


if __name__ == "__main__":
    main()
