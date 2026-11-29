"""run_jitter.py -- RQ3: how much random timing noise hides a typist?

Run from the repository root:
    python src/run_jitter.py

Defense: every key press and release is delayed by independent noise with
standard deviation sigma. With event times t and features x = A t (21 features
H + UD, A of shape 21 x 22), the jittered features are x~ = x + A e and
Cov(x~) = Sigma + sigma^2 A A^T.

Two attackers, both on the Killourhy-Maxion protocol (51 subjects):
  1. Non-adaptive: keeps the model fitted on clean typing. Prediction:
     E[d^2(x~)] = E[d^2(x)] + sigma^2 tr(Sigma^{-1} A A^T)   (exact).
     We measure how often the genuine user is still accepted (d^2 <= tau).
  2. Adaptive: refits on jittered typing and scores jittered attempts. Theory:
     the separation delta^T (Sigma + sigma^2 A A^T)^{-1} delta only decreases.
     We measure the equal-error rate as sigma grows.

Raw (not logged) features are used, because the defense acts linearly on raw
times. Outputs: docs/jitter_log.txt, docs/jitter_results.csv,
figures/final_jitter.png
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (FIG_DIR, DOC_DIR, SEED, GENUINE, TRAIN_REPS, PAPER_IMPOSTOR_REPS,
                    ALPHA, JITTER_SIGMAS_MS, JITTER_REPS)
from load_data import load_data, feature_columns, feature_groups
from methods import (my_mle, my_cholesky, my_mahalanobis2, my_eer, my_threshold,
                     my_flag, my_rate, my_event_matrix, my_jitter, my_jitter_trace,
                     my_separation)

LOG = []


def out(s=""):
    print(s)
    LOG.append(str(s))


def events_from_features(H, UD):
    """Rebuild the event times t = (p_1..p_K, r_1..r_K) of each attempt, with p_1 = 0:
    p_{k+1} = p_k + H_k + UD_k (since DD = H + UD) and r_k = p_k + H_k."""
    m, K = H.shape
    P = np.zeros((m, K))
    P[:, 1:] = np.cumsum(H[:, :-1] + UD, axis=1)
    return np.hstack([P, P + H])


def main():
    FIG_DIR.mkdir(exist_ok=True)
    DOC_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    df = load_data().sort_values(["subject", "sessionIndex", "rep"]).reset_index(drop=True)
    df["r"] = (df["sessionIndex"] - 1) * 50 + df["rep"]
    g = feature_groups(feature_columns(df.drop(columns="r")))
    cols = g["H"] + g["UD"]
    K = len(g["H"])
    A = my_event_matrix(K)
    p = len(cols)
    tau = my_threshold(ALPHA, p)
    sigmas = np.array(JITTER_SIGMAS_MS) / 1000.0           # seconds, like the data

    # ---- check the event matrix on the real data
    X_all = df[cols].to_numpy(float)
    T_all = events_from_features(df[g["H"]].to_numpy(float), df[g["UD"]].to_numpy(float))
    out("=== Event matrix A (21 x 22) ===")
    out(f"max |A t - x| over all {len(df)} attempts = {np.abs(T_all @ A.T - X_all).max():.1e}")
    out(f"row sums of A: max |A 1| = {np.abs(A @ np.ones(A.shape[1])).max():.0f}; "
        f"rank (numpy.linalg.matrix_rank) = {np.linalg.matrix_rank(A)}")
    out(f"so a delay with any mean m adds m A 1 = 0 to the features: only its spread matters")

    subjects = sorted(df["subject"].unique())
    acc = np.zeros((len(subjects), len(sigmas)))        # non-adaptive: genuine accepted
    pred = np.zeros_like(acc)                           # predicted mean d^2
    obs = np.zeros_like(acc)                            # observed mean d^2
    eer = np.zeros_like(acc)                            # adaptive attacker
    sep = np.zeros_like(acc)                            # separation ratio
    traces = []
    for i, s in enumerate(subjects):
        me = df["subject"] == s
        tr = df.loc[me & (df["r"] <= TRAIN_REPS), cols].to_numpy(float)
        te = df.loc[me & (df["r"] > TRAIN_REPS), cols].to_numpy(float)
        imp_df = df.loc[(~me) & (df["r"] <= PAPER_IMPOSTOR_REPS)]
        im = imp_df[cols].to_numpy(float)
        mu, S = my_mle(tr)
        L = my_cholesky(S)
        T = my_jitter_trace(L, A)
        traces.append(T)
        d2_clean = my_mahalanobis2(te, mu, L).mean()
        deltas = imp_df.groupby("subject")[cols].mean().to_numpy() - mu
        sep0 = np.array([my_separation(S, A, 0.0, dl) for dl in deltas])
        for j, sg in enumerate(sigmas):
            pred[i, j] = d2_clean + sg ** 2 * T
            o, a, e = [], [], []
            for _ in range(JITTER_REPS if sg > 0 else 1):
                te_j = my_jitter(te, A, sg, rng)
                d2 = my_mahalanobis2(te_j, mu, L)                 # non-adaptive
                o.append(d2.mean())
                a.append(1 - my_rate(my_flag(d2, tau)))
                tr_j, im_j = my_jitter(tr, A, sg, rng), my_jitter(im, A, sg, rng)
                mu_j, S_j = my_mle(tr_j)                           # adaptive: refit
                L_j = my_cholesky(S_j)
                e.append(my_eer(my_mahalanobis2(te_j, mu_j, L_j), my_mahalanobis2(im_j, mu_j, L_j)))
            obs[i, j], acc[i, j], eer[i, j] = np.mean(o), np.mean(a), np.mean(e)
            sep[i, j] = np.mean([my_separation(S, A, sg, dl) for dl in deltas] / sep0)

    out(f"\n=== tr(Sigma^-1 A A^T) over the 51 subjects (units 1/s^2) ===")
    out(f"median {np.median(traces):.3e}, min {np.min(traces):.3e}, max {np.max(traces):.3e}")
    k = subjects.index(GENUINE)
    out(f"{GENUINE}: {traces[k]:.3e}, so d^2 grows by {traces[k] * 0.01 ** 2:.1f} at sigma = 10 ms")

    out("\n=== Non-adaptive attacker (clean model, jittered genuine attempts) ===")
    out(f"{'sigma (ms)':>10s} {'pred. mean d^2':>15s} {'obs. mean d^2':>14s} {'max rel. diff':>14s} "
        f"{'accepted (mean)':>16s}")
    for j, sg in enumerate(JITTER_SIGMAS_MS):
        rel = np.max(np.abs(obs[:, j] - pred[:, j]) / pred[:, j])
        out(f"{sg:10d} {np.median(pred[:, j]):15.1f} {np.median(obs[:, j]):14.1f} {rel:14.3f} "
            f"{acc[:, j].mean():16.3f}")
    out("(pred./obs. columns show medians over subjects; max rel. diff is the worst subject, "
        f"{JITTER_REPS} noise draws each)")

    out("\n=== Adaptive attacker (refits on jittered typing) ===")
    out(f"{'sigma (ms)':>10s} {'mean EER':>9s} {'sd':>7s} {'mean separation ratio':>22s}")
    for j, sg in enumerate(JITTER_SIGMAS_MS):
        out(f"{sg:10d} {eer[:, j].mean():9.4f} {eer[:, j].std(ddof=1):7.4f} {sep[:, j].mean():22.3f}")

    def first_sigma(values, cond):
        hit = [sg for sg, v in zip(JITTER_SIGMAS_MS, values) if cond(v)]
        return f"{hit[0]} ms" if hit else f"more than {JITTER_SIGMAS_MS[-1]} ms"

    out("\n=== How much noise hides a typist? ===")
    out(f"non-adaptive: genuine attempts accepted below 50% from sigma = "
        f"{first_sigma(acc.mean(axis=0), lambda v: v < 0.5)}, below 10% from "
        f"{first_sigma(acc.mean(axis=0), lambda v: v < 0.1)}")
    out(f"adaptive: mean EER above 0.25 from sigma = {first_sigma(eer.mean(axis=0), lambda v: v > 0.25)}, "
        f"above 0.40 from {first_sigma(eer.mean(axis=0), lambda v: v > 0.40)}")
    dd_mean = df[g["DD"]].to_numpy().mean()
    out(f"for scale: the mean time between key presses is {1000 * dd_mean:.0f} ms")

    with open(DOC_DIR / "jitter_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sigma_ms", "median_pred_d2", "median_obs_d2", "accepted_mean",
                    "eer_mean", "eer_sd", "separation_ratio_mean"])
        for j, sg in enumerate(JITTER_SIGMAS_MS):
            w.writerow([sg, f"{np.median(pred[:, j]):.3f}", f"{np.median(obs[:, j]):.3f}",
                        f"{acc[:, j].mean():.4f}", f"{eer[:, j].mean():.4f}",
                        f"{eer[:, j].std(ddof=1):.4f}", f"{sep[:, j].mean():.4f}"])

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].loglog(pred[:, 1:].ravel(), obs[:, 1:].ravel(), ".", ms=3, alpha=0.6)
    lim = [pred[:, 1:].min() * 0.8, pred[:, 1:].max() * 1.2]
    ax[0].loglog(lim, lim, "k--", lw=1)
    ax[0].set(xlabel=r"predicted mean $d^2$: clean $+\ \sigma^2\,\mathrm{tr}(\Sigma^{-1}AA^\top)$",
              ylabel=r"observed mean $d^2$", title="Prediction check (51 subjects, all noise levels)")
    ax[1].plot(JITTER_SIGMAS_MS, acc.mean(axis=0), "o-")
    ax[1].set(xlabel=r"noise per key event $\sigma$ (ms)", ylabel="genuine attempts accepted",
              title=rf"Attacker keeps the clean model ($\alpha$ = {ALPHA})", ylim=(0, 1))
    ax[2].plot(JITTER_SIGMAS_MS, eer.mean(axis=0), "o-", label="mean EER")
    ax[2].axhline(0.5, color="k", ls=":", lw=1, label="EER 0.5 = guessing")
    ax2 = ax[2].twinx()
    ax2.plot(JITTER_SIGMAS_MS, sep.mean(axis=0), "s--", color="C1", label="separation ratio")
    ax2.set_ylabel(r"$\Delta^2(\sigma)/\Delta^2(0)$", color="C1")
    ax[2].set(xlabel=r"noise per key event $\sigma$ (ms)", ylabel="equal-error rate",
              title="Attacker refits on noisy typing", ylim=(0, 0.7))
    h1, l1 = ax[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[2].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "final_jitter.png", dpi=150)
    plt.close(fig)

    (DOC_DIR / "jitter_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
