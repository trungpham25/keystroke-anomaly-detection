"""compare_paper.py -- RQ1: our detector against baselines and the published results.

Run from the repository root:
    python src/compare_paper.py

Protocol of Killourhy and Maxion (2009), for each of the 51 subjects in turn:
  train on the genuine subject's repetitions 1-200, score its repetitions
  201-400 (genuine) and the first 5 repetitions of every other subject
  (250 impostor attempts), and compute the equal-error rate (EER).
The detector's score is the mean EER over the 51 subjects (and its std. dev.).

Detectors (all from src/methods.py):
  Mahalanobis      d^2 with the Cholesky factor, 21 features H + UD (raw and log H)
  Euclidean        ||x - mu_hat||, all 31 features (as in the paper)
  Manhattan        sum |x - mu_hat|, all 31 features
  Manhattan scaled sum |x - mu_hat| / a, all 31 features

Also checks two linear-algebra facts used in the report:
  * Mahalanobis on H + DD gives the same d^2 as on H + UD (affine invariance),
  * Mahalanobis on all 31 features with the pseudo-inverse gives the same d^2.

Outputs: docs/compare_paper_log.txt, docs/eer_by_subject.csv,
figures/final_eer_detectors.png, figures/final_roc_s002.png
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (FIG_DIR, DOC_DIR, GENUINE, TRAIN_REPS, PAPER_IMPOSTOR_REPS,
                    PAPER_EER, ALPHA)
from load_data import load_data, feature_columns, feature_groups
from methods import (my_mle, my_cholesky, my_mahalanobis2, my_euclidean, my_manhattan,
                     my_mean_abs_dev, my_scaled_manhattan, my_eer, my_error_rates,
                     my_log_columns, my_threshold, my_flag, my_rate)

LOG = []
Z_95 = 1.959964      # 97.5% standard normal quantile (my_normal_quantile(0.975))


def out(s=""):
    print(s)
    LOG.append(str(s))


def subject_split(df, cols, subject):
    """Paper protocol: (train (200 x p), genuine test (200 x p), impostors (250 x p))."""
    me = df["subject"] == subject
    train = df.loc[me & (df["r"] <= TRAIN_REPS), cols].to_numpy(float)
    test = df.loc[me & (df["r"] > TRAIN_REPS), cols].to_numpy(float)
    imp = df.loc[(~me) & (df["r"] <= PAPER_IMPOSTOR_REPS), cols].to_numpy(float)
    return train, test, imp


def scores(name, train, test, imp, hcols=None):
    """Anomaly scores of the genuine test attempts and the impostor attempts."""
    if name.startswith("Mahalanobis"):
        if name.endswith("(log H)"):
            train, test, imp = (my_log_columns(A, hcols) for A in (train, test, imp))
        mu_hat, S_hat = my_mle(train)
        L = my_cholesky(S_hat)
        return my_mahalanobis2(test, mu_hat, L), my_mahalanobis2(imp, mu_hat, L)
    mu_hat = train.mean(axis=0)
    if name == "Euclidean":
        return my_euclidean(test, mu_hat), my_euclidean(imp, mu_hat)
    if name == "Manhattan":
        return my_manhattan(test, mu_hat), my_manhattan(imp, mu_hat)
    if name == "Manhattan (scaled)":
        a = my_mean_abs_dev(train, mu_hat)
        return my_scaled_manhattan(test, mu_hat, a), my_scaled_manhattan(imp, mu_hat, a)
    raise ValueError(name)


def main():
    FIG_DIR.mkdir(exist_ok=True)
    DOC_DIR.mkdir(exist_ok=True)
    df = load_data().sort_values(["subject", "sessionIndex", "rep"]).reset_index(drop=True)
    df["r"] = (df["sessionIndex"] - 1) * 50 + df["rep"]
    all31 = feature_columns(df.drop(columns="r"))
    g = feature_groups(all31)
    hud = g["H"] + g["UD"]
    hcols = list(range(len(g["H"])))
    subjects = sorted(df["subject"].unique())

    detectors = {                       # name -> feature columns
        "Mahalanobis": hud,
        "Mahalanobis (log H)": hud,
        "Manhattan (scaled)": all31,
        "Manhattan": all31,
        "Euclidean": all31,
    }

    out("=== Protocol (Killourhy and Maxion, 2009) ===")
    out(f"{len(subjects)} subjects; train on repetitions 1-{TRAIN_REPS}, genuine test "
        f"{TRAIN_REPS + 1}-400, impostors = first {PAPER_IMPOSTOR_REPS} repetitions of each "
        f"other subject ({PAPER_IMPOSTOR_REPS * (len(subjects) - 1)} attempts)")

    eers = {name: [] for name in detectors}
    s002_scores = {}
    for s in subjects:
        for name, cols in detectors.items():
            tr, te, im = subject_split(df, cols, s)
            gen, imp = scores(name, tr, te, im, hcols)
            eers[name].append(my_eer(gen, imp))
            if s == GENUINE:
                s002_scores[name] = (gen, imp)

    out("\n=== Mean EER over the 51 subjects (std. dev. across subjects) ===")
    out(f"{'detector':22s} {'ours':>16s} {'published':>16s} {'difference':>11s}")
    for name in detectors:
        e = np.array(eers[name])
        ours = f"{e.mean():.4f} ({e.std(ddof=1):.4f})"
        key = "Mahalanobis" if name.startswith("Mahalanobis") and "log" not in name else name
        if key in PAPER_EER:
            pm, ps = PAPER_EER[key]
            out(f"{name:22s} {ours:>16s} {f'{pm:.4f} ({ps:.4f})':>16s} {e.mean() - pm:+11.4f}")
        else:
            out(f"{name:22s} {ours:>16s} {'(not in paper)':>16s} {'':>11s}")

    # ---- linear-algebra checks on the genuine subject
    # ---- uncertainty: 95% intervals (central limit theorem over the 51 subjects)
    out("\n=== 95% confidence intervals for the mean EER ===")
    out("mean +/- 1.96 s / sqrt(51), where s is the std. dev. of the 51 per-subject EERs")
    for name in detectors:
        e = np.array(eers[name])
        half = Z_95 * e.std(ddof=1) / np.sqrt(e.size)
        out(f"{name:22s} {e.mean():.4f}  [{e.mean() - half:.4f}, {e.mean() + half:.4f}]")
    diff = np.array(eers["Mahalanobis (log H)"]) - np.array(eers["Mahalanobis"])
    half = Z_95 * diff.std(ddof=1) / np.sqrt(diff.size)
    out(f"paired difference, log H minus raw: mean {diff.mean():+.4f}, 95% interval "
        f"[{diff.mean() - half:+.4f}, {diff.mean() + half:+.4f}]; log H is lower for "
        f"{int((diff < 0).sum())} of {diff.size} subjects, equal for {int((diff == 0).sum())}")

    out("\n=== Affine invariance of the Mahalanobis distance (subject " + GENUINE + ") ===")
    hdd = g["H"] + g["DD"]
    tr_a, te_a, im_a = subject_split(df, hud, GENUINE)
    tr_b, te_b, im_b = subject_split(df, hdd, GENUINE)
    m_a, S_a = my_mle(tr_a)
    m_b, S_b = my_mle(tr_b)
    d_a = my_mahalanobis2(np.vstack([te_a, im_a]), m_a, my_cholesky(S_a))
    d_b = my_mahalanobis2(np.vstack([te_b, im_b]), m_b, my_cholesky(S_b))
    out(f"H + UD versus H + DD: max relative difference in d^2 = "
        f"{np.max(np.abs(d_a - d_b) / d_a):.1e}  (the map (H, UD) -> (H, DD) is linear and invertible)")
    tr_c, te_c, im_c = subject_split(df, all31, GENUINE)
    m_c, S_c = my_mle(tr_c)
    D = np.vstack([te_c, im_c]) - m_c
    d_c = np.sum(D @ np.linalg.pinv(S_c, rcond=1e-10) * D, axis=1)      # check only
    out(f"all 31 features with numpy.linalg.pinv versus H + UD: max relative difference = "
        f"{np.max(np.abs(d_a - d_c) / d_a):.1e}")

    # ---- fixed chi-squared threshold versus the EER threshold
    out("\n=== Operating points for the genuine subject (Mahalanobis, raw) ===")
    gen, imp = s002_scores["Mahalanobis"]
    tau = my_threshold(ALPHA, len(hud))
    out(f"chi-squared threshold tau = {tau:.2f} (alpha = {ALPHA}): false-alarm "
        f"{my_rate(my_flag(gen, tau)):.3f}, miss {1 - my_rate(my_flag(imp, tau)):.3f}")
    out(f"EER for {GENUINE} = {my_eer(gen, imp):.4f}")

    # ---- per-subject table
    with open(DOC_DIR / "eer_by_subject.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject"] + list(detectors))
        for i, s in enumerate(subjects):
            w.writerow([s] + [f"{eers[n][i]:.4f}" for n in detectors])

    # ---- figures
    names = list(detectors)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.boxplot([eers[n] for n in names], showfliers=True)
    ax.plot(range(1, len(names) + 1), [np.mean(eers[n]) for n in names], "D", color="C1",
            label="mean EER (ours)")
    for i, n in enumerate(names, 1):
        key = "Mahalanobis" if n == "Mahalanobis" else n
        if key in PAPER_EER:
            ax.plot(i, PAPER_EER[key][0], "x", color="k", ms=10, mew=2,
                    label="published mean EER" if i == 1 else None)
    ax.set_xticks(range(1, len(names) + 1), names, fontsize=8)
    ax.set(ylabel="equal-error rate (51 subjects)", title="EER by detector, Killourhy-Maxion protocol")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "final_eer_detectors.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for n in names:
        gen, imp = s002_scores[n]
        t = np.unique(np.concatenate([gen, imp]))
        fa, mr = my_error_rates(gen, imp, t)
        ax.plot(fa, 1 - mr, label=f"{n} (EER {my_eer(gen, imp):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set(xlabel="false-alarm rate (genuine attempts rejected)",
           ylabel="detection rate (impostor attempts caught)",
           title=f"ROC curves for subject {GENUINE}")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "final_roc_s002.png", dpi=150)
    plt.close(fig)

    (DOC_DIR / "compare_paper_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
