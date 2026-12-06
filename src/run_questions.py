"""run_questions.py -- Experiments for the five assigned report questions (Team 14).

Run from the repository root:
    python src/run_questions.py

Positive class = impostor attempt (the anomaly). Our main detector is the
Mahalanobis distance on 21 features (log hold times + UD), fitted on the
genuine subject's repetitions 1-200, as in the rest of the report.

Q1  model check: Mardia's multivariate kurtosis of the training attempts.
Q2  threshold choice. Labeled split per subject:
      train       genuine repetitions 1-200
      validation  genuine 201-300  + repetitions 1-2 of every other subject (100)
      test        genuine 301-400  + repetitions 3-4 of every other subject (100)
    Precision, recall and F1 against the threshold on validation; six rules
    for picking the threshold, scored on test.
Q3  benchmark protocol (genuine 201-400, first 5 repetitions of every other
    subject): precision-recall curves and average precision at the benchmark
    impostor share and at rare shares (10% and 1%), against ROC.
Q4  the same protocol for five other detectors, including the z-score
    (outlier count) baseline; which impostor attempts each detector catches.
Q5  online updating on a stream of genuine and impostor attempts.

Outputs: docs/questions_log.txt, figures/q2_threshold.png, figures/q3_pr_roc.png,
figures/q4_catch.png, figures/q5_online.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (FIG_DIR, DOC_DIR, GENUINE, TRAIN_REPS, PAPER_IMPOSTOR_REPS, PAPER_EER,
                    Q2_VAL_IMP_REPS, Q2_TEST_IMP_REPS, Q2_VAL_GEN_REPS, LOO_LEVELS,
                    RARE_SHARES, CATCH_FALSE_ALARM, ONLINE_LAMBDA, ONLINE_EVERY,
                    ONLINE_FLAG_LEVEL, ONLINE_GATE_LEVEL)
from load_data import load_data, feature_columns, feature_groups
from methods import (my_mle, my_cholesky, my_mahalanobis2, my_euclidean, my_manhattan,
                     my_mean_abs_dev, my_scaled_manhattan, my_eer, my_log_columns,
                     my_threshold, my_std, my_zscore_count, my_loo_mahalanobis2,
                     my_pr_points, my_average_precision, my_auc, my_ew_update)

LOG = []


def out(s=""):
    print(s)
    LOG.append(str(s))


# --------------------------------------------------------------------- data
def prepare():
    df = load_data().sort_values(["subject", "sessionIndex", "rep"]).reset_index(drop=True)
    df["r"] = (df["sessionIndex"] - 1) * 50 + df["rep"]
    all31 = feature_columns(df.drop(columns="r"))
    g = feature_groups(all31)
    hud = g["H"] + g["UD"]
    return df, all31, hud, list(range(len(g["H"])))


def rows(df, cols, subject, lo, hi, others=False):
    """Repetitions lo..hi of the subject (or of every other subject)."""
    who = (df["subject"] != subject) if others else (df["subject"] == subject)
    return df.loc[who & (df["r"] >= lo) & (df["r"] <= hi), cols].to_numpy(float)


def prf(gen, imp, tau):
    """Precision, recall, F1 and false-alarm rate when flagging d2 > tau."""
    tp, fp = np.sum(imp > tau), np.sum(gen > tau)
    rec = tp / imp.size
    prec = tp / (tp + fp) if tp + fp > 0 else np.nan
    f1 = 2 * prec * rec / (prec + rec) if tp > 0 else 0.0
    return prec, rec, f1, fp / gen.size


# --------------------------------------------------------------------- detectors
def fit_score(name, train, tests, hcols):
    """Fit one detector on the training attempts and score each matrix in tests."""
    if name.startswith("Mahalanobis"):
        if "log" in name:
            train = my_log_columns(train, hcols)
            tests = [my_log_columns(T, hcols) for T in tests]
        mu, S = my_mle(train)
        L = my_cholesky(S)
        return [my_mahalanobis2(T, mu, L) for T in tests]
    mu = train.mean(axis=0)
    if name == "z-score (outlier count)":
        s = my_std(train, mu)
        return [my_zscore_count(T, mu, s) for T in tests]
    if name == "Manhattan (scaled)":
        a = my_mean_abs_dev(train, mu)
        return [my_scaled_manhattan(T, mu, a) for T in tests]
    if name == "Manhattan":
        return [my_manhattan(T, mu) for T in tests]
    if name == "Euclidean":
        return [my_euclidean(T, mu) for T in tests]
    raise ValueError(name)


# --------------------------------------------------------------------- Q1
def q1(df, hud, hcols, subjects):
    out("=" * 70 + "\nQ1  Is the multivariate normal a reasonable model?\n" + "=" * 70)
    p, n = len(hud), TRAIN_REPS
    expect, se = p * (p + 2), np.sqrt(8 * p * (p + 2) / n)
    for label, logit in (("raw", False), ("log H", True)):
        b2 = []
        for s in subjects:
            X = rows(df, hud, s, 1, TRAIN_REPS)
            if logit:
                X = my_log_columns(X, hcols)
            mu, S = my_mle(X)
            D2 = my_mahalanobis2(X, mu, my_cholesky(S))
            b2.append(np.mean(D2 ** 2))           # Mardia's multivariate kurtosis
        b2 = np.array(b2)
        z = (b2 - expect) / se
        out(f"Mardia kurtosis b2 ({label}): median {np.median(b2):.0f} (normal: {expect}), "
            f"median z = {np.median(z):.1f}, z > 1.96 for {int(np.sum(z > 1.96))} of {b2.size} subjects")


# --------------------------------------------------------------------- Q2
def q2(df, hud, hcols, subjects):
    out("\n" + "=" * 70 + "\nQ2  Choosing the threshold (labeled validation set)\n" + "=" * 70)
    p = len(hud)
    v_lo, v_hi = TRAIN_REPS + 1, TRAIN_REPS + Q2_VAL_GEN_REPS
    out(f"train genuine 1-{TRAIN_REPS}; validation genuine {v_lo}-{v_hi} + impostor reps "
        f"{Q2_VAL_IMP_REPS[0]}-{Q2_VAL_IMP_REPS[1]} of each other subject; test genuine "
        f"{v_hi + 1}-400 + impostor reps {Q2_TEST_IMP_REPS[0]}-{Q2_TEST_IMP_REPS[1]}")

    # check of the leave-one-out formula against refitting n times (subject GENUINE)
    X = my_log_columns(rows(df, hud, GENUINE, 1, TRAIN_REPS), hcols)
    fast = my_loo_mahalanobis2(X)
    slow = np.empty(X.shape[0])
    for i in range(X.shape[0]):
        keep = np.arange(X.shape[0]) != i
        mu, S = my_mle(X[keep])
        slow[i] = my_mahalanobis2(X[i:i + 1], mu, my_cholesky(S))[0]
    out(f"leave-one-out formula n D2/(n-1-D2) vs refitting {X.shape[0]} times ({GENUINE}): "
        f"max relative difference {np.max(np.abs(fast - slow) / slow):.1e}")

    grid = np.logspace(np.log10(5), np.log10(5000), 400)
    curves = {k: [] for k in ("P", "R", "F1", "FA")}
    rules = {
        f"chi-squared, alpha = 0.01 (tau = {my_threshold(0.01, p):.1f})": [],
        f"chi-squared, alpha = 0.05 (tau = {my_threshold(0.05, p):.1f})": [],
        **{f"{int(100 * (1 - a))}th percentile of leave-one-out training d2": [] for a in LOO_LEVELS},
        "one tau for everyone, best F1 on validation": [],
        "per-subject tau, best F1 on validation": [],
    }
    val_sets, test_sets, loo_taus, f1_taus = [], [], {a: [] for a in LOO_LEVELS}, []
    for s in subjects:
        tr = rows(df, hud, s, 1, TRAIN_REPS)
        vg, tg = rows(df, hud, s, v_lo, v_hi), rows(df, hud, s, v_hi + 1, 400)
        vi = rows(df, hud, s, *Q2_VAL_IMP_REPS, others=True)
        ti = rows(df, hud, s, *Q2_TEST_IMP_REPS, others=True)
        vg, vi, tg, ti = fit_score("Mahalanobis (log H)", tr, [vg, vi, tg, ti], hcols)
        val_sets.append((vg, vi))
        test_sets.append((tg, ti))
        m = np.array([prf(vg, vi, t) for t in grid])
        for k, j in (("P", 0), ("R", 1), ("F1", 2), ("FA", 3)):
            curves[k].append(m[:, j])
        loo = my_loo_mahalanobis2(my_log_columns(tr, hcols))
        for a in LOO_LEVELS:
            loo_taus[a].append(np.quantile(loo, 1 - a))
        f1_taus.append(grid[np.nanargmax(m[:, 2])])
    meanF1 = np.nanmean(np.array(curves["F1"]), axis=0)
    tau_all = grid[np.argmax(meanF1)]

    names = list(rules)
    for k, ((tg, ti), s) in enumerate(zip(test_sets, subjects)):
        taus = [my_threshold(0.01, p), my_threshold(0.05, p)] + \
               [loo_taus[a][k] for a in LOO_LEVELS] + [tau_all, f1_taus[k]]
        for name, t in zip(names, taus):
            rules[name].append(prf(tg, ti, t))
    out(f"\nmedian leave-one-out thresholds: " + ", ".join(
        f"{int(100 * (1 - a))}th = {np.median(loo_taus[a]):.1f}" for a in LOO_LEVELS))
    out(f"one tau for everyone (best mean F1 on validation): tau = {tau_all:.1f}; "
        f"per-subject best-F1 tau: median {np.median(f1_taus):.1f}")
    out("\nTest set, mean over 51 subjects (impostor share 0.5):")
    out(f"{'threshold rule':58s} {'false alarm':>11s} {'precision':>9s} {'recall':>7s} {'F1':>6s}")
    q2_table = {}
    for name in names:
        r = np.array(rules[name], dtype=float)
        pm, rm, fm, fam = np.nanmean(r[:, 0]), r[:, 1].mean(), r[:, 2].mean(), r[:, 3].mean()
        q2_table[name] = (fam, pm, rm, fm)
        out(f"{name:58s} {fam:11.3f} {pm:9.3f} {rm:7.3f} {fm:6.3f}")

    # figure: P, R, F1 against tau on validation
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, lab, st in (("P", "precision", "-"), ("R", "recall (impostors caught)", "-"),
                       ("F1", "F1", "-"), ("FA", "false-alarm rate", "--")):
        ax.plot(grid, np.nanmean(np.array(curves[k]), axis=0), st, label=lab)
    ax.axvline(my_threshold(0.01, p), color="k", ls=":", lw=1)
    ax.text(my_threshold(0.01, p) * 1.04, 0.03, r"$\chi^2_{21,0.99}$", fontsize=8)
    ax.axvline(np.median(loo_taus[min(LOO_LEVELS)]), color="gray", ls="-.", lw=1)
    ax.text(np.median(loo_taus[min(LOO_LEVELS)]) * 1.04, 0.12, "LOO 99th\npercentile", fontsize=8)
    ax.axvline(tau_all, color="C2", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set(xlabel=r"threshold $\tau$ on $d^2$ (dimensionless, log scale)", ylabel="rate (0 to 1)",
           title="Validation set, mean over 51 subjects", ylim=(0, 1.02))
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "q2_threshold.png", dpi=150)
    plt.close(fig)
    return q2_table


# --------------------------------------------------------------------- Q3 and Q4
DETECTORS = {                      # name -> feature set
    "Mahalanobis (log H)": "hud",
    "Mahalanobis": "hud",
    "z-score (outlier count)": "all31",
    "Manhattan (scaled)": "all31",
    "Manhattan": "all31",
    "Euclidean": "all31",
}
PAPER_EXTRA = {"z-score (outlier count)": (0.1022, 0.0767)}     # Killourhy and Maxion (2009)


def interp_precision(prec, rec, grid):
    """Interpolated precision: max precision at recall >= r, for each r in grid."""
    best = np.maximum.accumulate(prec[::-1])[::-1]       # max over larger recalls
    idx = np.searchsorted(rec, grid, side="left")        # rec is non-decreasing
    idx = np.minimum(idx, rec.size - 1)
    return best[idx]


def q3_q4(df, all31, hud, hcols, subjects):
    out("\n" + "=" * 70 + "\nQ3 and Q4  Benchmark protocol: PR curves, AP, ROC, baselines\n" + "=" * 70)
    cols = {"hud": hud, "all31": all31}
    pi_bench = PAPER_IMPOSTOR_REPS * (len(subjects) - 1) / (
        PAPER_IMPOSTOR_REPS * (len(subjects) - 1) + 400 - TRAIN_REPS)
    shares = [pi_bench] + list(RARE_SHARES)
    res = {n: {"eer": [], "auc": [], **{f"ap{k}": [] for k in range(len(shares))}} for n in DETECTORS}
    sc = {n: [] for n in DETECTORS}
    rgrid = np.linspace(0, 1, 201)
    fgrid = np.linspace(0, 1, 201)
    prc = {k: [] for k in range(len(shares))}
    roc = []
    for s in subjects:
        for name, cset in DETECTORS.items():
            c = cols[cset]
            tr = rows(df, c, s, 1, TRAIN_REPS)
            te = rows(df, c, s, TRAIN_REPS + 1, 400)
            im = rows(df, c, s, 1, PAPER_IMPOSTOR_REPS, others=True)
            gen, imp = fit_score(name, tr, [te, im], hcols)
            sc[name].append((gen, imp))
            res[name]["eer"].append(my_eer(gen, imp))
            res[name]["auc"].append(my_auc(gen, imp))
            for k, pi in enumerate(shares):
                res[name][f"ap{k}"].append(my_average_precision(gen, imp, pi))
            if name == "Mahalanobis (log H)":
                for k, pi in enumerate(shares):
                    _, pr, rc, _ = my_pr_points(gen, imp, pi)
                    prc[k].append(interp_precision(pr, rc, rgrid))
                _, _, tpr, fpr = my_pr_points(gen, imp)
                roc.append(np.interp(fgrid, fpr, tpr))

    # library check of AP and AUC (scikit-learn is used only here, as a check)
    from sklearn.metrics import average_precision_score, roc_auc_score
    gi = SUBJ_INDEX[GENUINE]
    gen, imp = sc["Mahalanobis (log H)"][gi]
    y = np.r_[np.zeros(gen.size), np.ones(imp.size)]
    s_ = np.r_[gen, imp]
    diffs = [abs(my_auc(gen, imp) - roc_auc_score(y, s_))]
    for pi in shares:
        w = np.r_[np.full(gen.size, (1 - pi) / gen.size), np.full(imp.size, pi / imp.size)]
        diffs.append(abs(my_average_precision(gen, imp, pi) - average_precision_score(y, s_, sample_weight=w)))
    out(f"check against scikit-learn ({GENUINE}): AUC and AP at {len(shares)} impostor shares, "
        f"max absolute difference {max(diffs):.1e}")

    out(f"\nImpostor share in the benchmark test set: {pi_bench:.3f} (250 impostor, 200 genuine)")
    head = "  ".join(f"AP@{pi:.2f}" for pi in shares)
    out(f"{'detector':24s} {'EER':>7s} {'published':>9s} {'AUC':>6s}  {head}")
    table = {}
    for name in DETECTORS:
        r = res[name]
        pub = PAPER_EER.get(name, PAPER_EXTRA.get(name, (None,)))[0]
        aps = [np.mean(r[f"ap{k}"]) for k in range(len(shares))]
        table[name] = (np.mean(r["eer"]), pub, np.mean(r["auc"]), aps)
        pubs = f"{pub:.4f}" if pub is not None else "-"
        out(f"{name:24s} {np.mean(r['eer']):7.4f} {pubs:>9s} {np.mean(r['auc']):6.3f}  " +
            "  ".join(f"{a:7.3f}" for a in aps))

    for name in DETECTORS:
        e = np.array(res[name]["eer"])
        half = 1.959964 * e.std(ddof=1) / np.sqrt(e.size)
        out(f"{name:24s} EER {e.mean():.4f} (s.d. {e.std(ddof=1):.4f}), 95% interval "
            f"[{e.mean() - half:.4f}, {e.mean() + half:.4f}]")

    # accuracy at the EER threshold versus the trivial "everyone is genuine" rule
    e = np.mean(res["Mahalanobis (log H)"]["eer"])
    for pi in RARE_SHARES:
        out(f"impostor share {pi}: accuracy at the EER point = {1 - e:.3f}; "
            f"accept-everyone accuracy = {1 - pi:.3f}")
    gen, imp = sc["Mahalanobis (log H)"][gi]
    for pi in RARE_SHARES:
        _, pr, rc, fp = my_pr_points(gen, imp, pi)
        k = int(np.argmax(rc >= 0.9))
        out(f"{GENUINE}, share {pi}: at recall {rc[k]:.2f} the false-alarm rate is {fp[k]:.3f} "
            f"and precision is {pr[k]:.3f}")
    for k, pi in enumerate(shares):
        P = np.array(prc[k])
        out(f"mean interpolated precision at recall 0.9, share {pi:.3f}: {P[:, 180].mean():.3f}")

    # Q3 figure
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for k, pi in enumerate(shares):
        lab = f"impostor share {pi:.2f} (AP {np.mean(res['Mahalanobis (log H)'][f'ap{k}']):.3f})"
        axs[0].plot(rgrid, np.mean(prc[k], axis=0), label=lab)
    axs[0].set(xlabel="recall (share of impostor attempts caught)",
               ylabel="precision (share of alarms that are impostors)",
               title="Precision-recall, mean over 51 subjects", ylim=(0, 1.02))
    axs[0].legend(fontsize=8, loc="lower left")
    axs[1].plot(fgrid, np.mean(roc, axis=0),
                label=f"all impostor shares (AUC {np.mean(res['Mahalanobis (log H)']['auc']):.3f})")
    axs[1].plot([0, 1], [0, 1], "k:", lw=0.8)
    axs[1].set(xlabel="false-alarm rate (genuine attempts flagged)",
               ylabel="recall (impostor attempts caught)", title="ROC, mean over 51 subjects")
    axs[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "q3_pr_roc.png", dpi=150)
    plt.close(fig)

    q4_catch(df, hud, hcols, subjects, sc)
    return table, shares


def q4_catch(df, hud, hcols, subjects, sc):
    """Which impostor attempts does each detector catch at the same false-alarm rate?"""
    A, B = "Mahalanobis (log H)", "Manhattan (scaled)"
    out(f"\nQ4: {A} against {B}, both at false-alarm rate {CATCH_FALSE_ALARM} "
        f"(threshold = {int(100 * (1 - CATCH_FALSE_ALARM))}th percentile of each detector's genuine test scores)")
    groups = {"both": [], "only Mahalanobis": [], "only scaled Manhattan": [], "neither": []}
    feats = {k: [] for k in groups}           # (ratio d2 / diagonal d2, mean signed UD z)
    pair_missed = 0
    for k, s in enumerate(subjects):
        ga, ia = sc[A][k]
        gb, ib = sc[B][k]
        ca = ia > np.quantile(ga, 1 - CATCH_FALSE_ALARM)
        cb = ib > np.quantile(gb, 1 - CATCH_FALSE_ALARM)
        # geometry of each impostor attempt in the log-H feature space of this subject
        tr = my_log_columns(rows(df, hud, s, 1, TRAIN_REPS), hcols)
        im = my_log_columns(rows(df, hud, s, 1, PAPER_IMPOSTOR_REPS, others=True), hcols)
        mu, S = my_mle(tr)
        z = (im - mu) / np.sqrt(np.diag(S))
        diag = np.sum(z ** 2, axis=1)
        ratio = ia / diag
        udz = z[:, len(hcols):].mean(axis=1)
        maxz = np.max(np.abs(z), axis=1)
        n2 = np.sum(np.abs(z) > 2, axis=1)
        for name, mask in (("both", ca & cb), ("only Mahalanobis", ca & ~cb),
                           ("only scaled Manhattan", ~ca & cb), ("neither", ~ca & ~cb)):
            groups[name].append(int(mask.sum()))
            feats[name].append(np.c_[ratio[mask], udz[mask], maxz[mask], n2[mask]])
        missed = ~ca & ~cb
        pair_missed += int(np.sum(missed.reshape(-1, PAPER_IMPOSTOR_REPS).sum(axis=1) >= 4))
    total = sum(sum(v) for v in groups.values())
    out(f"{'group':24s} {'attempts':>8s} {'share':>6s} {'median d2/diag':>14s} "
        f"{'median UD z':>11s} {'median max|z|':>13s} {'mean #|z|>2':>11s}")
    stats = {}
    for name in groups:
        F = np.vstack(feats[name])
        n = sum(groups[name])
        stats[name] = (n, n / total, np.median(F[:, 0]), np.median(F[:, 1]), np.median(F[:, 2]),
                       F[:, 3].mean())
        out(f"{name:24s} {n:8d} {n / total:6.3f} {stats[name][2]:14.2f} {stats[name][3]:11.2f} "
            f"{stats[name][4]:13.2f} {stats[name][5]:11.1f}")
    out(f"(impostor, genuine) pairs where both detectors miss at least 4 of the 5 attempts: "
        f"{pair_missed} of {len(subjects) * (len(subjects) - 1)}")
    out("d2/diag = Mahalanobis d2 divided by the same distance with the correlations set to 0;"
        " UD z = mean standardized UD time (positive = slower than the genuine typist)")

    # detection rate of every detector at the same false-alarm rate
    rates = {}
    for name in DETECTORS:
        det, fal = [], []
        for k in range(len(subjects)):
            g_, i_ = sc[name][k]
            t = np.quantile(g_, 1 - CATCH_FALSE_ALARM)
            det.append(np.mean(i_ > t))
            fal.append(np.mean(g_ > t))
        rates[name] = (np.mean(det), np.mean(fal))
        out(f"{name:24s} detection {np.mean(det):.3f} at false-alarm rate {np.mean(fal):.3f}")

    fig, axs = plt.subplots(1, 3, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    names = list(DETECTORS)
    axs[0].barh(range(len(names)), [rates[n][0] for n in names], color="C0")
    for k, n in enumerate(names):
        axs[0].text(rates[n][0] + 0.01, k, f"{rates[n][0]:.2f}", va="center", fontsize=8)
    axs[0].set_yticks(range(len(names)), names, fontsize=8)
    axs[0].invert_yaxis()
    axs[0].set(xlim=(0, 1), xlabel="impostor attempts caught (0 to 1)",
               title=f"(a) Detection at false-alarm rate {CATCH_FALSE_ALARM}")
    order = ["both", "only Mahalanobis", "only scaled Manhattan", "neither"]
    short = ["both", "only\nMahal.", "only\nsc. Manh.", "neither"]
    for ax, col, lab, ttl in ((axs[1], 2, "largest |z| of the attempt (log scale)", "(b) Most unusual timing"),
                              (axs[2], 0, r"$d^2$ / same distance without correlations", "(c) Effect of correlations")):
        ax.boxplot([np.vstack(feats[g])[:, col] for g in order], showfliers=False)
        ax.set_xticks(range(1, 5), short, fontsize=8)
        ax.set(ylabel=lab, title=ttl)
    axs[1].set_yscale("log")
    axs[2].axhline(1, color="k", lw=0.6, ls=":")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "q4_catch.png", dpi=150)
    plt.close(fig)
    return stats


# --------------------------------------------------------------------- Q5
def q5(df, hud, hcols, subjects):
    out("\n" + "=" * 70 + "\nQ5  Updating the model online without absorbing impostors\n" + "=" * 70)
    out(f"stream per subject: genuine reps {TRAIN_REPS + 1}-400 in order, with one attempt of a single "
        f"persistent impostor (the next subject, its reps 1-50) after every {ONLINE_EVERY} genuine attempts;"
        f" lambda = {ONLINE_LAMBDA}")
    strategies = ("frozen", "update with everything", "update if confidently normal",
                  "same, corrected for the gate", "update with genuine only")
    fa = {k: np.zeros((len(subjects), 4)) for k in strategies}       # per test session 5-8
    det = {k: np.zeros((len(subjects), 2)) for k in strategies}      # first / second 25 impostor attempts
    kappas = []
    for i, s in enumerate(subjects):
        tr = my_log_columns(rows(df, hud, s, 1, TRAIN_REPS), hcols)
        gen = my_log_columns(rows(df, hud, s, TRAIN_REPS + 1, 400), hcols)
        other = subjects[(i + 1) % len(subjects)]
        imp = my_log_columns(rows(df, hud, other, 1, 50), hcols)
        loo = my_loo_mahalanobis2(tr)
        tau = np.quantile(loo, 1 - ONLINE_FLAG_LEVEL)
        gate = np.quantile(loo, ONLINE_GATE_LEVEL)
        # attempts below the gate are less spread out than all attempts; for any elliptical
        # distribution the shrinkage is a scalar, estimated on the training set as
        # mean(D^2) / mean(D^2 | below gate) = p / mean(D^2 | below gate)   (mean(D^2) = p exactly)
        mu0, S0 = my_mle(tr)
        D2 = my_mahalanobis2(tr, mu0, my_cholesky(S0))
        kappa = tr.shape[1] / D2[loo <= gate].mean()
        kappas.append(kappa)
        stream, labels = [], []
        gi = ii = 0
        while gi < gen.shape[0]:
            stream.append(gen[gi]); labels.append(0); gi += 1
            if gi % ONLINE_EVERY == 0 and ii < imp.shape[0]:
                stream.append(imp[ii]); labels.append(1); ii += 1
        for strat in strategies:
            mu, S = mu0.copy(), S0.copy()
            L = my_cholesky(S)
            gflags, iflags = [], []
            for x, lab in zip(stream, labels):
                d2 = my_mahalanobis2(x[None, :], mu, L)[0]
                (iflags if lab else gflags).append(d2 > tau)
                upd = (strat == "update with everything" or
                       (strat in ("update if confidently normal", "same, corrected for the gate")
                        and d2 <= gate) or
                       (strat == "update with genuine only" and lab == 0))
                if upd:
                    if strat == "same, corrected for the gate":
                        x = mu + np.sqrt(kappa) * (x - mu)      # scales d d^T by kappa
                    mu, S = my_ew_update(mu, S, x, ONLINE_LAMBDA)
                    L = my_cholesky(S)
            fa[strat][i] = np.array(gflags, float).reshape(4, 50).mean(axis=1)
            det[strat][i] = np.array(iflags, float).reshape(2, 25).mean(axis=1)
    out(f"flag if d2 > {int(100 * (1 - ONLINE_FLAG_LEVEL))}th percentile of leave-one-out training d2; "
        f"'confidently normal' = d2 below the {int(100 * ONLINE_GATE_LEVEL)}th percentile")
    out(f"gate correction kappa: median {np.median(kappas):.2f} over subjects")
    out(f"{'strategy':30s} {'FA s5':>6s} {'FA s6':>6s} {'FA s7':>6s} {'FA s8':>6s} {'FA all':>6s} "
        f"{'det 1-25':>8s} {'det 26-50':>9s}")
    table = {}
    for k in strategies:
        f, d = fa[k].mean(axis=0), det[k].mean(axis=0)
        table[k] = (f, f.mean(), d)
        out(f"{k:30s} " + " ".join(f"{v:6.3f}" for v in f) + f" {f.mean():6.3f} {d[0]:8.3f} {d[1]:9.3f}")
    gi = SUBJ_INDEX[GENUINE]
    out(f"{GENUINE} alone, false-alarm rate in sessions 5-8:")
    for k in strategies:
        out(f"  {k:30s} " + " ".join(f"{v:.2f}" for v in fa[k][gi]))

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    xs = np.arange(5, 9)
    for k, st in zip(strategies, ("o-", "s-", "^-", "v-", "d--")):
        axs[0].plot(xs, fa[k].mean(axis=0), st, label=k)
        axs[1].plot([1, 2], det[k].mean(axis=0), st, label=k)
    axs[0].set(xlabel="test session", ylabel="false-alarm rate (genuine flagged)",
               title="Genuine attempts, mean over 51 subjects", xticks=xs)
    axs[1].set(xlabel="impostor attempts in the stream", ylabel="detection rate (impostor flagged)",
               title="Persistent impostor, mean over 51 subjects", xticks=[1, 2],
               xticklabels=["attempts 1-25", "attempts 26-50"], ylim=(0, 1.02))
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "q5_online.png", dpi=150)
    plt.close(fig)
    return table


SUBJ_INDEX = {}


def main():
    FIG_DIR.mkdir(exist_ok=True)
    DOC_DIR.mkdir(exist_ok=True)
    df, all31, hud, hcols = prepare()
    subjects = sorted(df["subject"].unique())
    SUBJ_INDEX.update({s: k for k, s in enumerate(subjects)})
    q1(df, hud, hcols, subjects)
    q2(df, hud, hcols, subjects)
    q3_q4(df, all31, hud, hcols, subjects)
    q5(df, hud, hcols, subjects)
    (DOC_DIR / "questions_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
