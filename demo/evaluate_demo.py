"""evaluate_demo.py -- How well the live demo's decision rule works, measured on CMU data.

Run from the repository root (needs demo/cmu_shape.js, made by demo/build_demo_data.py):
    python demo/evaluate_demo.py

Mirrors demo/typing_demo.html: log hold times, a per-person covariance shrunk toward the person's
own variances with the pooled CMU correlations, Sigma = (n Sigma_hat + k D R D) / (n + k), a
threshold tau at the 80th percentile of the person's leave-one-out d^2 (alpha = 0.20), capped at
120, and rounds of 3 typings decided by majority. Each run enrolls a few CMU subjects on the first
n typings of one session and tests them on typings 41-50 of the same session (as in a demo, where
people are tested minutes after enrolling); strangers are other CMU subjects. The correlations
used for shrinkage leave out the enrolled subjects.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import SEED                                            # noqa: E402
from load_data import load_data, feature_columns, feature_groups   # noqa: E402
from methods import my_cholesky, my_mahalanobis2                   # noqa: E402

SHRINK_K, TAU_CAP, ALPHA, RUNS = 20, 120.0, 0.20, 10


def features(df):
    g = feature_groups(feature_columns(df))
    out = {}
    for s in sorted(df["subject"].unique()):
        X = df[df["subject"] == s][g["H"] + g["UD"]].to_numpy(float)
        X[:, :len(g["H"])] = np.log(X[:, :len(g["H"])])
        out[s] = X
    return out


def pooled_corr(data, exclude):
    C = np.mean([np.cov(X.T, bias=True) for s, X in data.items() if s not in exclude], axis=0)
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def fit(X, R, k):
    n = len(X)
    mu = X.mean(axis=0)
    S = (X - mu).T @ (X - mu) / n
    if R is not None:
        d = np.sqrt(np.diag(S))
        S = (n * S + k * R * np.outer(d, d)) / (n + k)
    return mu, my_cholesky(S)


def model(X, R, k, cap):
    loo = [my_mahalanobis2(X[i:i + 1], *fit(np.delete(X, i, axis=0), R, k))[0] for i in range(len(X))]
    tau = np.quantile(loo, 1 - ALPHA)
    return (*fit(X, R, k), min(tau, cap) if cap else tau)


def evaluate(data, n, n_people, shrink, rng):
    subs = sorted(data)
    c = dict(named=0, named_n=0, rejected=0, rejected_n=0, accepted=0, accepted_n=0, refused=0, refused_n=0)
    for _ in range(RUNS):
        enrolled = list(rng.choice(subs, n_people, replace=False))
        others = [s for s in subs if s not in enrolled]
        R = pooled_corr(data, enrolled) if shrink else None
        session = {s: int(rng.integers(0, 8)) for s in enrolled}
        M = {s: model(data[s][50 * session[s]:50 * session[s] + n], R, SHRINK_K if shrink else 0,
                      TAU_CAP if shrink else None) for s in enrolled}

        def ratios(x):
            return {s: my_mahalanobis2(x[None], mu, L)[0] / t for s, (mu, L, t) in M.items()}

        def identify(Y):                       # who typed these 3? majority of per-typing matches
            votes = []
            for y in Y:
                r = ratios(y)
                best = min(r, key=r.get)
                votes.append(best if r[best] <= 1 else None)
            top = max(set(votes), key=votes.count)
            return top if top and votes.count(top) >= 2 else None

        def verify(Y, claim):                  # are these 3 typings by `claim`?
            return sum(ratios(y)[claim] <= 1 for y in Y) >= 2

        for s in enrolled:
            test = data[s][50 * session[s] + 40:50 * session[s] + 50]
            for _ in range(6):
                Y = test[rng.choice(10, 3, replace=False)]
                c["named"] += identify(Y) == s; c["named_n"] += 1
                c["accepted"] += verify(Y, s); c["accepted_n"] += 1
                impostor = data[rng.choice(others)][rng.choice(400, 3, replace=False)]
                c["refused"] += not verify(impostor, s); c["refused_n"] += 1
        for s in rng.choice(others, 20, replace=False):
            c["rejected"] += identify(data[s][rng.choice(400, 3, replace=False)]) is None
            c["rejected_n"] += 1
    return {k: c[k] / c[k + "_n"] for k in ("named", "rejected", "accepted", "refused")}


def main():
    data = features(load_data())
    rng = np.random.default_rng(SEED)
    print("Rounds of 3 typings, same-session test, %d runs per row." % RUNS)
    print("IDENTIFY: owner named correctly / strangers rejected.  VERIFY: owner accepted / impostor refused.\n")
    rows = [(23, 4, False), (10, 4, True), (15, 4, True), (15, 15, True), (30, 4, True), (30, 15, True)]
    for n, k, shrink in rows:
        r = evaluate(data, n, k, shrink, rng)
        label = "shrinkage + cap" if shrink else "own covariance only"
        print(f"n = {n:2d} typings, {k:2d} people, {label:20s} IDENTIFY {r['named']:4.0%} / {r['rejected']:4.0%}"
              f"   VERIFY {r['accepted']:4.0%} / {r['refused']:4.0%}")


if __name__ == "__main__":
    main()
