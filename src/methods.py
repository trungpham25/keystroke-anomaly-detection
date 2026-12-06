"""methods.py -- From-scratch implementation of the Mahalanobis anomaly detector.

Every function implements one numbered step of the algorithm in the final report
(Section 4.4, Algorithm 1; equation numbers below refer to that report) and uses
NumPy arrays and matrix products only. numpy.linalg, SciPy and scikit-learn are NOT used here; they are only
used in the check scripts to verify these functions.

Symbols follow the report: X is n x p (one row per attempt), mu_hat and
Sigma_hat are the MLEs, L is the Cholesky factor (Sigma_hat = L L^T),
d2 is the squared Mahalanobis distance and tau the chi-squared threshold.

The functions that only use +, -, *, / (my_mean, my_center, my_covariance,
my_mle, my_inverse) also work on arrays of fractions.Fraction, so the small
example can be computed exactly.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Steps 1-3: maximum-likelihood estimates (Eq. 2, Theorem 1)
# ---------------------------------------------------------------------------

def my_mean(X):
    """Step 1:  mu_hat = (1/n) X^T 1

    X: (n, p) data (floats or Fractions). Returns mu_hat: (p,).
    """
    n = X.shape[0]
    ones = np.ones(n, dtype=X.dtype) if X.dtype == object else np.ones(n)
    return (X.T @ ones) / n


def my_center(X, mu_hat):
    """Step 2:  X_c = X - 1 mu_hat^T

    X: (n, p), mu_hat: (p,). Returns X_c: (n, p).
    """
    return X - mu_hat[None, :]


def my_covariance(Xc):
    """Step 3:  Sigma_hat = (1/n) X_c^T X_c      (divisor n: the MLE)

    Xc: (n, p) centred data. Returns Sigma_hat: (p, p), symmetric.
    """
    n = Xc.shape[0]
    return (Xc.T @ Xc) / n


def my_mle(X):
    """Steps 1-3 together:  (mu_hat, Sigma_hat)

    X: (n, p). Returns (mu_hat (p,), Sigma_hat (p, p)).
    """
    mu_hat = my_mean(X)
    return mu_hat, my_covariance(my_center(X, mu_hat))


# ---------------------------------------------------------------------------
# Step 4: Cholesky factorization  Sigma_hat = L L^T  (Eq. 4; checks assumption A3)
# ---------------------------------------------------------------------------

def my_cholesky(S, tol=1e-12):
    """L_jj = sqrt( S_jj - sum_{k<j} L_jk^2 )
    L_ij = ( S_ij - sum_{k<j} L_ik L_jk ) / L_jj      for i > j
    If some S_jj - sum_{k<j} L_jk^2 <= 0 (up to rounding), S is not positive
    definite and no Cholesky factor exists.

    S: (p, p) symmetric. Returns L: (p, p) lower triangular with L L^T = S.
    Raises ValueError if S is not positive definite.
    """
    S = np.asarray(S, dtype=float)
    p = S.shape[0]
    L = np.zeros((p, p))
    scale = np.max(np.diag(S))
    for j in range(p):
        pivot = S[j, j] - L[j, :j] @ L[j, :j]
        if pivot <= tol * scale:
            raise ValueError(
                f"matrix is not positive definite: pivot {j + 1} is {pivot:.3e}")
        L[j, j] = np.sqrt(pivot)
        L[j + 1:, j] = (S[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L


# ---------------------------------------------------------------------------
# Step 5: triangular solves
# ---------------------------------------------------------------------------

def my_forward_sub(L, B):
    """Forward substitution, solves L Z = B for lower-triangular L:
      Z_i = ( B_i - sum_{k<i} L_ik Z_k ) / L_ii

    L: (p, p) lower triangular, B: (p,) or (p, m). Returns Z with the shape of B.
    """
    B = np.asarray(B, dtype=float)
    Z = np.zeros_like(B)
    for i in range(L.shape[0]):
        Z[i] = (B[i] - L[i, :i] @ Z[:i]) / L[i, i]
    return Z


def my_back_sub(U, B):
    """Back substitution, solves U Z = B for upper-triangular U:
      Z_i = ( B_i - sum_{k>i} U_ik Z_k ) / U_ii

    U: (p, p) upper triangular, B: (p,) or (p, m). Returns Z with the shape of B.
    """
    B = np.asarray(B, dtype=float)
    Z = np.zeros_like(B)
    for i in range(U.shape[0] - 1, -1, -1):
        Z[i] = (B[i] - U[i, i + 1:] @ Z[i + 1:]) / U[i, i]
    return Z


# ---------------------------------------------------------------------------
# Step 6: squared Mahalanobis distance (Eq. 1 and 4, Theorem 2, Proposition 2)
# ---------------------------------------------------------------------------

def my_mahalanobis2(Y, mu_hat, L):
    """z_j = L^{-1}(y_j - mu_hat)  (forward substitution),   d2_j = z_j^T z_j
    Since Sigma_hat^{-1} = L^{-T} L^{-1}, this equals (y - mu)^T Sigma^{-1} (y - mu).

    Y: (m, p) attempts, mu_hat: (p,), L: (p, p) Cholesky factor.
    Returns d2: (m,).
    """
    D = np.atleast_2d(np.asarray(Y, dtype=float)) - mu_hat[None, :]
    Z = my_forward_sub(L, D.T)          # p x m, column j is z_j
    return np.sum(Z ** 2, axis=0)


# ---------------------------------------------------------------------------
# Matrix inverse from scratch (Iteration 3, Question 2)
# ---------------------------------------------------------------------------

def my_inverse(A, verbose=False):
    """Gauss-Jordan elimination with partial pivoting on [A | I] -> [I | A^{-1}].
    Works on floats and on fractions.Fraction (exact). With verbose=True the
    augmented matrix is printed after every row operation (small example).

    A: (p, p), floats or Fractions. Returns A^{-1}: (p, p), same type.
    Raises ValueError if A is singular.
    """
    A = np.array(A)
    exact = A.dtype == object
    p = A.shape[0]
    if exact:
        I = np.array([[type(A[0, 0])(int(i == j)) for j in range(p)] for i in range(p)],
                     dtype=object)
        M = np.concatenate([A, I], axis=1)
    else:
        M = np.concatenate([A.astype(float), np.eye(p)], axis=1)

    def show(msg):
        if verbose:
            print(msg)
            for row in M:
                print("   [" + "  ".join(f"{str(v):>6}" for v in row[:p]) + "  |  "
                      + "  ".join(f"{str(v):>6}" for v in row[p:]) + "]")

    show("start: [A | I]")
    for c in range(p):
        r = c + int(np.argmax([abs(M[i, c]) for i in range(c, p)]))
        if M[r, c] == 0:
            raise ValueError("matrix is singular")
        if r != c:
            M[[c, r]] = M[[r, c]]
            show(f"swap rows {c + 1} and {r + 1}")
        M[c] = M[c] / M[c, c]
        show(f"divide row {c + 1} by its pivot")
        for i in range(p):
            if i != c and M[i, c] != 0:
                f = M[i, c]
                M[i] = M[i] - f * M[c]
                show(f"row {i + 1} <- row {i + 1} - ({f}) x row {c + 1}")
    return M[:, p:]


def my_cholesky_inverse(L):
    """Inverse from the Cholesky factor:  Sigma^{-1} = L^{-T} L^{-1}

    L: (p, p) Cholesky factor of Sigma. Returns Sigma^{-1}: (p, p).
    """
    Linv = my_forward_sub(L, np.eye(L.shape[0]))
    return Linv.T @ Linv


# ---------------------------------------------------------------------------
# Step 7: chi-squared threshold  tau = F_p^{-1}(1 - alpha)  (Eq. 3, Theorems 3-4)
# ---------------------------------------------------------------------------

def my_log_gamma_half(s):
    """log Gamma(s) for s a positive multiple of 1/2, from Gamma(1) = 1,
    Gamma(1/2) = sqrt(pi) and Gamma(s) = (s - 1) Gamma(s - 1).

    s: positive multiple of 1/2. Returns log Gamma(s) as a float.
    """
    k = int(round(2 * s))
    if k <= 0 or abs(2 * s - k) > 1e-12:
        raise ValueError("s must be a positive multiple of 1/2")
    out = 0.0 if k % 2 == 0 else 0.5 * np.log(np.pi)
    t = 1.0 if k % 2 == 0 else 0.5
    while t < s - 1e-12:
        out += np.log(t)
        t += 1.0
    return out


def my_chi2_cdf(x, p):
    """Chi-squared CDF with p degrees of freedom:
      F_p(x) = P(p/2, x/2),  P(s, y) = y^s e^{-y} sum_{k>=0} y^k / Gamma(s + k + 1)
    (series for the regularized lower incomplete gamma function).

    x: scalar or array, p: degrees of freedom. Returns F_p(x), same shape as x
    (1-d).
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    s = p / 2.0
    y = np.maximum(x / 2.0, 0.0)
    out = np.zeros_like(y)
    pos = y > 0
    yp = y[pos]
    log_term = s * np.log(yp) - yp - my_log_gamma_half(s + 1.0)
    term = np.exp(log_term)
    total = term.copy()
    k = 1
    while k < 100000:
        term = term * yp / (s + k)
        total += term
        if np.all(term <= 1e-17 * np.maximum(total, 1e-300)) and np.all(yp < s + k):
            break
        k += 1
    vals = np.minimum(total, 1.0)
    vals[(log_term < -700) & (yp > s)] = 1.0     # far right tail underflows
    out[pos] = vals
    return out


def my_chi2_quantile(q, p, iters=200):
    """Quantile F_p^{-1}(q) by bisection on the CDF (F_p is continuous and increasing).

    q: scalar or array of probabilities in (0, 1), p: degrees of freedom.
    Returns F_p^{-1}(q), 1-d array.
    """
    q = np.atleast_1d(np.asarray(q, dtype=float))
    lo = np.zeros_like(q)
    hi = np.full_like(q, p + 10.0 * np.sqrt(2.0 * p) + 10.0)
    while np.any(my_chi2_cdf(hi, p) < q):
        hi = np.where(my_chi2_cdf(hi, p) < q, 2.0 * hi, hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = my_chi2_cdf(mid, p) < q
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
        if np.all(hi - lo <= 1e-13 * np.maximum(hi, 1.0)):
            break
    return 0.5 * (lo + hi)


def my_threshold(alpha, p):
    """Step 7:  tau = F_p^{-1}(1 - alpha)

    alpha in (0, 1), p: degrees of freedom. Returns tau as a float.
    """
    return float(my_chi2_quantile(1.0 - alpha, p)[0])


# ---------------------------------------------------------------------------
# Steps 8-9: decision and error rates
# ---------------------------------------------------------------------------

def my_flag(d2, tau):
    """Step 8: flag attempt j as an anomaly if d2_j > tau

    d2: (m,) distances, tau: float. Returns (m,) booleans.
    """
    return np.asarray(d2) > tau


def my_rate(flags):
    """Step 9: rate = (number flagged) / (number of attempts).
    On genuine attempts this is the false-alarm rate, on impostor attempts the
    detection rate.

    flags: (m,) booleans. Returns the fraction flagged as a float.
    """
    flags = np.asarray(flags)
    return float(flags.sum() / flags.size)


# ---------------------------------------------------------------------------
# Baseline detectors (final report, RQ1). Each returns one anomaly score per
# attempt: larger = less like the genuine user.
# ---------------------------------------------------------------------------

def my_euclidean(Y, mu_hat):
    """Euclidean distance  s_j = ||y_j - mu_hat||_2.

    Y: (m, p) attempts, mu_hat: (p,) training mean. Returns (m,) scores."""
    D = np.atleast_2d(Y) - mu_hat[None, :]
    return np.sqrt(np.sum(D ** 2, axis=1))


def my_manhattan(Y, mu_hat):
    """Manhattan distance  s_j = sum_k |y_jk - mu_hat_k|.

    Y: (m, p), mu_hat: (p,). Returns (m,) scores."""
    return np.sum(np.abs(np.atleast_2d(Y) - mu_hat[None, :]), axis=1)


def my_mean_abs_dev(X, mu_hat):
    """Mean absolute deviation of each feature  a_k = (1/n) sum_i |x_ik - mu_hat_k|.

    X: (n, p) training attempts, mu_hat: (p,). Returns (p,)."""
    return np.mean(np.abs(X - mu_hat[None, :]), axis=0)


def my_scaled_manhattan(Y, mu_hat, a):
    """Scaled Manhattan distance  s_j = sum_k |y_jk - mu_hat_k| / a_k.

    Y: (m, p), mu_hat: (p,), a: (p,) mean absolute deviations. Returns (m,)."""
    return np.sum(np.abs(np.atleast_2d(Y) - mu_hat[None, :]) / a[None, :], axis=1)


# ---------------------------------------------------------------------------
# Equal-error rate (final report, RQ1, Eq. 7)
# ---------------------------------------------------------------------------

def my_error_rates(genuine, impostor, thresholds):
    """False-alarm and miss rates at each threshold t (flag an attempt if s > t).

    false alarm FA(t) = P(genuine score > t)      (genuine user rejected)
    miss        MR(t) = P(impostor score <= t)    (impostor accepted)
    genuine: (g,), impostor: (q,), thresholds: (T,). Returns (FA, MR), each (T,)."""
    g = np.sort(np.asarray(genuine, dtype=float))
    q = np.sort(np.asarray(impostor, dtype=float))
    t = np.asarray(thresholds, dtype=float)
    fa = 1.0 - np.searchsorted(g, t, side="right") / g.size
    mr = np.searchsorted(q, t, side="right") / q.size
    return fa, mr


def my_eer(genuine, impostor):
    """Equal-error rate: the error where FA(t) = MR(t).

    FA decreases and MR increases as t grows. We evaluate both at every observed
    score, find the first threshold where FA <= MR, and interpolate linearly
    between it and the previous threshold. Returns a float in [0, 1]."""
    t = np.unique(np.concatenate([genuine, impostor]))
    fa, mr = my_error_rates(genuine, impostor, t)
    diff = fa - mr
    j = int(np.argmax(diff <= 0))
    if j == 0:
        return float((fa[0] + mr[0]) / 2)
    w = diff[j - 1] / (diff[j - 1] - diff[j])
    return float(((fa[j - 1] + w * (fa[j] - fa[j - 1])) + (mr[j - 1] + w * (mr[j] - mr[j - 1]))) / 2)


# ---------------------------------------------------------------------------
# Timing-jitter defense (final report, RQ3, Eq. 5-6, Propositions 3-4)
# ---------------------------------------------------------------------------

def my_event_matrix(n_keys):
    """Matrix A that maps the 2*n_keys key-event times to the H + UD features.

    Event vector t = (p_1..p_K, r_1..r_K): press and release time of each key.
      H_k  = r_k - p_k        (k = 1..K)      -> rows 1..K
      UD_k = p_{k+1} - r_k    (k = 1..K-1)    -> rows K+1..2K-1
    so x = A t with A of shape (2K-1, 2K). Every row sums to 0, so A 1 = 0."""
    K = n_keys
    A = np.zeros((2 * K - 1, 2 * K))
    for k in range(K):
        A[k, K + k], A[k, k] = 1.0, -1.0
    for k in range(K - 1):
        A[K + k, k + 1], A[K + k, K + k] = 1.0, -1.0
    return A


def my_jitter(X, A, sigma, rng):
    """Add independent N(0, sigma^2) noise to every key event:  x~ = x + A e.

    X: (m, p) features, A: (p, q) event matrix, sigma in the units of X.
    Returns (m, p). The feature noise A e has covariance sigma^2 A A^T."""
    E = rng.normal(0.0, sigma, size=(X.shape[0], A.shape[1]))
    return X + E @ A.T


def my_jitter_trace(L, A):
    """tr(Sigma^{-1} A A^T) = ||L^{-1} A||_F^2, using Sigma = L L^T.

    The expected increase of d^2 per unit of sigma^2 when a clean model scores
    jittered attempts. L: (p, p) Cholesky factor, A: (p, q). Returns a float."""
    M = my_forward_sub(L, A)            # L^{-1} A
    return float(np.sum(M ** 2))


def my_separation(S, A, sigma, delta):
    """Mahalanobis separation of a mean shift delta under jitter:
    Delta^2(sigma) = delta^T (S + sigma^2 A A^T)^{-1} delta.

    S: (p, p) covariance, A: (p, q), delta: (p,). Returns a float."""
    L = my_cholesky(S + sigma ** 2 * (A @ A.T))
    z = my_forward_sub(L, delta)
    return float(z @ z)


# ---------------------------------------------------------------------------
# Condition number (assumption A3, Iteration 3 Question 5)
# ---------------------------------------------------------------------------

def my_lambda_max(S, tol=1e-14, max_iter=200000, seed=0):
    """Largest eigenvalue by power iteration:  v <- S v / ||S v||,  lambda = v^T S v

    S: (p, p) symmetric. Returns the largest eigenvalue as a float.
    """
    v = np.random.default_rng(seed).normal(size=S.shape[0])
    v = v / np.sqrt(v @ v)
    lam = v @ S @ v
    for _ in range(max_iter):
        w = S @ v
        v = w / np.sqrt(w @ w)
        new = v @ S @ v
        if abs(new - lam) <= tol * abs(new):
            return float(new)
        lam = new
    return float(lam)


def my_lambda_min(L, tol=1e-14, max_iter=200000, seed=0):
    """Smallest eigenvalue by inverse iteration with the Cholesky factor:
      solve S w = v  (L u = v, then L^T w = u),  v <- w / ||w||,  lambda = v^T S v

    L: (p, p) Cholesky factor of S. Returns the smallest eigenvalue of S.
    """
    S = L @ L.T
    v = np.random.default_rng(seed).normal(size=L.shape[0])
    v = v / np.sqrt(v @ v)
    lam = v @ S @ v
    for _ in range(max_iter):
        w = my_back_sub(L.T, my_forward_sub(L, v))
        v = w / np.sqrt(w @ w)
        new = v @ S @ v
        if abs(new - lam) <= tol * abs(new):
            return float(new)
        lam = new
    return float(lam)


def my_condition_number(S):
    """kappa(S) = lambda_max / lambda_min   (2-norm condition number of an SPD matrix)

    S: (p, p) symmetric positive definite. Returns kappa(S) as a float.
    """
    L = my_cholesky(S)
    return my_lambda_max(S) / my_lambda_min(L)


# ---------------------------------------------------------------------------
# Helpers for the assumption checks
# ---------------------------------------------------------------------------

def my_log_columns(X, cols):
    """Log transform of the selected columns:  x_ij <- log x_ij  (columns in `cols`)

    X: (n, p), cols: list of column indices. Returns a copy with those columns logged.
    """
    X = np.array(X, dtype=float)
    X[:, cols] = np.log(X[:, cols])
    return X


def my_skew_kurt(X):
    """Sample skewness  g1 = m3 / m2^{3/2}  and excess kurtosis  g2 = m4 / m2^2 - 3,
    where m_k = (1/n) sum (x_i - xbar)^k, column by column.

    X: (n, p). Returns (g1 (p,), g2 (p,)).
    """
    Xc = X - X.mean(axis=0)
    m2 = (Xc ** 2).mean(axis=0)
    m3 = (Xc ** 3).mean(axis=0)
    m4 = (Xc ** 4).mean(axis=0)
    return m3 / m2 ** 1.5, m4 / m2 ** 2 - 3.0


def my_autocorr(x, lag=1):
    """Lag-k autocorrelation  r_k = sum (x_t - xbar)(x_{t+k} - xbar) / sum (x_t - xbar)^2

    x: (n,) sequence, lag: int. Returns r_lag as a float.
    """
    x = np.asarray(x, dtype=float)
    xc = x - x.mean()
    return float((xc[:-lag] @ xc[lag:]) / (xc @ xc))


def my_normal_quantile(q):
    """Standard normal quantile from the chi-squared quantile with 1 d.f.:
    if Z ~ N(0,1) then Z^2 ~ chi^2_1, so z_q = sign(q - 1/2) sqrt(F_1^{-1}(|2q - 1|)).

    q: scalar or array in (0, 1). Returns z_q, 1-d array.
    """
    q = np.atleast_1d(np.asarray(q, dtype=float))
    return np.sign(q - 0.5) * np.sqrt(my_chi2_quantile(np.abs(2 * q - 1), 1))


# ---------------------------------------------------------------------------
# Final report, assigned questions Q2-Q5 (Eq. 9-12, Propositions 5-6)
# ---------------------------------------------------------------------------

def my_std(X, mu_hat):
    """Sample standard deviation of each feature, divisor n - 1:
    s_k = sqrt( sum_i (x_ik - mu_k)^2 / (n - 1) )

    X: (n, p), mu_hat: (p,). Returns (p,).
    """
    Xc = np.asarray(X, dtype=float) - mu_hat[None, :]
    return np.sqrt(np.sum(Xc ** 2, axis=0) / (Xc.shape[0] - 1))


def my_zscore_count(Y, mu_hat, s, z=1.96):
    """Outlier-count (z-score) detector of Killourhy and Maxion (2009):
    score_j = number of features k with |y_jk - mu_k| / s_k > z.

    Y: (m, p), mu_hat: (p,), s: (p,) standard deviations. Returns (m,) floats.
    """
    Z = np.abs(np.atleast_2d(Y) - mu_hat[None, :]) / s[None, :]
    return np.sum(Z > z, axis=1).astype(float)


def my_loo_mahalanobis2(X):
    """Leave-one-out squared distances, without refitting n times.

    With D_i^2 the distance of x_i from the MLE fitted on all n attempts, the
    distance of x_i from the MLE fitted on the other n - 1 attempts is
        d_(i)^2 = n D_i^2 / (n - 1 - D_i^2)
    (Sherman-Morrison; derivation in the report, Appendix B).

    X: (n, p). Returns (n,).
    """
    n = X.shape[0]
    mu_hat, S_hat = my_mle(X)
    D2 = my_mahalanobis2(X, mu_hat, my_cholesky(S_hat))
    return n * D2 / (n - 1 - D2)


def my_pr_points(genuine, impostor, prevalence=None):
    """Precision and recall at every threshold t (flag if score >= t).

    Impostor attempts are the positive class (the anomalies).
      recall    R(t) = TPR(t) = P(impostor score >= t)
      FPR(t)         = P(genuine score >= t)
      precision P(t) = pi TPR / (pi TPR + (1 - pi) FPR)
    where pi is the share of impostor attempts. With prevalence=None, pi is the
    share in the data, q / (g + q), and P(t) is the usual TP / (TP + FP); any
    other pi gives the precision expected if impostors made up that share.

    Returns (thresholds descending, precision, recall, fpr), each (T,).
    """
    g = np.sort(np.asarray(genuine, dtype=float))
    q = np.sort(np.asarray(impostor, dtype=float))
    pi = q.size / (g.size + q.size) if prevalence is None else float(prevalence)
    t = np.unique(np.concatenate([g, q]))[::-1]
    tpr = 1.0 - np.searchsorted(q, t, side="left") / q.size
    fpr = 1.0 - np.searchsorted(g, t, side="left") / g.size
    prec = pi * tpr / (pi * tpr + (1.0 - pi) * fpr)
    return t, prec, tpr, fpr


def my_average_precision(genuine, impostor, prevalence=None):
    """Average precision  AP = sum_k (R_k - R_{k-1}) P_k  over the thresholds
    in decreasing order, with R_0 = 0 (the area under the step-wise PR curve).

    Returns a float in [0, 1].
    """
    _, prec, rec, _ = my_pr_points(genuine, impostor, prevalence)
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def my_auc(genuine, impostor):
    """Area under the ROC curve = P(impostor score > genuine score)
    + 1/2 P(tie)  (the Mann-Whitney statistic).

    Returns a float in [0, 1].
    """
    g = np.sort(np.asarray(genuine, dtype=float))
    q = np.asarray(impostor, dtype=float)
    below = np.searchsorted(g, q, side="left")
    ties = np.searchsorted(g, q, side="right") - below
    return float(np.sum(below + 0.5 * ties) / (g.size * q.size))


def my_ew_update(mu, S, x, lam):
    """Exponentially weighted update of the mean and covariance with weight lam:
      d = x - mu,   mu <- mu + lam d,   S <- (1 - lam) (S + lam d d^T)

    mu: (p,), S: (p, p), x: (p,), 0 < lam < 1. Returns (mu, S).
    """
    d = np.asarray(x, dtype=float) - mu
    return mu + lam * d, (1.0 - lam) * (S + lam * np.outer(d, d))
