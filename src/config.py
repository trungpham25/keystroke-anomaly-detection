"""config.py -- Every parameter of the project, in one place.

All scripts import their settings from here, so changing a value here and
re-running `python src/run_all.py` regenerates every number and figure.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "DSL-StrongPasswordData.csv"
FIG_DIR = ROOT / "figures"
DOC_DIR = ROOT / "docs"
DATA_URL = "https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"
DATA_MD5 = "470235f96568f28f9ea0da62234ec857"        # published on the dataset page

# ---------------------------------------------------------------- simulation
SEED = 0                  # np.random.default_rng(SEED) everywhere
SIM_D = 5                 # dimension p of the simulated data
SIM_N = 5000              # sample size n of the main simulation
SIM_NS = [50, 100, 500, 1000, 5000]   # sample sizes for the error-against-n study
SIM_REPS = 200            # repetitions per sample size / stress test
SIM_ATTACK_SHIFT = 4.0    # attacks are N(mu + 4*1, Sigma)
SIM_N_ATTACK = 50         # number of attacks (as in Iteration 2)
SIM_T_DF = 3              # degrees of freedom of the heavy-tailed stress test

# ---------------------------------------------------------------- detector
ALPHA = 0.01              # main false-alarm level
ALPHAS = (0.01, 0.05)     # levels reported on the real data
CHOL_TOL = 1e-12          # relative pivot tolerance for "not positive definite"
LIB_TOL = 1e-8            # agreement required with NumPy / SciPy
RIDGE_FRACTIONS = (1e-3, 1e-2, 1e-1)   # ridge eps as a fraction of trace(Sigma_hat)/p

# ---------------------------------------------------------------- real data
GENUINE = "s002"          # subject used for the single-subject results
REPS_PER_SUBJECT = 400
TRAIN_REPS = 200          # fit on repetitions 1..200, test on 201..400
IMPOSTOR_REPS = 50        # Iteration 3 protocol: first 50 repetitions of each other subject
PAPER_IMPOSTOR_REPS = 5   # Killourhy and Maxion (2009) protocol: first 5 repetitions

# Published average equal-error rates (std. dev.) from the dataset page,
# Killourhy and Maxion (2009), for the detectors we re-implement.
PAPER_EER = {
    "Mahalanobis": (0.1101, 0.0645),
    "Manhattan (scaled)": (0.0962, 0.0694),
    "Manhattan": (0.1529, 0.0925),
    "Euclidean": (0.1706, 0.0952),
}

# ---------------------------------------------------------------- assigned report questions (run_questions.py)
Q2_VAL_GEN_REPS = 100            # genuine validation = reps 201-300, genuine test = reps 301-400
Q2_VAL_IMP_REPS = (1, 2)         # validation impostors: reps 1-2 of each other subject (100 attempts)
Q2_TEST_IMP_REPS = (3, 4)        # test impostors: reps 3-4 of each other subject (100 attempts)
LOO_LEVELS = (0.01, 0.05)        # threshold = (1 - level) quantile of leave-one-out training d^2
RARE_SHARES = (0.10, 0.01)       # impostor shares for the precision-recall study
CATCH_FALSE_ALARM = 0.05         # common false-alarm rate when comparing which attempts are caught
ONLINE_LAMBDA = 1 / 100          # weight of each new attempt: effective sample (2 - lam) / lam = 199, as in training
ONLINE_EVERY = 4                 # one impostor attempt after every 4 genuine attempts
ONLINE_FLAG_LEVEL = 0.05         # flag if d^2 > 95th percentile of leave-one-out training d^2
ONLINE_GATE_LEVEL = 0.50         # update only if d^2 < median of leave-one-out training d^2

# ---------------------------------------------------------------- jitter defense
JITTER_SIGMAS_MS = [0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300]   # noise std. dev. per key event, milliseconds
JITTER_REPS = 20          # noise draws per sigma when averaging
