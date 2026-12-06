# Your Typing Is a Fingerprint: Keystroke Anomaly Detection

DS5020 (Intro Linear Algebra & Probability), Fall 2026, Final Project: Project 9, Anomaly Detection.

**Team:** Nikhil Chaganti and Trung Pham

**Live demo:** <https://trungpham25.github.io/keystroke-anomaly-detection/demo/typing_demo.html>
(type the password three times and the page guesses who you are; needs a computer keyboard)

Any website can record when each key is pressed and released. We model one person's typing
rhythm as a multivariate normal distribution N(μ, Σ) and flag a new attempt as someone else
when its squared Mahalanobis distance d² = (x − μ)ᵀ Σ⁻¹ (x − μ) is larger than a χ² threshold.
Everything is implemented from scratch with NumPy and checked against NumPy, SciPy and
published results.

## Research questions

1. **RQ1.** Can a per-user multivariate normal model tell the real typist from an impostor?
2. **RQ2.** Does its probability guarantee (false-alarm rate = α) hold on real typing?
3. **RQ3.** How much random timing noise does a typist need to add to hide?

## Main results

| | Result |
|---|---|
| RQ1 | Mean equal-error rate 0.1101 over 51 subjects, the same as the published value (Killourhy and Maxion, 2009). With log hold times: 0.0996. Baselines reproduced exactly: scaled Manhattan 0.0962, z-score outlier count 0.1022, Manhattan 0.1529, Euclidean 0.1706. |
| RQ2 | No. At α = 0.01 the false-alarm rate is 0.0102 on simulated normal data, but 0.173 on real typing (0.145 with log hold times), averaged over the 51 subjects. Many features have heavy tails (11 of 21 for subject s002) and typing changes between sessions. A threshold taken from each typist's own leave-one-out distances keeps the promise (0.010 at the 99th percentile). |
| RQ3 | Against a fixed model, noise with σ = 20 ms per key event hides the typist (9% of attempts still accepted). An attacker who refits on noisy typing still has an equal-error rate of only 0.31 at σ = 300 ms. |

### Answers to the assigned report questions (Q1-Q5)

These are Section 6 of the final report, produced by `run_questions.py`. Unless stated
otherwise the detector uses log hold times and UD times, fitted on the owner's repetitions 1-200.

| | Question | Result |
|---|---|---|
| Q1 | What is an anomaly, and which model? | An attempt typed by anyone other than the account owner. The owner's typing is modeled as N(μ, Σ); low density is the same as large d². The model ranks attempts well, but Mardia's kurtosis rejects normality for all 51 subjects (median 855 against 483 for normal data), so its probabilities are not calibrated. |
| Q2 | How to choose the threshold? | Three rules compared on later sessions (reps 301-400): the χ² quantile flags 15.8% of genuine attempts; the best-F1 threshold on a labeled validation set (reps 201-300) gives F1 ≈ 0.89 but also flags about 1 in 7; the 99th / 95th percentile of the typist's leave-one-out d² gives false-alarm rates 0.010 / 0.047 and needs no impostor data. Recommended: the percentile rule. |
| Q3 | Precision-recall instead of accuracy and ROC | At an impostor share of 1%, AUC is 0.95 but average precision is only 0.33; at recall 0.9 only 14% of alarms are impostors. The ROC curve is the same for every impostor share, so it hides this. The four best detectors have AUC 0.946-0.954 but AP 0.330-0.674. |
| Q4 | Comparison with alternatives | At a false-alarm rate of 0.05, Mahalanobis catches 72.5% of impostor attempts, scaled Manhattan 82.1% and the z-score count 80.7%. Mahalanobis alone catches attempts with one extreme timing or an unusual combination (3.0%); scaled Manhattan alone catches several moderate deviations (12.5%); neither catches 15.0%, which are close to the owner in every timing. The z-score count has the best AP for rare impostors (0.674). |
| Q5 | Updating online without absorbing impostors | Exponentially weighted updates (λ = 0.01) applied only to attempts below the median leave-one-out distance, with a scale correction for that selection. Updating with every attempt lets a persistent impostor in (detection falls to 0.089); the gated, corrected update keeps detection near the frozen model and follows real drift (s002's false alarms in session 8 fall from 0.48 to 0.14, against 0.10 with true labels). |

### Real typing at α = 0.01 and α = 0.05

Protocol (Iteration 3): fit on repetitions 1-200 (sessions 1-4), test on repetitions 201-400
(sessions 5-8); impostors are repetitions 1-50 of each of the other 50 subjects (2,500 attempts).
The RQ1 comparison and the RQ3 jitter study use the protocol of Killourhy and Maxion instead:
same split, but impostors are only the first 5 repetitions of each other subject (250
attempts), so that the equal-error rates are comparable with the published ones. 21 features
(11 H and 10 UD). "log H" means the 11 hold times are replaced by their logs; UD cannot be
logged because 10.8% of its values are negative.

| Features | α | Mean (median) false-alarm rate, 51 subjects | Mean (median) detection rate, 51 subjects |
|---|---|---|---|
| raw | 0.01 | 0.173 (0.150) | 0.862 (0.881) |
| raw | 0.05 | 0.236 (0.215) | 0.912 (0.936) |
| log H | 0.01 | 0.145 (0.130) | 0.868 (0.912) |
| log H | 0.05 | 0.195 (0.180) | 0.914 (0.954) |

For the single subject s002 the false-alarm rate at α = 0.01 is 0.340 (raw) and 0.350 (log H),
with detection 0.875 and 0.900. The detector catches most impostors, but it rejects the real
typist far more often than α promises. A small ridge on Σ̂ does not help (the condition number
is only 134 with log H), so the cause is the data, not the arithmetic. The upper tail is far too
heavy: the 99th percentile of d² on s002's test attempts is 173 (log H; 234 raw) against 38.9
for χ²₂₁, and the false-alarm rate in test session 8 alone is 1.00.

### Do the assumptions hold?

Each check is first run on simulated data, where the assumption holds by construction, and then
on the real data (subject s002, log H).

| Assumption | Simulated data | Real data |
|---|---|---|
| A1 independent rows | passes | **fails:** the user is still learning in session 1; lag-1 autocorrelation of the features has median 0.24 |
| A2 multivariate normal | passes (KS p = 0.47) | **fails:** 11 of 21 features non-normal with log H (12 raw): 9 of the 10 UD features (`UD.e.five` passes), plus `H.t` and `H.o` (raw: `H.t`, `H.i`, `H.n`); KS p < 1e-24 |
| A3 Σ̂ positive definite | passes (condition number 2.6) | holds after dropping the 10 redundant DD columns (31 features: rank 21, Cholesky stops); condition number 1602 raw, 134 log H |
| A4 n ≫ p | n/p = 1000 | n/p = 9.5; false-alarm rate 0.90, 0.53, 0.35 when fitting on the first 50, 100, 200 attempts |
| A5 stable over time | passes | **fails:** false-alarm rate in sessions 5-8 is 0.18, 0.08, 0.14, 1.00 |
| A6 impostors differ | passes | mostly holds: median detection per impostor 1.00, minimum 0.42 |

On simulated data the code recovers the truth: errors in μ̂ and Σ̂ are within 3 standard errors
and fall like 1/√n (log-log slopes −0.505 and −0.497, theory −0.5). With heavy-tailed data
(t, 3 degrees of freedom) the false-alarm rate is 0.053 instead of 0.01.

### How RQ1 and RQ3 were run

**RQ1 (`compare_paper.py`).** For each of the 51 subjects in turn: train on repetitions 1-200,
score the genuine repetitions 201-400 and the 250 impostor attempts, and compute the
equal-error rate (EER). Our Mahalanobis detector uses the 21 features H and UD (raw and with
log H); the Euclidean, Manhattan, scaled Manhattan and z-score outlier-count baselines use all
31 features, as in the paper. Two linear-algebra checks are printed too: Mahalanobis on H + DD gives the same d² as on
H + UD (the map between them is linear and invertible), and all 31 features with a
pseudo-inverse give the same d² as the 21 features (differences 1.7e-15 and 2e-14).

Result: the mean EER of our detector is 0.1101 (standard deviation 0.0645), identical to the
published value, and 0.0996 with log H, which lowers the EER for 33 of the 51 subjects. The
scaled Manhattan detector (0.0962) is still the best; the z-score outlier count (0.1022) is
close, and Manhattan (0.1529) and Euclidean (0.1706) are worse. All four baselines equal the
published means and standard deviations to four decimals. Per subject, the Mahalanobis EER ranges from 0.010 (s036) to
0.284 (s032); for s002 it is 0.265 (see `docs/eer_by_subject.csv`).

**RQ3 (`run_jitter.py`).** The defense delays every key press and release by independent noise
with standard deviation σ. With key-event times t and features x = A t (A is the 21 × 22 matrix
in `my_event_matrix`), the noisy features are x + A e with covariance Σ + σ² A Aᵀ. Two
attackers are compared on raw features, for σ from 0 to 300 ms with 20 noise draws each:
(1) keeps the model fitted on clean typing, where the mean d² of the real typist grows by
exactly σ² tr(Σ⁻¹ A Aᵀ) and we count how often the typist is still accepted, and
(2) refits on noisy typing, where we measure the EER.

Result: the predicted mean d² (clean value + σ² tr(Σ⁻¹ A Aᵀ)) matches the observed value for
every subject and noise level, within 2.8% for the worst subject. With the clean model, 83% of
the genuine attempts (averaged over the 51 subjects) are accepted without noise; this falls to 46% at σ = 10 ms,
9% at 20 ms and 1% at 30 ms. For scale, the mean time between key presses is 249 ms. An
attacker who refits is hurt much less: the mean EER rises from 0.110 to 0.151 at σ = 20 ms,
0.263 at 150 ms and 0.311 at 300 ms (guessing would give 0.5). Full table:
`docs/jitter_results.csv`.

## Repository layout

| Path | Contents |
|---|---|
| `src/config.py` | Every parameter (seeds, sample sizes, α, protocol, noise levels) in one place |
| `src/methods.py` | The method, from scratch: one function per algorithm step, NumPy only |
| `src/simulate.py` | Simulated data with a known truth (same model and seed in every script), plus the stress tests (heavy tails, duplicate column) |
| `src/verify.py` | Comparison helper: prints the largest difference to the library result and records every check for the CSV tables |
| `src/run_all.py` | Runs every script below in order |
| `src/*.py` (others) | Data loading and the scripts that produce every result (see below) |
| `data/` | The dataset, downloaded by the code (not stored in Git) |
| `figures/` | Every figure, produced by the scripts |
| `demo/` | The live typing demo (`typing_demo.html`, see below) |
| `docs/` | Final report (`final_report/`: `main.tex`, `references.bib`, `figures/`), Iteration 2 and 3 reports (PDF and LaTeX source), the logs and tables written by the scripts (`*_log.txt` including `questions_log.txt`, `data_summary.txt`, `simulation_table.csv`, `verification_simulation.csv`, `verification_real.csv`, `eer_by_subject.csv`, `jitter_results.csv`), project plan (task table, timeline, contributions) |

### The algorithm in `src/methods.py`

Each function has the equation it computes in a comment above it. The names start with `my_`
and match the numbered steps in the reports.

| Step | Equation | Function |
|---|---|---|
| 1 | μ̂ = (1/n) Xᵀ1 | `my_mean` |
| 2 | X_c = X − 1μ̂ᵀ | `my_center` |
| 3 | Σ̂ = (1/n) X_cᵀ X_c (divisor n, the MLE) | `my_covariance` |
| 4 | Σ̂ = L Lᵀ (stops if Σ̂ is not positive definite) | `my_cholesky` |
| 5 | solve L z = x − μ̂ by forward substitution | `my_forward_sub` |
| 6 | d² = zᵀ z | `my_mahalanobis2` |
| 7 | τ = F⁻¹(1 − α) by bisection on the χ² CDF | `my_threshold`, `my_chi2_quantile` |
| 8-9 | flag if d² > τ; false-alarm and detection rates | `my_flag`, `my_rate` |
| extra | Σ̂⁻¹ by Gauss-Jordan and by L⁻ᵀL⁻¹; condition number (power and inverse iteration) | `my_inverse`, `my_cholesky_inverse`, `my_condition_number` |
| RQ1 | baseline detectors and the equal-error rate | `my_euclidean`, `my_manhattan`, `my_scaled_manhattan`, `my_error_rates`, `my_eer` |
| RQ3 | event matrix A, timing noise, tr(Σ⁻¹ A Aᵀ), separation δᵀ(Σ + σ² A Aᵀ)⁻¹δ | `my_event_matrix`, `my_jitter`, `my_jitter_trace`, `my_separation` |
| checks | log of the hold times, skewness and kurtosis, autocorrelation, normal quantile | `my_log_columns`, `my_skew_kurt`, `my_autocorr`, `my_normal_quantile` |

`methods.py` imports NumPy only: it contains no `numpy.linalg`, SciPy or scikit-learn calls.
The small-example functions (`my_mean`, `my_center`, `my_covariance`, `my_mle`, `my_inverse`)
also work on `fractions.Fraction`, which is how the worked example gets exact answers.
The Cholesky factor replaces the eigendecomposition used in the first simulation
(`simulation.py`): it is short to write from scratch, it fails exactly when Σ̂ is not positive
definite, and it gives the same d².

## Setup and reproducing the results

Tested with Python 3.14 and the package versions in `requirements.txt`.

```bash
git clone https://github.com/trungpham25/keystroke-anomaly-detection.git
cd keystroke-anomaly-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run_all.py
```

`run_all.py` downloads the dataset if it is missing and then runs the scripts below in the same
order (9 steps), regenerating every number, table and figure (under two minutes). All parameters are in `src/config.py`; the random seed
is fixed, so the results are the same on every run. Quantities at rounding level (about
1e-15, such as `max |cov(Z) − I|` or the pivot of the singular matrix) can differ in the last
digits between machines and NumPy versions.

| Script | What it produces |
|---|---|
| `download_data.py` | `data/DSL-StrongPasswordData.csv` (4.7 MB); also called automatically when the CSV is missing |
| `load_data.py` | Data description: `docs/data_summary.txt`, `figures/hist_hold_raw_vs_log.png`, `figures/corr_heatmap_user.png`, `figures/eigenvalues_user.png` |
| `simulation.py` | First simulation check (Iteration 2, eigendecomposition version; also uses `numpy.linalg`, which is allowed there): `docs/simulation_log.txt`, `docs/simulation_table.csv` and `.tex`, `figures/sim_*.png` |
| `small_example.py` | The small worked example (4 points in R², exact fractions: μ̂ = (2, 2), det Σ̂ = 1, d² = 4, plus a Cholesky check): `docs/small_example_log.txt` |
| `check_simulation.py` | Simulation test: truth and library comparisons, error against n, stress tests: `docs/check_simulation_log.txt`, `docs/verification_simulation.csv`, `figures/it3_sim_*.png` |
| `run_real.py` | Real data: false-alarm and detection rates, library comparisons, assumption checks, normality and condition numbers: `docs/run_real_log.txt`, `docs/verification_real.csv`, `figures/it3_real_*.png` |
| `compare_paper.py` | RQ1: our detector against baselines and the published EERs: `docs/compare_paper_log.txt`, `docs/eer_by_subject.csv`, `figures/final_eer_detectors.png`, `figures/final_roc_s002.png` |
| `run_jitter.py` | RQ3: the timing-jitter defense: `docs/jitter_log.txt`, `docs/jitter_results.csv`, `figures/final_jitter.png` (three panels: prediction check, fixed model, refitting attacker) |
| `run_questions.py` | Q1-Q5 (Section 6 of the final report): Mardia's test, threshold rules with precision, recall and F1 on a validation set, precision-recall curves and average precision at three impostor shares, AUC and detection at a fixed false-alarm rate for every detector, the catch/miss breakdown of Mahalanobis and scaled Manhattan, and the online-update study: `docs/questions_log.txt` and the figures behind report Figures 1, 2, 8 and 9 |

Each script can also be run on its own from the repository root, for example
`python src/run_real.py`. The three scripts that need no data (`small_example.py`,
`check_simulation.py`, `simulation.py`) work offline; `simulation.py` skips its last section
(a check on the real data) if the download fails.
Following the course rules, the method uses NumPy only; `numpy.linalg`, `scipy.stats` and
scikit-learn are used only to check our results.

### How we know the code is right

Three checks, as in the course handout: a tiny example computed exactly, a simulation where the
truth is known, and the real data compared with library results.

- **Small example:** d² = 4 exactly in fractions; the Cholesky route agrees to 4e-15, and
  Σ̂ Σ̂⁻¹ = I exactly.
- **Simulation (p = 5, n = 5000, seed 0):** false-alarm rate 0.0102 for a target of 0.01 (3
  standard errors: ±0.0042); detection 0.603 on 20,000 attacks against 0.604 from theory.
- **Libraries and truth:** all 24 checks (10 on simulated data, 14 on real data) pass. 22 are
  library comparisons at a tolerance of 1e-8: our Σ̂, L, Σ̂⁻¹, d², condition number and χ²
  threshold agree with `np.cov`, `np.linalg.cholesky`, `np.linalg.inv`, `np.linalg.cond` and
  `scipy.stats.chi2` with relative errors of at most 1.4e-13 (the condition number; 5e-14 or
  smaller for the rest). The absolute difference in d² on real data is up to 8.7e-11 because
  some impostor attempts have d² in the tens of thousands (relative error 6e-16). The other 2
  checks compare μ̂ and Σ̂ with the true values (largest errors 1.56 and 1.99 standard errors,
  limit 3). The full list is in the two `verification_*.csv` files.
- **Report questions:** AUC and average precision (at three impostor shares) match
  scikit-learn to 3.3e-16, and the leave-one-out distance formula matches refitting the model
  200 times to a relative error of 5.7e-15 (`docs/questions_log.txt`).

## Live demo

Try it online: <https://trungpham25.github.io/keystroke-anomaly-detection/demo/typing_demo.html>

`demo/typing_demo.html` runs in any browser on a computer with a keyboard. It has two pages. **Try it**: type
`.tie5Roanl` three times; every typing is scored against every person on the page (d² against that
person's calibrated threshold), and the majority of the three decides, so the page answers with a name
or "Not sure who this is". Each typing is drawn key by key while it is typed and then compared with the
closest person's usual rhythm. A button plays back real typings by the 51 CMU subjects
(`demo/cmu_strangers.js`, made by `python demo/build_demo_data.py`) at the speed they were typed, and a
slider adds timing noise to show the jitter defense. **Add yourself**: pick a name and type the password
15 times (30 recommended); each typing is added as one row of a "fingerprint" whose columns line up as
the rhythm becomes consistent.

The math is the same as in `src/methods.py`, written in JavaScript (checked against the Python code
to 10⁻¹³). Everyone who opens the page shares one list of enrolled people: new typings are sent to a
Google Sheet by a small Apps Script (`demo/sheet_script.gs`), and the page reads the sheet back as CSV.
Each row is one typing: time, name and the 21 timings in seconds. Only the sheet's owner can delete rows.
Typings that cannot be sent yet are kept in the browser and sent later; with `SCRIPT_URL` empty the page
keeps everything in the browser. Profiles can also be exported, and profiles listed in
`demo/builtin_profile.js` load automatically when no shared list is used.

With only a few typings per person, Σ̂ is nearly singular (23 typings for 21 features gave thresholds
in the thousands, so one person matched almost anyone). The page therefore shrinks each person's
covariance toward their own variances with correlations pooled over the 51 CMU typists
(Σ = (n Σ̂ + k D R D)/(n + k), k = 20; `demo/cmu_shape.js`), caps the calibrated threshold at 120, and
matches a person after 15 typings. `python demo/evaluate_demo.py` measures this on CMU data (rounds
of 3 typings, tested in the same session as enrollment): with 4 people enrolled on 15 typings each,
the owner is named in 74% of rounds and 80% of strangers are rejected; without shrinkage, at 23
typings, only 15% of strangers are rejected.

## Data

**CMU Keystroke Dynamics Benchmark**, <https://www.cs.cmu.edu/~keystroke/>.

- 51 subjects each typed the password `.tie5Roanl` 400 times, in 8 sessions of 50 on
  different days: 20,400 rows and 34 columns (`subject`, `sessionIndex`, `rep` and 31 timing
  features in seconds: 11 hold times `H.*`, 10 keydown-keydown times `DD.*`, 10 keyup-keydown
  times `UD.*`).
- No missing values, no duplicate rows, no rows removed. `DD = H + UD` holds exactly, so the
  31 features have rank 21; we use the 21 features H and UD.
- Hold times are right-skewed (median skewness 0.90, −0.50 after log). 22,118 UD values
  (10.8%) are negative, so only the hold times are logged.
- **License and terms:** the authors state that the data and evaluation procedure are freely
  available for use and ask that publications cite the paper below. The CSV's MD5 checksum,
  `470235f96568f28f9ea0da62234ec857`, matches the one published on the dataset page.

**Reference.** K. S. Killourhy and R. A. Maxion, "Comparing Anomaly-Detection Algorithms for
Keystroke Dynamics," in *Proceedings of the 39th Annual International Conference on Dependable Systems
and Networks (DSN-2009)*, pp. 125-134, 2009.
