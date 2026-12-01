# Your Typing Is a Fingerprint: Keystroke Anomaly Detection

DS5020 (Intro Linear Algebra & Probability), Fall 2026, Final Project: Project 9, Anomaly Detection.

**Team:** Nikhil Chaganti and Trung Pham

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
| RQ1 | Mean equal-error rate 0.1101 over 51 subjects, the same as the published value (Killourhy and Maxion, 2009). With log hold times: 0.0996. Baselines reproduced exactly: scaled Manhattan 0.0962, Manhattan 0.1529, Euclidean 0.1706. |
| RQ2 | No. At α = 0.01 the false-alarm rate is 0.0102 on simulated normal data, but 0.173 on real typing (0.145 with log hold times), averaged over the 51 subjects. Many features have heavy tails (11 of 21 for subject s002) and typing changes between sessions. |
| RQ3 | Against a fixed model, noise with σ = 20 ms per key event hides the typist (9% of attempts still accepted). An attacker who refits on noisy typing still has an equal-error rate of only 0.31 at σ = 300 ms. |

## Repository layout

| Path | Contents |
|---|---|
| `src/config.py` | Every parameter (seeds, sample sizes, α, protocol, noise levels) in one place |
| `src/methods.py` | The method, from scratch: one function per algorithm step, NumPy only |
| `src/simulate.py` | Simulated data with a known truth (same model and seed in every script) |
| `src/*.py` (others) | Data loading and the scripts that produce every result (see below) |
| `data/` | The dataset, downloaded by the code (not stored in Git) |
| `figures/` | Every figure, produced by the scripts |
| `docs/` | Report PDFs and sources, logs and tables written by the scripts, project plan |

## Setup and reproducing the results

Tested with Python 3.14 and the package versions in `requirements.txt`.

```bash
git clone https://github.com/trungpham25/keystroke-anomaly-detection.git
cd keystroke-anomaly-detection
pip install -r requirements.txt
python src/run_all.py
```

`run_all.py` downloads the dataset if it is missing and then regenerates every number,
table and figure (about 30 seconds). All parameters are in `src/config.py`; the random seed
is fixed, so the results are the same on every run.

| Script | What it produces |
|---|---|
| `download_data.py` | `data/DSL-StrongPasswordData.csv` (4.7 MB) |
| `load_data.py` | Data description: `docs/data_summary.txt`, 3 figures |
| `simulation.py` | First simulation check (eigendecomposition version): `docs/simulation_log.txt` |
| `small_example.py` | The small worked example in exact fractions: `docs/small_example_log.txt` |
| `check_simulation.py` | Simulation test: truth and library comparisons, error against n, stress tests: `docs/check_simulation_log.txt`, `figures/it3_sim_*.png` |
| `run_real.py` | Real data: false-alarm and detection rates, library comparisons, normality and condition numbers: `docs/run_real_log.txt`, `figures/it3_real_*.png` |
| `compare_paper.py` | RQ1: our detector against baselines and the published EERs: `docs/compare_paper_log.txt`, `docs/eer_by_subject.csv`, `figures/final_*.png` |
| `run_jitter.py` | RQ3: the timing-jitter defense: `docs/jitter_log.txt`, `docs/jitter_results.csv`, `figures/final_jitter.png` |

Each script can also be run on its own, for example `python src/compare_paper.py`.
Following the course rules, the method uses NumPy only; `numpy.linalg` and `scipy.stats`
are used only to check our results.

## Live demo

`demo/typing_demo.html` runs in any browser, offline (double-click it). Each enrolled person types
`.tie5Roanl` about 100 times; the page fits one N(μ̂, Σ̂) per person. Anyone can then type the
password: every typing is scored against every person (d² against that person's calibrated
threshold), and a round of 3 typings is decided by majority, so the page answers with a name or
"Unknown". Each attempt is drawn key by key in milliseconds while it is typed, then compared with the
closest person's average rhythm; CMU attempts are played back at the speed they were typed. A slider adds timing noise to show the jitter defense, and two buttons run real attempts by
the 51 CMU subjects (`demo/cmu_strangers.js`, made by `python demo/build_demo_data.py`), who should
all come out as Unknown. The page opens in an audience view that shows only the typing box, the
verdict, the rhythm chart and the distances; the **Setup** button (bottom right) shows enrollment,
the people list, export and import, the settings and the session log.

The math is the same as in `src/methods.py`, written in JavaScript (checked against the Python code
to 10⁻¹³). Profiles are kept in the browser and can be exported; profiles listed in
`demo/builtin_profile.js` load automatically. On CMU data, with two people enrolled (100 typings
each, α = 0.20, best of 3), the enrolled people were named correctly in 40/40 and 33/40 rounds and
91% of rounds by other, practiced CMU typists were rejected.

## Data

**CMU Keystroke Dynamics Benchmark**, <https://www.cs.cmu.edu/~keystroke/>.

- 51 subjects each typed the password `.tie5Roanl` 400 times, in 8 sessions of 50 on
  different days: 20,400 rows and 34 columns (`subject`, `sessionIndex`, `rep` and 31 timing
  features in seconds: 11 hold times `H.*`, 10 keydown-keydown times `DD.*`, 10 keyup-keydown
  times `UD.*`).
- No missing values. `DD = H + UD` holds exactly, so the 31 features have rank 21; we use the
  21 features H and UD.
- **License and terms:** the authors state that the data and evaluation procedure are freely
  available for use and ask that publications cite the paper below. The CSV's MD5 checksum,
  `470235f96568f28f9ea0da62234ec857`, matches the one published on the dataset page.

**Reference.** K. S. Killourhy and R. A. Maxion, "Comparing Anomaly-Detection Algorithms for
Keystroke Dynamics," in *Proceedings of the 39th Annual International Conference on Dependable Systems
and Networks (DSN-2009)*, pp. 125-134, 2009.
