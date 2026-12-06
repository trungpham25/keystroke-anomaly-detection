"""run_all.py -- Regenerate every number and figure of the project, in order.

    python src/run_all.py

1. download the dataset if it is missing           (download_data.py)
2. describe the real data, make plots              (load_data.py)
3. first simulation check, eigendecomposition      (simulation.py)
4. the small worked example, exact fractions       (small_example.py)
5. simulation test with the from-scratch method    (check_simulation.py)
6. real data: detector, library checks, Q3-Q5      (run_real.py)
7. RQ1: baselines and the published EERs           (compare_paper.py)
8. RQ3: the timing-jitter defense                  (run_jitter.py)
9. the five assigned report questions              (run_questions.py)

All parameters are in config.py. Logs and tables go to docs/, figures to figures/.
"""
import time

import download_data
import load_data
import simulation
import small_example
import check_simulation
import run_real
import compare_paper
import run_jitter
import run_questions

STEPS = [
    ("data description", load_data.main),
    ("first simulation check", simulation.main),
    ("small worked example", small_example.main),
    ("simulation test", check_simulation.main),
    ("real data and library checks", run_real.main),
    ("RQ1: baselines and published EERs", compare_paper.main),
    ("RQ3: timing-jitter defense", run_jitter.main),
    ("assigned report questions Q1-Q5", run_questions.main),
]


def main():
    download_data.ensure_data()
    for k, (name, step) in enumerate(STEPS, start=2):
        print("\n" + "=" * 70 + f"\nSTEP {k}: {name}\n" + "=" * 70)
        t0 = time.time()
        step()
        print(f"[step {k} finished in {time.time() - t0:.1f} s]")


if __name__ == "__main__":
    main()
