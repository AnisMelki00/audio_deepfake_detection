"""Run the experiments of the paper from scratch. See the README for the data and the hardware.

Usage (from varuns_implementation/spoof_rag):
  python run_experiments.py main        Table 1, 2, Figure 1 and Appendix B, C, F (about a day per seed)
  python run_experiments.py forgetting  Appendix D (needs main)
  python run_experiments.py oracle      Appendix E (needs main)
  python run_experiments.py medium      Appendix G
  python run_experiments.py noisy       Table 3 and Appendix I (needs the feature cache made by main)
  python run_experiments.py export      copy the small result files from runs/ to results/

Every step can be restarted and continues where it stopped.
"""
import sys

from spoofrag import experiments, noisy, results
from spoofrag.config import Setup

VARIANTS = ['a5', 'la19']   # settings A and B


def main():
    for seed in [0, 1, 2]:
        for variant in VARIANTS:
            experiments.run_suite(Setup('full', variant, seed))


def forgetting():
    experiments.run_forgetting('full')


def oracle():
    for variant in VARIANTS:
        experiments.run_oracle_lambda(variant)


def medium():
    for variant in VARIANTS:
        experiments.run_suite(Setup('medium', variant, 0))
    experiments.run_forgetting('medium')


# Trains six XLS-R detectors one after the other, then evaluates them
def run_noisy():
    for seed in noisy.SEEDS:
        for with_noise in [True, False]:
            noisy.train_detector(with_noise, seed)
    noisy.run_evaluation()


STEPS = {'main': main, 'forgetting': forgetting, 'oracle': oracle, 'medium': medium,
         'noisy': run_noisy, 'export': results.export}

if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in STEPS:
        sys.exit(__doc__)
    STEPS[sys.argv[1]]()
