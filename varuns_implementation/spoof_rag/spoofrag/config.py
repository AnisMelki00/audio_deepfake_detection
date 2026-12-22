"""Experiment settings.

A run is set by scale ('medium' or 'full'), variant and seed.
  variant 'a5'   = setting A: modules trained on ASVspoof 5 train, validated on ASVspoof 5 dev
  variant 'la19' = setting B: modules trained on ASVspoof 2019 LA train, validated on LA19 dev

Data roles (support and test clips never share a speaker):
  r_train    training data of the variant
  val        validation data of the variant
  sup_bona   bona fide support clips (ASVspoof 5 eval)
  sup_k5, sup_k100x, sup_kallx / sup_k500x   support clips of the new attacks: first 5, next 95, the rest
  test       test clips of the new attacks A17-A32
  la_eval    ASVspoof 2019 LA eval, used to measure forgetting

Regimes say what a module is trained on:
  ood          r_train only (new clips are only added to the bank)
  id5, idall   also the support clips that are in the bank (idall is id500 at medium scale)
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # varuns_implementation/
RESULTS = ROOT / 'spoof_rag' / 'results'

# Trainable parameters of LoRA rank 3 and rank 12
BUDGET = {'S': 221184, 'M': 884736}
LORA_RANK = {'S': 3, 'M': 12}

# Grid for the fusion weight lambda (1e6 means the kNN score alone)
LAMBDAS = [0, .125, .25, .5, 1, 2, 4, 8, 1e6]

# Dynamic k: keep neighbours within delta of the best match (None = fixed k)
DELTAS = [None, .002, .005, .01, .02, .05, .1]


@dataclass
class Setup:
    scale: str = 'full'
    variant: str = 'a5'
    seed: int = 0
    big: str = field(init=False)
    reg: dict = field(init=False)
    banks: dict = field(init=False)
    test_banks: dict = field(init=False)

    def __post_init__(self):
        assert self.scale in ('medium', 'full')
        assert self.variant in ('a5', 'la19')
        full = self.scale == 'full'
        self.big = 'ball' if full else 'b500'
        self.idbig = 'idall' if full else 'id500'
        last = 'sup_kallx' if full else 'sup_k500x'

        # training pools per regime
        self.reg = {
            'ood': ['r_train'],
            'id5': ['r_train', 'sup_bona', 'sup_k5'],
            self.idbig: ['r_train', 'sup_bona', 'sup_k5', 'sup_k100x', last],
        }
        # retrieval banks (b0 = training data only)
        self.banks = {
            'b0': self.reg['ood'],
            'b5': self.reg['id5'],
            'b100': self.reg['id5'] + ['sup_k100x'],
            self.big: self.reg[self.idbig],
        }
        self.test_banks = {'ood': ['b0', 'b5', 'b100', self.big], 'id5': ['b5'], self.idbig: [self.big]}

    # training schedule for LoRA and the branch
    @property
    def per_epoch(self):
        return 24000 if self.scale == 'full' else 12000

    @property
    def epochs(self):
        return 4 if self.scale == 'full' else 3

    # AE: cap on clips per epoch (None = one pass)
    @property
    def ae_per_epoch(self):
        return 32000 if self.scale == 'full' else None

    # setting B only uses the ood regime
    @property
    def regimes(self):
        return list(self.reg) if self.variant == 'a5' else ['ood']

    # manifest and cached detector features
    @property
    def cache(self):
        return ROOT / f'runs/spoof_rag/{self.scale}_suite/cache'

    @property
    def out(self):
        name = self.variant if self.seed == 0 else f'{self.variant}_s{self.seed}'
        return ROOT / f'runs/spoof_rag/{self.scale}_suite' / name
