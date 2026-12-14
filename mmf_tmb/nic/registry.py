"""Name to optimiser lookup, so a notebook holds a list of strings rather than imports."""
from __future__ import annotations

from mmf_tmb.nic.base import Optimizer, SearchSpace
from mmf_tmb.nic.binary.aco import AntColony
from mmf_tmb.nic.binary.ga import GeneticAlgorithm
from mmf_tmb.nic.binary.gsk import GainingSharingKnowledge
from mmf_tmb.nic.binary.gwo import GreyWolf
from mmf_tmb.nic.binary.woa import WhaleOptimization
from mmf_tmb.nic.continuous.gsk_cont import ContinuousGSK
from mmf_tmb.nic.continuous.gwo_cont import ContinuousGreyWolf
from mmf_tmb.nic.continuous.pso import ParticleSwarm
from mmf_tmb.nic.random_search import random_search

BINARY = {
    "gwo": GreyWolf,
    "gsk": GainingSharingKnowledge,
    "aco": AntColony,
    "ga": GeneticAlgorithm,
    "woa": WhaleOptimization,
}
CONTINUOUS = {
    "pso": ParticleSwarm,
    "gwo": ContinuousGreyWolf,
    "gsk": ContinuousGSK,
}


def make(name: str, space: SearchSpace, budget: int, seed: int = 0, **params) -> Optimizer:
    if name == "random":
        return random_search(space, budget, seed, **params)
    table = BINARY if space.kind == "binary" else CONTINUOUS
    if name not in table:
        raise KeyError(f"unknown {space.kind} optimiser '{name}'; have {sorted(table)} + random")
    return table[name](space, budget, seed, **params)
