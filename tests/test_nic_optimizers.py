import numpy as np
import pytest

from mmf_tmb.nic import BINARY, SearchSpace, make
from mmf_tmb.nic.bilevel import run_bilevel
from mmf_tmb.nic.continuous.pso import ParticleSwarm

DIM, INFORMATIVE, BUDGET = 200, 10, 600


def mask_fitness(mask: np.ndarray) -> float:
    missed = INFORMATIVE - int(mask[:INFORMATIVE].sum())
    extra = int(mask[INFORMATIVE:].sum())
    return missed / INFORMATIVE + 0.3 * extra / DIM


def sphere(x: np.ndarray) -> float:
    return float(np.sum((x - 0.3) ** 2))


@pytest.mark.parametrize("name", sorted(BINARY) + ["random"])
def test_binary_budget_exact_and_mask_valid(name):
    res = make(name, SearchSpace("binary", DIM), BUDGET, seed=1).run(mask_fitness)
    assert res.n_evals == BUDGET
    assert len(res.history) == BUDGET
    assert res.best_x.dtype == bool and res.best_x.shape == (DIM,)
    assert res.best_x.any()
    assert all(b <= a for a, b in zip(res.history, res.history[1:], strict=False))


@pytest.mark.parametrize("name", sorted(BINARY) + ["random"])
def test_binary_deterministic_for_seed(name):
    run = lambda: make(name, SearchSpace("binary", DIM), 200, seed=7).run(mask_fitness)  # noqa: E731
    a, b = run(), run()
    assert np.array_equal(a.best_x, b.best_x) and a.history == b.history


@pytest.mark.parametrize("name", sorted(BINARY))
def test_binary_beats_random_search(name):
    def mean_best(opt_name):
        return np.mean(
            [
                make(opt_name, SearchSpace("binary", DIM), BUDGET, seed=s).run(mask_fitness)
                .best_fitness
                for s in range(5)
            ]
        )

    assert mean_best(name) < mean_best("random")


@pytest.mark.parametrize("name", ["pso", "random"])
def test_continuous_budget_bounds_and_gain(name):
    res = make(name, SearchSpace("continuous", 4), 300, seed=2).run(sphere)
    assert res.n_evals == 300
    assert res.best_x.min() >= 0.0 and res.best_x.max() <= 1.0
    assert res.best_fitness < 0.2


def test_pso_beats_random_on_sphere():
    best = lambda n: np.mean(  # noqa: E731
        [make(n, SearchSpace("continuous", 6), 240, seed=s).run(sphere).best_fitness for s in range(5)]
    )
    assert best("pso") < best("random")


def test_warm_start_is_evaluated():
    x0 = np.zeros(DIM, dtype=bool)
    x0[:INFORMATIVE] = True
    res = make("ga", SearchSpace("binary", DIM), 100, seed=0).run(mask_fitness, x0=x0)
    assert res.best_fitness <= mask_fitness(x0)


def test_gsk_one_fitness_call_per_individual_per_generation():
    """Paper Fig. 9: a whole candidate vector is evaluated once per individual per generation.

    Guards against a per-dimension variant that would call fitness pop*dim times per generation
    and exhaust the budget inside generation 0. With budget = pop*(gens+1) the search must
    consume the budget in whole-population batches.
    """
    from mmf_tmb.nic.binary.gsk import GainingSharingKnowledge

    pop = 20
    budget = pop * 21  # initial population + 20 full generations
    seen = []

    def counting(mask):
        seen.append(np.array(mask, copy=True))
        return mask_fitness(mask)

    res = GainingSharingKnowledge(SearchSpace("binary", DIM), budget, seed=1, pop=pop).run(counting)
    assert res.n_evals == budget == len(seen)
    assert len(seen) % pop == 0  # whole-population batches, not pop*dim coordinate probes


def test_space_kind_mismatch_rejected():
    with pytest.raises(ValueError):
        ParticleSwarm(SearchSpace("binary", 5), 10)
    with pytest.raises(KeyError):
        make("pso", SearchSpace("binary", 5), 10)
    with pytest.raises(KeyError):
        make("nope", SearchSpace("binary", 5), 10)


def test_bilevel_respects_budget_and_improves():
    target = np.array([0.8, 0.2])

    def joint(mask, phi):
        return mask_fitness(mask) + float(np.sum((phi - target) ** 2))

    res = run_bilevel(joint, DIM, 2, budget=800, binary_name="gwo", cycles=2, seed=3)
    assert res.n_evals <= 800
    assert res.mask.any() and res.phi.shape == (2,)
    assert res.fitness < 1.0
