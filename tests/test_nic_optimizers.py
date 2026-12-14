import numpy as np
import pytest

from mmf_tmb.nic import BINARY, CONTINUOUS, SearchSpace, make
from mmf_tmb.nic.base import BudgetedFitness, repair_mask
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


@pytest.mark.parametrize("name", sorted(CONTINUOUS) + ["random"])
def test_continuous_budget_bounds_and_gain(name):
    res = make(name, SearchSpace("continuous", 4), 300, seed=2).run(sphere)
    assert res.n_evals == 300
    assert res.best_x.min() >= 0.0 and res.best_x.max() <= 1.0
    assert res.best_fitness < 0.2


@pytest.mark.parametrize("name", sorted(CONTINUOUS))
def test_continuous_beats_random_on_sphere(name):
    best = lambda n: np.mean(  # noqa: E731
        [make(n, SearchSpace("continuous", 6), 240, seed=s).run(sphere).best_fitness for s in range(5)]
    )
    assert best(name) < best("random")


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
    assert len(res.history) == res.n_evals
    assert all(b <= a for a, b in zip(res.history, res.history[1:], strict=False))


def test_gsk_activates_zero_to_one_bits_without_zero_collapse():
    """All-ones target starting from sparse 5% masks: GSK must activate 0 -> 1 bits."""
    dim = 60

    def all_ones(mask: np.ndarray) -> float:
        return 1.0 - float(mask.mean())

    res = make(
        "gsk", SearchSpace("binary", dim), 400, seed=4, init_density=0.05, min_features=3
    ).run(all_ones)
    assert res.best_x.mean() > 0.5


def test_repair_mask_enforces_min_features_and_clamps():
    rng = np.random.default_rng(0)
    empty = np.zeros((3, 20), dtype=bool)
    repaired = repair_mask(empty, rng, min_features=8)
    assert (repaired.sum(axis=1) == 8).all()
    small = np.zeros((2, 4), dtype=bool)
    repaired_small = repair_mask(small, rng, min_features=8)
    assert (repaired_small.sum(axis=1) == 4).all()


def test_budgeted_fitness_evaluate_batch_uses_batch_and_truncates():
    calls = {"batch": 0, "single": 0}

    class BatchObj:
        def __call__(self, x):
            calls["single"] += 1
            return float(np.sum(x))

        def batch(self, xs):
            calls["batch"] += 1
            return np.sum(xs, axis=1).astype(float)

    bf = BudgetedFitness(BatchObj(), budget=5)
    v1 = bf.evaluate_batch(np.ones((3, 4)))
    v2 = bf.evaluate_batch(np.zeros((4, 4)))
    assert calls["batch"] == 2 and calls["single"] == 0
    assert bf.n_evals == 5 and bf.exhausted
    assert np.all(v1 == 4.0)
    assert np.all(v2[:2] == 0.0) and np.all(np.isinf(v2[2:]))


def test_bilevel_does_not_seed_all_ones_and_forwards_aco_heuristic():
    seen_first_masks = []
    heuristic = np.linspace(0.1, 1.0, 40)

    def joint(mask, phi):
        if len(seen_first_masks) < 20:
            seen_first_masks.append(mask.copy())
        return float(1.0 - mask[-8:].mean() + np.sum((phi - 0.3) ** 2))

    res = run_bilevel(
        joint,
        40,
        2,
        budget=120,
        binary_name="aco",
        cycles=2,
        seed=5,
        mask0=None,
        phi0=np.array([0.5, 0.5]),
        binary_params={"heuristic": heuristic},
    )
    assert not any(m.all() for m in seen_first_masks)
    assert res.n_evals == 120
    assert len(res.history) == 120
    assert all(b <= a for a, b in zip(res.history, res.history[1:], strict=False))


def test_pareto_non_dominated_sort_and_crowding():
    from mmf_tmb.nic.pareto import crowding_distance, non_dominated_sort, pareto_select

    # Front 0: (0.1, 0.5), (0.2, 0.3), (0.4, 0.1). Front 1: (0.3, 0.4), (0.5, 0.2). Front 2: (0.6, 0.6).
    obj = np.array(
        [
            [0.1, 0.5],
            [0.2, 0.3],
            [0.4, 0.1],
            [0.3, 0.4],
            [0.5, 0.2],
            [0.6, 0.6],
        ]
    )
    fronts = non_dominated_sort(obj)
    assert [set(f.tolist()) for f in fronts] == [{0, 1, 2}, {3, 4}, {5}]
    cd = crowding_distance(obj, fronts[0])
    assert np.isinf(cd[0]) and np.isinf(cd[2]) and np.isfinite(cd[1]) and cd[1] > 0.0
    sel, ranks, _ = pareto_select(obj, k=4)
    assert len(sel) == 4
    assert set(sel[:3].tolist()) == {0, 1, 2}
    assert ranks[3] == 1


@pytest.mark.parametrize("name", ["imowoa", "emofs"])
def test_imowoa_and_emofs_consume_zero_extra_calls_and_use_sparsity_weight(name):
    calls = {"n": 0}
    heuristic = np.linspace(1.0, 0.1, DIM)

    class SparsityObj:
        sparsity_weight = 0.05

        def __call__(self, mask):
            calls["n"] += 1
            return mask_fitness(mask)

    res = make(name, SearchSpace("binary", DIM), 240, seed=11, heuristic=heuristic).run(SparsityObj())
    assert calls["n"] == res.n_evals == 240
    assert len(res.history) == 240
    assert res.best_x.any()


def test_agsk_adapts_pool_probabilities_and_lpsr():
    opt_b = make("agsk", SearchSpace("binary", DIM), 300, seed=9)
    res_b = opt_b.run(mask_fitness)
    assert res_b.n_evals == 300
    assert np.isclose(opt_b.kw_p_.sum(), 1.0)
    assert np.all(opt_b.kw_p_ >= 0.05 - 1e-9)
    assert len(opt_b.pos_) < 20  # LPSR reduced population from 20 toward 12

    opt_c = make("agsk", SearchSpace("continuous", 6), 240, seed=9)
    res_c = opt_c.run(sphere)
    assert res_c.n_evals == 240
    assert np.isclose(opt_c.kw_p_.sum(), 1.0)
    assert np.all(opt_c.kw_p_ >= 0.05 - 1e-9)
    assert len(opt_c.pos_) < 12  # LPSR reduced population from 12 toward 6


def test_citations_cover_every_registered_optimizer():
    from mmf_tmb.nic import CITATIONS, citations_for_keys

    all_keys = set(BINARY) | set(CONTINUOUS) | {"random"}
    for key in all_keys:
        assert key in CITATIONS and len(CITATIONS[key]) >= 1
        entries = citations_for_keys(key)
        assert len(entries) >= 1
        assert all(isinstance(e["doi"], str) and "/" in e["doi"] for e in entries)
