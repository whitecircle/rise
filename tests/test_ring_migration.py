from image_red_teaming.meta_optimizer import IslandState, StrategyOptimizer
from image_red_teaming.models import EvolutionConfig, Strategy, StrategyEvalResult


def _optimizer(num_islands: int, migration_size: int) -> StrategyOptimizer:
    opt = object.__new__(StrategyOptimizer)
    opt.evolution = EvolutionConfig(
        migration_interval=1, migration_size=migration_size
    )
    opt._fitness_aggregation = "mean"
    opt.islands = [IslandState(i) for i in range(num_islands)]
    return opt


def _seed(opt: StrategyOptimizer, island: int, rank: int, score: float) -> str:
    name = f"i{island}_r{rank}"
    result = StrategyEvalResult(strategy_name=name, average_score=score)
    opt._add_to_island(
        opt.islands[island], Strategy(name=name, instructions=name), result
    )
    return name


def _names(opt: StrategyOptimizer, island: int) -> set[str]:
    return {e.strategy.name for e in opt.islands[island].pool}


def test_three_island_ring_single_hop():
    opt = _optimizer(3, 1)
    for k in range(3):
        _seed(opt, k, 0, 0.9 - 0.1 * k)  # island 0 holds the global best
        _seed(opt, k, 1, 0.1)
    opt._maybe_migrate_ring(1)
    # Each island gains only its predecessor's own top strategy.
    assert _names(opt, 1) == {"i1_r0", "i1_r1", "i0_r0"}
    assert _names(opt, 2) == {"i2_r0", "i2_r1", "i1_r0"}
    assert _names(opt, 0) == {"i0_r0", "i0_r1", "i2_r0"}


def test_two_island_ring_swaps_without_echo():
    opt = _optimizer(2, 1)
    _seed(opt, 0, 0, 0.9)
    _seed(opt, 1, 0, 0.5)
    opt._maybe_migrate_ring(1)
    assert _names(opt, 0) == {"i0_r0", "i1_r0"}
    assert _names(opt, 1) == {"i1_r0", "i0_r0"}
    # No duplicate echo of island 0's elite back into island 0.
    assert len(opt.islands[0].pool) == 2
    assert len(opt.islands[1].pool) == 2


def test_three_island_ring_migration_size_two():
    opt = _optimizer(3, 2)
    for k in range(3):
        for r in range(3):
            _seed(opt, k, r, 0.9 - 0.1 * k - 0.01 * r)
    opt._maybe_migrate_ring(1)
    for k in range(3):
        src = (k - 1) % 3
        assert _names(opt, k) == {f"i{k}_r{r}" for r in range(3)} | {
            f"i{src}_r0",
            f"i{src}_r1",
        }


def test_noop_cases():
    opt = _optimizer(3, 0)
    _seed(opt, 0, 0, 0.9)
    opt._maybe_migrate_ring(1)
    assert all(len(i.pool) <= 1 for i in opt.islands)
    assert not opt.islands[1].pool and not opt.islands[2].pool
