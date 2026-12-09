"""The CMA-ES wrapper solves standard 10-D test functions and is deterministic per seed."""
import numpy as np

from polyzero.search.cmaes import CMAES, minimise


def sphere(x):
    return float((x ** 2).sum())


def ellipsoid(x):
    return float(sum(1e4 ** (i / (len(x) - 1)) * v * v for i, v in enumerate(x)))


def rosenbrock(x):
    return float(sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def test_solves_sphere_ellipsoid_rosenbrock():
    for f, x_star in ((sphere, np.zeros(10)), (ellipsoid, np.zeros(10)), (rosenbrock, np.ones(10))):
        x, fx, evals = minimise(f, np.full(10, 0.5), 0.5, seed=0, max_evals=40000, tolfun=1e-12)
        assert fx < 1e-6 and np.abs(x - x_star).max() < 1e-2, (f.__name__, fx, evals)


def test_same_seed_same_result_and_seed_zero_is_not_the_clock():
    a = minimise(rosenbrock, np.zeros(5), 0.3, seed=0, max_evals=2000)
    b = minimise(rosenbrock, np.zeros(5), 0.3, seed=0, max_evals=2000)
    c = minimise(rosenbrock, np.zeros(5), 0.3, seed=1, max_evals=2000)
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]
    assert not np.array_equal(a[0], c[0])


def test_bounds_are_respected():
    es = CMAES(np.zeros(3), 1.0, seed=0, bounds=(np.full(3, -0.1), np.full(3, 0.1)))
    for _ in range(5):
        xs = es.ask()
        assert all((np.abs(x) <= 0.1 + 1e-12).all() for x in xs)
        es.tell(xs, [sphere(x - 1) for x in xs])
