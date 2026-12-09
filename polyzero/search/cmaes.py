"""Thin CMA-ES wrapper (D29): pycma through ask/tell only, so the optimiser can be swapped later.

pycma treats seed 0 / None as "seed from the clock", so the caller's seed is passed as seed + 1.
"""
import warnings

import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # pycma warns that matplotlib (plotting only) is missing
    import cma


class CMAES:
    """Minimise f(x). x0, sigma0 in search units; bounds optional (lower, upper) arrays."""

    def __init__(self, x0, sigma0, seed, popsize=None, bounds=None, tolx=None, tolfun=None,
                 max_evals=None):
        opts = {"seed": int(seed) + 1, "verbose": -9, "verb_log": 0, "verb_disp": 0}
        if popsize:
            opts["popsize"] = int(popsize)
        if bounds is not None:
            opts["bounds"] = [list(np.asarray(bounds[0], float)), list(np.asarray(bounds[1], float))]
        if tolx is not None:
            opts["tolx"] = tolx
        if tolfun is not None:
            opts["tolfun"] = tolfun
        if max_evals is not None:
            opts["maxfevals"] = int(max_evals)
        self.es = cma.CMAEvolutionStrategy(list(np.asarray(x0, float)), float(sigma0), opts)

    @property
    def popsize(self):
        return self.es.popsize

    def ask(self):
        return [np.asarray(x) for x in self.es.ask()]

    def tell(self, xs, values):
        self.es.tell([list(x) for x in xs], [float(v) for v in values])

    def stop(self):
        return bool(self.es.stop())

    @property
    def best(self):
        """(x, f) of the best point evaluated so far."""
        return np.asarray(self.es.result.xbest), float(self.es.result.fbest)


def minimise(f, x0, sigma0, seed, **opts):
    """Run to a stop condition. Returns (best x, best f, evaluations)."""
    es = CMAES(x0, sigma0, seed, **opts)
    evals = 0
    while not es.stop():
        xs = es.ask()
        es.tell(xs, [f(x) for x in xs])
        evals += len(xs)
    x, fx = es.best
    return x, fx, evals
