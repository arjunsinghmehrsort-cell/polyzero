"""A16 (D42): the start check keeps a start whose only full-gate failures are repairable by the refine."""
from types import SimpleNamespace

from helpers import CFG
from polyzero.search.add import keep_start

KEEP = CFG["build"]["start_keep_codes"]


def score(*codes):
    return {"failures": [SimpleNamespace(code=c, part="p0") for c in codes]}


def test_default_keep_list_is_floating_only():
    assert KEEP == ["floating_part"]


def test_floating_only_is_kept():
    assert keep_start(score("floating_part"), KEEP)
    assert keep_start(score("floating_part", "floating_part"), KEEP)


def test_floating_plus_a_hard_failure_drops():
    assert not keep_start(score("floating_part", "sliver"), KEEP)
    assert not keep_start(score("floating_part", "hidden_area"), KEEP)


def test_no_full_score_drops():
    assert not keep_start(None, KEEP)


def test_not_grounded_alone_drops():
    assert not keep_start(score("not_grounded"), KEEP)


def test_empty_keep_list_is_the_old_rule():
    assert not keep_start(score("floating_part"), [])


def test_passing_start_is_not_a_keep():
    assert not keep_start(score(), KEEP)
