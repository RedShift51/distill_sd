import pytest

from vdbench import cost


def test_ledger_accumulates_and_survives_reopen(tmp_path):
    p = tmp_path / "l.csv"
    assert cost.read_total(p) == 0.0
    cost.add(p, "a", 100, usd_per_s=0.01)
    t = cost.add(p, "b", 50, usd_per_s=0.01)
    assert t == pytest.approx(1.5) and cost.read_total(p) == pytest.approx(1.5)


def test_check_warns_and_refuses(tmp_path):
    p = tmp_path / "l.csv"
    cost.add(p, "a", 1000, usd_per_s=0.02)                      # $20
    assert cost.check(p, 1.0, budget=40, warn=25) == "ok"
    assert cost.check(p, 6.0, budget=40, warn=25) == "warn"
    with pytest.raises(RuntimeError):
        cost.check(p, 21.0, budget=40, warn=25)


def test_check_on_missing_ledger_uses_only_planned(tmp_path):
    assert cost.check(tmp_path / "none.csv", 5.0) == "ok"
