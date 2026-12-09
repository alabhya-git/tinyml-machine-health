"""Health / tier contract (src/inference/health.py; firmware health.cpp is parity-tested separately)."""
import pytest

from src.inference.health import TIERS, HealthParams, HealthTracker, instantaneous_level, tier_of_level, true_level

HP = HealthParams()


@pytest.mark.parametrize("level,tier", [(0.0, "HEALTHY"), (0.149, "HEALTHY"), (0.15, "WATCH"), (0.39, "WATCH"),
                                        (0.40, "WARNING"), (0.69, "WARNING"), (0.70, "CRITICAL"), (1.0, "CRITICAL")])
def test_tier_edges(level, tier):
    assert TIERS[tier_of_level(level, HP)] == tier


def test_known_fault_level_is_severity_and_normal_is_zero():
    assert instantaneous_level(1, 0, 0.55, 1.0, 4.0, HP) == (0.55, False)
    assert instantaneous_level(0, 0, 0.9, 1.0, 4.0, HP) == (0.0, False)  # healthy class ignores the severity head


def test_unknown_condition_is_never_healthy_and_scales_with_score():
    lo, unk = instantaneous_level(0, 0, 0.0, 4.1, 4.0, HP)
    assert unk and lo >= HP.unknown_min_level and tier_of_level(lo, HP) >= 1
    hi, _ = instantaneous_level(0, 0, 0.0, 12.0, 4.0, HP)  # 3x threshold -> full level
    assert hi == pytest.approx(1.0)
    mid, _ = instantaneous_level(0, 0, 0.0, 8.0, 4.0, HP)
    assert lo <= mid <= hi


def test_hysteresis_prevents_flicker():
    ht = HealthTracker(HealthParams(alpha=1.0))  # no smoothing: isolate hysteresis
    assert ht.update(0.42)["tier"] == "WARNING"
    assert ht.update(0.38)["tier"] == "WARNING"   # inside the 0.05 hysteresis band
    assert ht.update(0.34)["tier"] == "WATCH"     # below 0.40 - 0.05
    assert ht.update(0.0)["tier"] == "HEALTHY"


def test_smoothing_and_health_number():
    ht = HealthTracker(HP)
    r = ht.update(1.0)
    assert r["health"] == 0 and r["tier"] == "CRITICAL"
    r = ht.update(0.0)
    assert r["level_smoothed"] == pytest.approx(1.0 - HP.alpha) and r["health"] == round(100 * HP.alpha)


def test_true_level():
    assert true_level("NORMAL", 0.7) == 0.0
    assert true_level("IMBALANCE", 0.43) == 0.43
