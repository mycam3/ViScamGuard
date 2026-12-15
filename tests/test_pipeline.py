import pytest

from scamguard.pipeline import MODELS_DIR, ScamGuard

pytestmark = pytest.mark.skipif(not (MODELS_DIR / "thresholds.json").exists(),
                                reason="run scripts/train_eval.py first")


@pytest.fixture(scope="module")
def guard():
    return ScamGuard()


def test_obvious_scam(guard):
    a = guard.analyze("Chuc mung ban trung thuong xe SH, nop phi ho so 500k tai bit.ly/abc de nhan giai")
    assert a.risk == "lua_dao" and a.red_flags


def test_obvious_legit(guard):
    a = guard.analyze("Tối nay 7h đi ăn lẩu không? Quán cũ nha.")
    assert a.risk == "an_toan"
