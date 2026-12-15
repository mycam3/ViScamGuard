import numpy as np

from scamguard.torch_model import Config, TorchScamClassifier, featurize

SCAM = ["cung cap ma otp de nhan thuong", "chuyen tien vao tai khoan tam giu ngay", "nop phi nhan giai thuong xe may",
        "bam link xac minh tai khoan bi khoa", "viec nhe luong cao nhan hoa hong"] * 8
HAM = ["toi nay di an lau khong", "don hang dang duoc giao", "hop nhom luc 3h chieu",
       "me oi con ve tre", "cam on ban da mua hang"] * 8


def test_featurize_is_deterministic():
    cfg = Config()
    assert featurize("Xin chào", cfg) == featurize("Xin chào", cfg)


def test_learns_toy_problem_and_roundtrips(tmp_path):
    m = TorchScamClassifier(Config(epochs=40, n_buckets=2 ** 12, lr=1e-2)).fit(SCAM + HAM, [1] * len(SCAM) + [0] * len(HAM))
    p = m.predict_proba(["cung cap ma otp nhan thuong", "toi nay di an khong"])
    assert p[0] > 0.8 and p[1] < 0.2
    m.save(tmp_path / "m")
    m2 = TorchScamClassifier.load(tmp_path / "m")
    np.testing.assert_allclose(m2.predict_proba(["abc", "cung cap otp"]), m.predict_proba(["abc", "cung cap otp"]), rtol=1e-6)
