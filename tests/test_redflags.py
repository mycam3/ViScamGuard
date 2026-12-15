from scamguard.redflags import find_flags, rule_score


def test_otp_request_is_flagged():
    names = {f.name for f in find_flags("Vui long cung cap ma OTP vua nhan de huy giao dich")}
    assert "asks_otp" in names


def test_genuine_otp_notice_scores_low():
    assert rule_score("Mã OTP của bạn là 123456. TUYỆT ĐỐI KHÔNG chia sẻ mã này cho bất kỳ ai.") == 0.0


def test_fake_authority_scores_high():
    assert rule_score("Cong an yeu cau chuyen tien vao tai khoan tam giu, giu bi mat") >= 0.99
