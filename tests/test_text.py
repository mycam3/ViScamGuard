from scamguard.text import normalize, strip_diacritics, url_kind


def test_strip_diacritics():
    assert strip_diacritics("Đăng nhập tài khoản") == "Dang nhap tai khoan"


def test_same_form_with_and_without_diacritics():
    assert normalize("Chuyển khoản ngay") == normalize("chuyen khoan ngay")


def test_teencode_expanded():
    assert normalize("ko dc ck") == "khong duoc chuyen khoan"


def test_entities_masked():
    n = normalize("Goi 0912345678, nop 500k tai bit.ly/abc")
    assert "__num__" in n and "__money__" in n and "__url_short__" in n
    assert "0912345678" not in n


def test_dataset_placeholders_map_to_same_tokens():
    assert normalize("nop [MONEY] goi [NUMBER]") == normalize("nop 500k goi 0912345678")


def test_url_kind():
    assert url_kind("http://vbank-xacminh.top") == "__url_sus__"
    assert url_kind("https://vbank.com.vn/uudai") == "__url_vn__"
    assert url_kind("https://bit.ly/x") == "__url_short__"
