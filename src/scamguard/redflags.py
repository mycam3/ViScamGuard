"""Human-readable red flags.

Two uses:
1. A transparent rule baseline (count flags -> score), to show how much the ML
   models add over hand-written rules.
2. Explanations shown to the user next to the model score.

Rules run on `normalize()`d text (lowercase, no diacritics, entities masked).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .text import normalize


@dataclass(frozen=True)
class Flag:
    name: str
    pattern: str
    reason: str
    weight: float = 1.0


FLAGS: list[Flag] = [
    Flag("asks_otp", r"(cung cap|doc|gui|phan hoi|gui lai|cho).{0,30}(otp|ma xac (thuc|minh|nhan)|ma so|day so|ma vua)",
         "Yêu cầu bạn cung cấp/đọc mã OTP hoặc mã xác thực", 2.0),
    Flag("asks_card", r"(so the|cvv|ngay het han|thong tin the|mat khau)", "Hỏi thông tin thẻ hoặc mật khẩu", 1.5),
    Flag("suspicious_link", r"__url_(sus|short)__", "Chứa đường link rút gọn hoặc tên miền lạ", 1.5),
    Flag("any_link", r"__url__", "Chứa đường link không phải tên miền .vn", 0.5),
    Flag("pay_fee", r"(nop|dong|chuyen|thanh toan).{0,25}(phi|thue|coc|bao lanh|tien giu cho)",
         "Đòi nộp phí/cọc/thuế trước để nhận tiền hay quà", 1.5),
    Flag("transfer_to_account", r"(chuyen|hoan tra|hoan lai|tra).{0,40}(so tai khoan|tai khoan|stk)",
         "Yêu cầu chuyển tiền vào một số tài khoản cụ thể", 1.0),
    Flag("safe_account", r"tai khoan (tam giu|an toan)", "Nhắc tới 'tài khoản tạm giữ/an toàn' (chiêu giả cơ quan chức năng)", 2.0),
    Flag("urgency", r"(gap|ngay lap tuc|trong (ngay|24h|48h|hom nay)|truoc __num__ h|se bi (khoa|huy|cuong che|khoi to|phong toa))",
         "Tạo áp lực thời gian hoặc đe dọa khóa tài khoản", 1.0),
    Flag("prize", r"(trung thuong|trung giai|nhan qua|qua tang|tri an|may man)", "Thông báo trúng thưởng/quà tặng", 1.0),
    Flag("easy_money", r"(viec nhe|hoa hong|nhiem vu|thu nhap __money__|loi nhuan|cam ket|khong lo|bonus)",
         "Hứa hẹn tiền dễ kiếm, lợi nhuận cao hoặc hoa hồng", 1.0),
    Flag("authority", r"(cong an|toa an|canh sat|co quan (thue|dieu tra|chuc nang)|trieu tap)",
         "Tự xưng cơ quan chức năng", 1.0),
    Flag("new_number", r"(doi so moi|so moi|muon may|mat dien thoai|dien thoai hu)", "Nói đã đổi số/mượn máy (giả người quen)", 1.0),
    Flag("private_channel", r"(zalo|telegram|ket ban|inbox)", "Kéo sang kênh chat riêng (Zalo/Telegram)", 0.7),
    Flag("secrecy", r"(giu bi mat|dung noi ai|dung goi lai)", "Yêu cầu giữ bí mật, không gọi lại", 1.5),
    Flag("install_app", r"(cai (dat )?(app|ung dung)|tai ung dung|ho tro tu xa)", "Yêu cầu cài ứng dụng lạ", 1.0),
]

# Signals that a message is a genuine *warning* or OTP notice (reduce score).
SAFE_PATTERNS = [
    re.compile(r"khong (bao gio )?(chia se|cung cap|yeu cau)"),
    re.compile(r"(tuyet doi|vui long) khong (chia se|cung cap)"),
    re.compile(r"canh (bao|giac)"),
]

_COMPILED = [(f, re.compile(f.pattern)) for f in FLAGS]


def find_flags(text: str) -> list[Flag]:
    norm = normalize(text)
    return [f for f, rx in _COMPILED if rx.search(norm)]


def rule_score(text: str) -> float:
    """Heuristic score in [0, 1]."""
    norm = normalize(text)
    s = sum(f.weight for f, rx in _COMPILED if rx.search(norm))
    if any(p.search(norm) for p in SAFE_PATTERNS):
        s -= 2.0
    return max(0.0, min(1.0, s / 3.0))
