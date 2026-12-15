"""Vietnamese text normalisation shared by every model.

Real SMS in Vietnam are often written without diacritics ("tai khoan" instead of
"tài khoản") or with teencode ("ko", "dc", "ck"). We therefore map everything to
a lowercase, diacritic-free form and replace volatile entities (URLs, phone
numbers, amounts) with placeholder tokens so the model learns *patterns*
("there is a suspicious link") rather than specific values.
"""
from __future__ import annotations

import re
import unicodedata

_URL_RE = re.compile(
    r"(?:https?://|www\.)\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|vn|net|org|top|xyz|cc|vip|info|online|site|ly|id|me|io)(?:/\S*)?",
    re.IGNORECASE,
)
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)\d{9,10}(?!\d)")
_MONEY_RE = re.compile(
    r"\d[\d.,]*\s*(?:k|nghin|nghìn|tr|trieu|triệu|ty|tỷ|d|đ|vnd|dong|đồng)\b", re.IGNORECASE
)
_LONGNUM_RE = re.compile(r"\d{6,}")
_NUM_RE = re.compile(r"\d+")
_SUSPICIOUS_TLDS = (".top", ".xyz", ".cc", ".vip", ".info", ".online", ".site")
_SHORTENERS = ("bit.ly", "tinyurl", "cutt.ly", "s.id")

TEENCODE = {
    "ko": "khong", "k": "khong", "hok": "khong", "kg": "khong",
    "dc": "duoc", "đc": "duoc", "j": "gi", "ck": "chuyen khoan", "tk": "tai khoan",
    "stk": "so tai khoan", "mk": "mat khau", "sdt": "so dien thoai", "dt": "dien thoai",
    "a": "anh", "e": "em", "b": "ban", "vs": "voi", "r": "roi", "ns": "noi",
}


def strip_diacritics(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFD", text)
    return "".join(c for c in nfkd if unicodedata.category(c) != "Mn")


def url_kind(url: str) -> str:
    u = re.sub(r"^(https?://|www\.)", "", url.lower())
    host = u.split("/")[0]
    if any(s in u for s in _SHORTENERS):
        return "__url_short__"
    if any(host.endswith(t) for t in _SUSPICIOUS_TLDS):
        return "__url_sus__"
    if host.endswith(".vn"):
        return "__url_vn__"
    return "__url__"


# The real dataset is already anonymised with placeholders like [MONEY], [NUMBER].
# Map them to the same tokens our own masking produces so both sources agree.
_PLACEHOLDER_RE = re.compile(r"\[([A-Z_]+)\]")
_PLACEHOLDER_MAP = {"MONEY": " __money__ ", "NUMBER": " __num__ ", "DATE": " __num__ ", "TIME": " __num__ ",
                    "POINT": " __num__ ", "NAME": " __name__ ", "URL": " __url__ "}


def _placeholder(m: re.Match) -> str:
    return _PLACEHOLDER_MAP.get(m.group(1), " " + m.group(1).lower() + " ")


def normalize(text: str) -> str:
    """Lowercase, remove diacritics, mask entities, expand teencode."""
    text = unicodedata.normalize("NFC", text)
    text = _PLACEHOLDER_RE.sub(_placeholder, text)
    text = _URL_RE.sub(lambda m: f" {url_kind(m.group(0))} ", text)
    text = _PHONE_RE.sub(" __num__ ", text)
    text = _MONEY_RE.sub(" __money__ ", text)
    text = _LONGNUM_RE.sub(" __num__ ", text)
    text = _NUM_RE.sub(" __num__ ", text)
    text = strip_diacritics(text.lower())
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = [TEENCODE.get(t, t) for t in text.split()]
    return " ".join(tokens)


def tokenize(text: str) -> list[str]:
    return normalize(text).split()
