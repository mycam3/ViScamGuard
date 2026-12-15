"""Streamlit demo.  Run:  streamlit run app.py"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from scamguard import llm  # noqa: E402
from scamguard.pipeline import ScamGuard  # noqa: E402

st.set_page_config(page_title="ViScamGuard", page_icon="🛡️")
st.title("🛡️ ViScamGuard")
st.caption("Phát hiện tin nhắn SMS lừa đảo tiếng Việt · TF-IDF + PyTorch ensemble · giải thích bằng LLM (tùy chọn)")


@st.cache_resource
def load_guard() -> ScamGuard:
    return ScamGuard()


try:
    guard = load_guard()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

EXAMPLES = {
    "Tự nhập": "",
    "Giả ngân hàng xin OTP": "VBank: He thong dang nang cap, quy khach vui long cung cap ma OTP vua nhan de tranh bi gian doan dich vu.",
    "Việc nhẹ lương cao": "Tuyển CTV làm online tại nhà, mỗi ngày 30 phút, thu nhập 500k/ngày. Liên hệ Zalo 0912345678.",
    "OTP thật (an toàn)": "Mã OTP của bạn là 482913. TUYỆT ĐỐI KHÔNG chia sẻ mã này cho bất kỳ ai.",
    "Tin nhắn bạn bè": "Tối nay 7h đi ăn lẩu không? Quán cũ nha.",
}
choice = st.selectbox("Ví dụ", list(EXAMPLES))
text = st.text_area("Dán tin nhắn cần kiểm tra", value=EXAMPLES[choice], height=120)
use_llm = st.toggle("Giải thích bằng Claude (cần ANTHROPIC_API_KEY)", value=False, disabled=not llm.available())

if st.button("Kiểm tra", type="primary") and text.strip():
    a = guard.analyze(text, use_llm=use_llm)
    label = {"lua_dao": ("🚨 Nguy cơ lừa đảo cao", "error"), "dang_ngo": ("⚠️ Đáng ngờ", "warning"),
             "an_toan": ("✅ Có vẻ an toàn", "success")}[a.risk]
    getattr(st, label[1])(f"{label[0]} — điểm rủi ro {a.score:.2f} (ngưỡng {a.threshold:.2f})")
    c1, c2 = st.columns(2)
    c1.metric("TF-IDF + LogReg", f"{a.model_scores['tfidf_logreg']:.2f}")
    c2.metric("PyTorch fastText", f"{a.model_scores['torch_fasttext']:.2f}")

    if a.llm:
        st.subheader("Giải thích (Claude)")
        for r in a.llm["reasons"]:
            st.write("• " + r)
        st.info(a.llm["advice"])
    else:
        st.subheader("Dấu hiệu phát hiện được")
        if a.red_flags:
            for r in a.red_flags:
                st.write("• " + r)
        else:
            st.write("Không thấy dấu hiệu theo bộ luật.")
        if a.risk != "an_toan":
            st.info("Không bấm link, không cung cấp OTP/mật khẩu, không chuyển tiền. "
                    "Liên hệ ngân hàng/ví qua số tổng đài chính thức để xác minh.")
    with st.expander("Từ khóa đẩy điểm lên (mô hình TF-IDF)"):
        st.write(a.top_terms or "—")

st.divider()
st.caption("Dự án học tập. Dữ liệu: Vietnamese SMS Dataset with Quality Assurance (CC BY 4.0) + dữ liệu tổng hợp. "
           "Không thay thế cảnh báo chính thức từ ngân hàng/cơ quan chức năng.")
