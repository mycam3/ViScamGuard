"""Synthetic Vietnamese SMS generator.

All brand names, domains, phone numbers and amounts are FICTIONAL. The goal is
to imitate the *patterns* of common scam messages in Vietnam (fake OTP requests,
fake prizes, "easy job" tasks, fake authorities, ...) and of normal messages
(real OTP notices, balance alerts, promotions, personal chats), not to copy any
real organisation's messages.

Templates are split into train/test *by template id* so that the test set only
contains wordings the model has never seen. This avoids the classic leakage
problem where a model memorises templates and reports ~100% accuracy.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

from .text import strip_diacritics

BANKS = ["VBank", "TBank", "SaoViet Bank", "Ngân hàng Phương Nam Số", "NH An Phú", "HBank"]
WALLETS = ["ví ViPay", "ví PayGo", "ví MiniPay"]
NAMES = ["Lan", "Minh", "Hùng", "Trang", "Tuấn", "Ngọc", "Bảo", "Hà", "Phúc", "Linh"]
SHOPS = ["Shop Hoa Mai", "TiemBanh24", "Cửa hàng Xanh", "NhaThuoc An Tâm", "Siêu thị Mini 88"]
CARRIERS = ["nhà mạng VTel", "nhà mạng MobiX", "nhà mạng VinaZ"]
SCAM_TLDS = [".top", ".xyz", ".cc", ".vip", ".info", ".online", ".site"]
SCAM_WORDS = ["xacminh", "baomat", "hotro", "capnhat", "nhanthuong", "login", "secure", "kyc"]
SHORTENERS = ["bit.ly", "tinyurl.com", "cutt.ly", "s.id"]


def _slug(name: str) -> str:
    return strip_diacritics(name).lower().replace(" ", "").replace("nganhang", "nh")


def scam_url(rng: random.Random, brand: str) -> str:
    style = rng.random()
    if style < 0.35:
        return f"https://{rng.choice(SHORTENERS)}/{''.join(rng.choices('abcdefghkmnpqrstuvwxyz23456789', k=6))}"
    if style < 0.7:
        return f"http://{_slug(brand)}-{rng.choice(SCAM_WORDS)}{rng.choice(SCAM_TLDS)}"
    return f"{rng.choice(SCAM_WORDS)}-{_slug(brand)}{rng.randint(1, 99)}{rng.choice(SCAM_TLDS)}/dangnhap"


def legit_url(rng: random.Random, brand: str) -> str:
    return f"https://{_slug(brand)}.com.vn" + rng.choice(["", "/uudai", "/hotro", "/khuyenmai"])


def money(rng: random.Random, lo: int = 1, hi: int = 50) -> str:
    v = rng.randint(lo, hi)
    style = rng.random()
    if style < 0.3:
        return f"{v * 100}k"
    if style < 0.6:
        return f"{v * 100_000:,}".replace(",", ".") + "đ"
    if style < 0.8:
        return f"{v * 100_000:,} VND".replace(",", ".")
    return f"{v/10:g} triệu" if v % 10 else f"{v//10} triệu"


def phone(rng: random.Random) -> str:
    return "0" + rng.choice(["3", "5", "7", "8", "9"]) + "".join(rng.choices("0123456789", k=8))


def slots(rng: random.Random) -> dict:
    bank = rng.choice(BANKS)
    return {
        "bank": bank,
        "wallet": rng.choice(WALLETS),
        "url": scam_url(rng, bank),
        "lurl": legit_url(rng, bank),
        "money": money(rng),
        "small": money(rng, 1, 5),
        "big": money(rng, 30, 99),
        "otp": "".join(rng.choices("0123456789", k=6)),
        "phone": phone(rng),
        "name": rng.choice(NAMES),
        "shop": rng.choice(SHOPS),
        "carrier": rng.choice(CARRIERS),
        "code": "".join(rng.choices("ABCDEFGHKLMNPQRSTUVXY0123456789", k=8)),
        "acct": "".join(rng.choices("0123456789", k=rng.randint(9, 13))),
        "hour": f"{rng.randint(7, 21)}h{rng.choice(['', '00', '15', '30', '45'])}",
        "date": f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}",
        "pct": str(rng.choice([3, 5, 8, 10, 15, 20, 30])),
        "bal": f"{rng.randint(1, 999) * 10_000:,}".replace(",", "."),
    }


# label 1 = scam, 0 = legit. Each list: the LAST 2 templates are held out for test.
SCAM_TEMPLATES: dict[str, list[str]] = {
    "otp_request": [
        "{bank} thông báo: Hệ thống đang nâng cấp, quý khách vui lòng cung cấp mã OTP vừa nhận để tránh bị gián đoạn dịch vụ.",
        "Chào anh/chị, em là nhân viên {bank}. Tài khoản của anh/chị đang có giao dịch lạ, vui lòng đọc mã OTP để em hủy giao dịch giúp ạ.",
        "[{wallet}] Bạn vừa nhận được một mã xác thực, hãy gửi lại mã này cho tổng đài {phone} để hoàn tất nhận tiền hoàn.",
        "Ban da duoc nang han muc the tin dung. Vui long phan hoi ma OTP de kich hoat han muc moi trong ngay.",
        "Để nhận khoản hoàn tiền {money}, chị đọc giúp em dãy số 6 chữ số vừa gửi về máy nhé, hệ thống cần xác nhận chủ tài khoản.",
        "Shop đã chuyển nhầm tiền hoàn cho bạn, bạn gửi lại mã OTP ngân hàng vừa nhận để shop hủy lệnh giúp nha, gấp lắm.",
    ],
    "phishing_link": [
        "{bank}: Tài khoản của quý khách sẽ bị KHÓA sau 24h do chưa cập nhật CCCD gắn chip. Cập nhật ngay tại {url}",
        "[CANH BAO] Tai khoan {bank} cua ban dang dang nhap tren thiet bi la. Neu khong phai ban, bam {url} de bao ve tai khoan.",
        "{wallet}: Giao dịch {money} của bạn đang bị treo. Xác minh danh tính tại {url} để nhận lại tiền.",
        "Quý khách có điểm thưởng sắp hết hạn, quy đổi ngay tại {url} trước 23h59 hôm nay.",
        "Theo quy định mới, tài khoản chưa xác thực sinh trắc học sẽ bị tạm ngưng. Xác thực khuôn mặt online tại {url}",
        "Mật khẩu internet banking của bạn sẽ hết hiệu lực hôm nay. Đổi mật khẩu tại đường link {url} để tiếp tục sử dụng.",
    ],
    "fake_prize": [
        "Chúc mừng thuê bao {phone} đã trúng thưởng xe máy SH trong chương trình tri ân khách hàng. Vui lòng nộp phí hồ sơ {small} để nhận giải.",
        "Chuc mung ban da trung thuong iPhone 16 Pro Max tu chuong trinh quay so {wallet}. Truy cap {url} de nhan qua.",
        "[TRI ÂN] Bạn là khách hàng may mắn nhận {big}. Liên hệ Zalo {phone} để làm thủ tục nhận thưởng.",
        "Số điện thoại của bạn được chọn nhận quà tặng trị giá {big}. Chỉ cần thanh toán phí vận chuyển {small} khi nhận.",
        "Bạn đã trúng giải nhì vòng quay may mắn! Để nhận {big} vui lòng chuyển khoản thuế thu nhập {small} vào STK {acct}.",
        "Thông báo trúng thưởng: Khách hàng {name} nhận được 1 sổ tiết kiệm {big}. Kích hoạt nhận giải tại {url} trong 48h.",
    ],
    "job_task": [
        "Tuyển CTV làm online tại nhà, mỗi ngày 30 phút, thu nhập {money}/ngày, không cần kinh nghiệm. Liên hệ Zalo {phone}.",
        "Viec nhe luong cao: like video, tha tim san pham, nhan hoa hong {pct}% ngay lap tuc. Nhan tin {phone} de nhan nhiem vu.",
        "Chào bạn, bên mình cần người làm nhiệm vụ đơn hàng, nạp {small} hoàn ngay {money}. Làm càng nhiều hưởng càng cao.",
        "Tuyển nhân viên đánh giá sản phẩm sàn TMĐT, lương {big}/tháng, chỉ cần điện thoại. Đăng ký tại {url}",
        "Bạn ơi mình là bên tuyển dụng, bạn hoàn thành 3 nhiệm vụ nạp tiền để mở khóa hoa hồng {pct}%, rút được ngay nhé.",
        "Cơ hội việc làm part-time: chốt đơn hộ shop, được hoàn vốn + {pct}% hoa hồng mỗi đơn. Inbox {phone} nhận việc ngay.",
    ],
    "fake_authority": [
        "Công an quận thông báo: Anh/chị có liên quan đến đường dây rửa tiền, yêu cầu chuyển {big} vào tài khoản tạm giữ {acct} để phục vụ điều tra.",
        "Toa an nhan dan thong bao ban co giay trieu tap. Lien he can bo {phone} trong ngay neu khong se bi cuong che.",
        "Cơ quan thuế: Mã số thuế của bạn có khoản nợ {money}, nộp ngay tại {url} để tránh bị phong tỏa tài khoản.",
        "Chúng tôi là Cục cảnh sát, số CCCD của bạn đã bị dùng để mở tài khoản phạm pháp. Giữ bí mật và cài ứng dụng tại {url} để xác minh.",
        "Thông báo từ cơ quan điều tra: Bạn cần kê khai tài sản và chuyển toàn bộ số dư sang tài khoản an toàn {acct} do cán bộ chỉ định.",
        "Bạn có bưu phẩm chứa hàng cấm gửi từ nước ngoài, cơ quan chức năng yêu cầu bạn liên hệ {phone} và nộp tiền bảo lãnh {money}.",
    ],
    "loan_scam": [
        "Hỗ trợ vay nhanh {big} chỉ cần CCCD, không thẩm định, giải ngân trong 15 phút. Liên hệ {phone}.",
        "Ho so vay cua ban da duoc duyet {big}. Vui long chuyen phi bao hiem khoan vay {small} de giai ngan.",
        "Vay tiền online lãi 0% tháng đầu, nợ xấu vẫn vay được. Đăng ký tại {url}",
        "Khoản vay của bạn bị đóng băng do sai số tài khoản, nộp {small} phí mở khóa để nhận tiền ngay hôm nay.",
        "Bạn được cấp hạn mức vay {big} không cần chứng minh thu nhập. Cài app tại {url} và điền thông tin thẻ để nhận tiền.",
        "Giải ngân thất bại! Bạn cần chuyển {small} để chứng minh năng lực tài chính, tiền sẽ được hoàn lại cùng khoản vay.",
    ],
    "delivery_scam": [
        "Bưu cục: Đơn hàng của bạn không thể giao do sai địa chỉ. Cập nhật lại và thanh toán phí {small} tại {url}",
        "Giao hang that bai lan 2, kien hang se bi huy. Xac nhan dia chi tai {url}",
        "Shipper đây, đơn của chị có phí đồng kiểm {small}, chị chuyển khoản vào STK {acct} để em giao nha.",
        "Thông báo hải quan: Kiện hàng quốc tế của bạn đang bị giữ, nộp phí thông quan {money} tại {url} để nhận hàng.",
        "Đơn hàng {code} giao không thành công, bạn có 1 khoản bồi thường {money}. Bấm {url} để nhận tiền.",
        "Kiện hàng của bạn đang tạm giữ tại kho vì thiếu phí lưu kho {small}. Quét mã QR trong link {url} để thanh toán.",
    ],
    "relative_emergency": [
        "Mẹ ơi con đổi số mới, con đang cần gấp {money} đóng tiền viện phí, mẹ chuyển vào STK {acct} giúp con nhé.",
        "Anh oi em la ban cua {name}, {name} bi tai nan dang cap cuu, can chuyen gap {money} vao tai khoan benh vien {acct}.",
        "Bạn ơi mình {name} đây, mình bị kẹt tiền chút, cho mình mượn {money} chuyển vào tài khoản này {acct}, mai mình trả liền.",
        "Chào phụ huynh, con anh/chị bị ngã ở trường đang cấp cứu, cần đóng {big} gấp, chuyển cho bác sĩ theo số {phone}.",
        "Em là {name} nè, đt em hư nên mượn máy bạn nhắn, anh chuyển giúp em {money} vào stk {acct} nha, gấp lắm.",
        "Con bị công an giữ do đánh nhau, cần {big} để nộp phạt, bố mẹ đừng gọi lại, chuyển vào {acct} ngay.",
    ],
    "investment": [
        "Đầu tư tiền ảo cùng chuyên gia, lợi nhuận {pct}%/ngày, cam kết không lỗ. Tham gia nhóm Telegram qua {url}",
        "Tham gia san giao dich quoc te, nap {money} nhan ngay bonus 100%, rut ve tai khoan trong 5 phut.",
        "Nhóm đầu tư chứng khoán VIP, thầy hướng dẫn chốt lời {pct}% mỗi tuần. Nạp vốn tối thiểu {money}.",
        "Gửi tiết kiệm online lãi suất {pct}%/tháng, rút bất cứ lúc nào. Đăng ký tại {url}",
        "Ứng dụng đầu tư vàng 4.0, đầu tư {small} nhận về {money} sau 3 ngày. Bảo đảm 100% không rủi ro.",
        "Cơ hội làm giàu: góp vốn dự án nhận lãi {pct}% mỗi tháng, giới thiệu thêm người được hoa hồng. Liên hệ {phone}.",
    ],
    "wrong_transfer": [
        "Chị ơi em lỡ chuyển nhầm {money} vào tài khoản của chị, chị chuyển lại giúp em vào STK {acct} nhé, em cảm ơn.",
        "Ban vua nhan duoc {money} chuyen nham. Vui long hoan tra vao tai khoan {acct} trong 24h neu khong se bi khoi to.",
        "Mình chuyển nhầm tiền cho bạn, bạn không cần trả mình, trả trực tiếp cho bên công ty tài chính số {acct} giúp mình.",
        "Khoản tiền {money} bạn nhận được là khoản vay giải ngân nhầm, hãy chuyển lại tài khoản {acct} để không bị tính lãi phạt.",
        "Em chuyển khoản nhầm, anh hoàn lại giúp em qua link {url} cho nhanh, em gấp lắm ạ.",
        "Tài khoản của bạn nhận nhầm {money}, nếu không hoàn trả vào tài khoản {acct} trong hôm nay sẽ bị báo cáo nợ xấu.",
    ],
}

LEGIT_TEMPLATES: dict[str, list[str]] = {
    "otp_notice": [
        "Mã OTP của bạn là {otp}. Mã có hiệu lực trong 2 phút. TUYỆT ĐỐI KHÔNG chia sẻ mã này cho bất kỳ ai.",
        "{bank}: Ma xac thuc giao dich cua Quy khach la {otp}. {bank} KHONG BAO GIO yeu cau cung cap ma nay.",
        "[{wallet}] {otp} là mã xác minh đăng nhập của bạn. Nhân viên sẽ không bao giờ hỏi mã này.",
        "Ma OTP dang ky dich vu: {otp}. Neu khong phai ban thuc hien, vui long bo qua tin nhan.",
        "{otp} là mã xác thực của bạn tại {shop}. Hết hạn sau 5 phút.",
        "Mã kích hoạt thẻ {bank} của Quý khách là {otp}. Vui lòng không cung cấp cho người khác, kể cả nhân viên ngân hàng.",
    ],
    "balance_alert": [
        "{bank}: TK {acct} +{money} lúc {hour} {date}. SD: {bal}đ. ND: {name} chuyen tien",
        "TK {acct} -{money} luc {hour} {date}. SD {bal} VND. ND: thanh toan {shop}",
        "[{wallet}] Bạn đã nhận {money} từ {name}. Số dư ví: {bal}đ.",
        "{bank}: Giao dich the ****{otp} so tien {money} tai {shop} thanh cong luc {hour}.",
        "Thanh toán hóa đơn điện tháng {date} thành công, số tiền {money}. Cảm ơn quý khách đã sử dụng {wallet}.",
        "{bank} thông báo: Quý khách đã rút {money} tại ATM lúc {hour} ngày {date}. Số dư: {bal}đ.",
    ],
    "promotion": [
        "{carrier}: Đăng ký gói data 5GB/ngày chỉ 10.000đ, soạn DK gửi 999. Chi tiết tại {lurl}",
        "[{wallet}] Thứ 6 vui vẻ: giảm {pct}% khi thanh toán tại {shop}. Ưu đãi tự áp dụng trong ứng dụng.",
        "{shop} giam gia {pct}% toan bo san pham cuoi tuan nay. Hen gap ban tai cua hang!",
        "{bank} ưu đãi hoàn tiền {pct}% cho chủ thẻ khi mua sắm online. Xem điều kiện tại ứng dụng {bank}.",
        "Tặng bạn voucher {pct}% cho đơn đầu tiên tại {shop}, nhập mã {code} khi thanh toán. HSD {date}.",
        "{carrier} tri ân: tặng 20% giá trị thẻ nạp ngày {date}. Từ chối nhận QC soạn TC gửi 9241.",
    ],
    "personal": [
        "{name} ơi tối nay {hour} đi ăn lẩu không? Quán cũ nha.",
        "Mai họp nhóm lúc {hour} ở thư viện nhé, nhớ mang laptop.",
        "Em chuyển tiền ăn trưa {small} cho anh rồi nha, anh check giúp em.",
        "Me oi chieu nay con ve tre, me an com truoc nhe.",
        "Đã nhận được tiền nhà tháng này rồi nhé, cảm ơn {name}.",
        "Cuối tuần này lớp mình đi dã ngoại, mỗi người góp {small}, chuyển cho lớp trưởng {name} trước thứ 6 nha.",
    ],
    "delivery": [
        "Đơn hàng {code} đang được giao, shipper sẽ gọi cho bạn trong hôm nay. Vui lòng để ý điện thoại.",
        "Giao hang: Don {code} da giao thanh cong luc {hour}. Cam on ban da mua sam.",
        "Shipper đang tới, đơn của bạn thanh toán khi nhận hàng {money}, bạn chuẩn bị tiền mặt giúp em nhé.",
        "Đơn hàng {code} của bạn đã được đóng gói và bàn giao cho đơn vị vận chuyển, dự kiến giao ngày {date}.",
        "Kiện hàng {code} đã đến bưu cục gần bạn. Theo dõi hành trình đơn trong ứng dụng mua sắm.",
        "Em là shipper, em đang ở dưới sảnh chung cư, chị xuống nhận hàng giúp em ạ, đơn đã thanh toán rồi.",
    ],
    "bill_reminder": [
        "Thông báo tiền điện kỳ {date}: {money}. Quý khách vui lòng thanh toán trước hạn để tránh gián đoạn cung cấp điện.",
        "Cong ty cap nuoc thong bao hoa don thang {date}: {money}. Thanh toan qua ngan hang hoac vi dien tu.",
        "{wallet}: Hóa đơn internet tháng này {money} sẽ được tự động thanh toán vào ngày {date}.",
        "Nhắc nhở: Dư nợ thẻ tín dụng {bank} kỳ này {money}, hạn thanh toán {date}. Thanh toán qua ứng dụng {bank}.",
        "Học phí học kỳ của sinh viên {name}: {big}, hạn nộp {date}. Nộp qua cổng thông tin của trường.",
        "Phí quản lý chung cư tháng {date}: {money}. Cư dân vui lòng đóng tại văn phòng BQL hoặc chuyển khoản theo thông báo bảng tin.",
    ],
    "appointment": [
        "Phòng khám nhắc lịch hẹn của bạn lúc {hour} ngày {date}. Vui lòng đến sớm 15 phút.",
        "Nha khoa: Lich tai kham cua {name} vao {hour} ngay {date}. Goi {phone} neu can doi lich.",
        "Thông báo: Lớp tiếng Anh tối nay chuyển sang phòng 302, bắt đầu {hour}.",
        "Buổi phỏng vấn của bạn được xác nhận vào {hour} ngày {date} tại văn phòng công ty. Vui lòng mang theo CV.",
        "Trường thông báo: Học sinh nghỉ học ngày {date} do bảo trì điện, phụ huynh vui lòng lưu ý.",
        "Lịch tiêm chủng của bé vào {hour} ngày {date} tại trạm y tế phường, mang theo sổ tiêm.",
    ],
    "security_advice": [
        "{bank} cảnh báo: Không cung cấp mã OTP, mật khẩu cho bất kỳ ai. {bank} không gửi đường link yêu cầu đăng nhập qua tin nhắn.",
        "CANH BAO: Ke gian gia danh cong an goi dien yeu cau chuyen tien. Hay goi 113 khi nghi ngo.",
        "[{wallet}] Nhân viên không bao giờ yêu cầu bạn chuyển tiền hay đọc mã OTP. Hãy báo cáo ngay các cuộc gọi đáng ngờ.",
        "Tài khoản của bạn vừa đăng nhập trên thiết bị mới lúc {hour}. Nếu không phải bạn, hãy đổi mật khẩu trong ứng dụng chính thức.",
        "{bank} thông báo: Từ {date}, giao dịch trên 10 triệu cần xác thực khuôn mặt trong ứng dụng {bank}. Không thực hiện qua link lạ.",
        "Cảnh giác chiêu trò tuyển cộng tác viên làm nhiệm vụ online. {wallet} khuyến cáo không chuyển tiền cho người lạ.",
    ],
}

TEENCODE = {"không": "ko", "được": "dc", "gì": "j", "chuyển khoản": "ck", "tài khoản": "tk",
            "anh": "a", "em": "e", "bạn": "b", "nhé": "nha", "với": "vs", "rồi": "r"}


@dataclass
class Sample:
    text: str
    label: int
    category: str
    template_id: str
    split: str


def _noise(text: str, rng: random.Random) -> str:
    r = rng.random()
    if r < 0.25:
        text = strip_diacritics(text)
    elif r < 0.40:
        for k, v in TEENCODE.items():
            if rng.random() < 0.6:
                text = re.sub(rf"(?<!\w){k}(?!\w)", v, text)
    if rng.random() < 0.08:
        text = text.upper()
    if rng.random() < 0.10:
        text = text.replace(" ", "  ", 1)
    return text


def generate(n_per_template: int = 30, seed: int = 42, holdout: int = 2) -> list[Sample]:
    """Generate samples. The last `holdout` templates of every category go to test."""
    rng = random.Random(seed)
    out: list[Sample] = []
    for label, table in ((1, SCAM_TEMPLATES), (0, LEGIT_TEMPLATES)):
        for cat, templates in table.items():
            for i, tpl in enumerate(templates):
                split = "test" if i >= len(templates) - holdout else "train"
                seen = set()
                for _ in range(n_per_template * 3):
                    if len(seen) >= n_per_template:
                        break
                    text = _noise(tpl.format(**slots(rng)), rng)
                    if text in seen:
                        continue
                    seen.add(text)
                    out.append(Sample(text, label, cat, f"{cat}#{i}", split))
    rng.shuffle(out)
    # carve a validation split out of train (by template-free random split; used only
    # for threshold tuning / early stopping)
    train = [s for s in out if s.split == "train"]
    for s in train[: int(0.15 * len(train))]:
        s.split = "val"
    return out
