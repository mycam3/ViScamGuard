// ViScamGuard in the browser: a JavaScript port of normalize() + TF-IDF + Logistic Regression + red flags.
// Mirrors src/scamguard/text.py, baseline.py and redflags.py. Parity is checked against Python in check_parity.js.
(function (root) {
  const W = "[\\p{L}\\p{N}_]";
  const NB = `(?!${W})`; // unicode-aware "word boundary after"
  const PB = `(?<!${W})`; // unicode-aware "word boundary before"
  const PLACEHOLDER = /\[([A-Z_]+)\]/g;
  const PMAP = { MONEY: " __money__ ", NUMBER: " __num__ ", DATE: " __num__ ", TIME: " __num__ ",
    POINT: " __num__ ", NAME: " __name__ ", URL: " __url__ " };
  const URL = new RegExp(
    `(?:https?://|www\\.)\\S+|${PB}[\\p{L}\\p{N}_-]+(?:\\.[\\p{L}\\p{N}_-]+)*\\.(?:com|vn|net|org|top|xyz|cc|vip|info|online|site|ly|id|me|io)(?:/\\S*)?`,
    "giu");
  const PHONE = /(?<!\d)(?:\+?84|0)\d{9,10}(?!\d)/g;
  const MONEY = new RegExp(`\\d[\\d.,]*\\s*(?:k|nghin|nghìn|tr|trieu|triệu|ty|tỷ|d|đ|vnd|dong|đồng)${NB}`, "giu");
  const SUS_TLDS = [".top", ".xyz", ".cc", ".vip", ".info", ".online", ".site"];
  const SHORT = ["bit.ly", "tinyurl", "cutt.ly", "s.id"];
  const TEEN = { ko: "khong", k: "khong", hok: "khong", kg: "khong", dc: "duoc", "đc": "duoc", j: "gi",
    ck: "chuyen khoan", tk: "tai khoan", stk: "so tai khoan", mk: "mat khau", sdt: "so dien thoai",
    dt: "dien thoai", a: "anh", e: "em", b: "ban", vs: "voi", r: "roi", ns: "noi" };

  function strip(t) {
    return t.replace(/đ/g, "d").replace(/Đ/g, "D").normalize("NFD").replace(/\p{Mn}/gu, "");
  }
  function urlKind(u) {
    u = u.toLowerCase().replace(/^(https?:\/\/|www\.)/, "");
    const host = u.split("/")[0];
    if (SHORT.some((s) => u.includes(s))) return "__url_short__";
    if (SUS_TLDS.some((t) => host.endsWith(t))) return "__url_sus__";
    if (host.endsWith(".vn")) return "__url_vn__";
    return "__url__";
  }
  function normalize(text) {
    let t = text.normalize("NFC");
    t = t.replace(PLACEHOLDER, (m, k) => PMAP[k] || " " + k.toLowerCase() + " ");
    t = t.replace(URL, (m) => " " + urlKind(m) + " ");
    t = t.replace(PHONE, " __num__ ").replace(MONEY, " __money__ ");
    t = t.replace(/\d{6,}/g, " __num__ ").replace(/\d+/g, " __num__ ");
    t = strip(t.toLowerCase());
    t = t.replace(/[^\p{L}\p{N}_\s]/gu, " ");
    return t.split(/\s+/).filter(Boolean).map((w) => TEEN[w] ?? w).join(" ");
  }

  function wordTerms(n) {
    const toks = n.match(/(?<![\p{L}\p{N}_])[\p{L}\p{N}_]{2,}(?![\p{L}\p{N}_])/gu) || [];
    const out = toks.slice();
    for (let i = 0; i + 1 < toks.length; i++) out.push(toks[i] + " " + toks[i + 1]);
    return out;
  }
  function charTerms(n) {
    const out = [];
    for (const raw of n.split(/\s+/).filter(Boolean)) {
      const w = [..." " + raw + " "];
      for (let k = 2; k <= 5; k++) {
        let o = 0;
        out.push(w.slice(o, o + k).join(""));
        while (o + k < w.length) { o++; out.push(w.slice(o, o + k).join("")); }
        if (o === 0) break;
      }
    }
    return out;
  }
  // sublinear TF-IDF + L2 norm, then dot with LR coefficients. Returns {z, contrib}
  function block(terms, table) {
    const tf = new Map();
    for (const t of terms) if (table[t]) tf.set(t, (tf.get(t) || 0) + 1);
    let norm = 0; const v = [];
    for (const [t, c] of tf) { const x = (1 + Math.log(c)) * table[t][0]; v.push([t, x]); norm += x * x; }
    norm = Math.sqrt(norm) || 1;
    let z = 0; const contrib = [];
    for (const [t, x] of v) { const c = (x / norm) * table[t][1]; z += c; contrib.push([t, c]); }
    return { z, contrib };
  }
  function score(model, text) {
    const n = normalize(text);
    const w = block(wordTerms(n), model.word);
    const c = block(charTerms(n), model.char);
    const z = model.intercept + w.z + c.z;
    return { p: 1 / (1 + Math.exp(-z)), norm: n,
      top: w.contrib.filter((x) => x[1] > 0).sort((a, b) => b[1] - a[1]).slice(0, 5) };
  }

  const FLAGS = [
    ["(cung cap|doc|gui|phan hoi|gui lai|cho).{0,30}(otp|ma xac (thuc|minh|nhan)|ma so|day so|ma vua)", "Yêu cầu bạn cung cấp hoặc đọc mã OTP, mã xác thực", 2],
    ["(so the|cvv|ngay het han|thong tin the|mat khau)", "Hỏi thông tin thẻ hoặc mật khẩu", 1.5],
    ["__url_(sus|short)__", "Có đường link rút gọn hoặc tên miền lạ", 1.5],
    ["__url__", "Có đường link không phải tên miền .vn", 0.5],
    ["(nop|dong|chuyen|thanh toan).{0,25}(phi|thue|coc|bao lanh|tien giu cho)", "Đòi nộp phí, cọc hoặc thuế trước để nhận tiền hay quà", 1.5],
    ["(chuyen|hoan tra|hoan lai|tra).{0,40}(so tai khoan|tai khoan|stk)", "Yêu cầu chuyển tiền vào một số tài khoản cụ thể", 1],
    ["tai khoan (tam giu|an toan)", "Nhắc tới “tài khoản tạm giữ” hoặc “tài khoản an toàn”", 2],
    ["(gap|ngay lap tuc|trong (ngay|24h|48h|hom nay)|truoc __num__ h|se bi (khoa|huy|cuong che|khoi to|phong toa))", "Tạo áp lực thời gian hoặc dọa khóa tài khoản", 1],
    ["(trung thuong|trung giai|nhan qua|qua tang|tri an|may man)", "Báo trúng thưởng hoặc quà tặng", 1],
    ["(viec nhe|hoa hong|nhiem vu|thu nhap __money__|loi nhuan|cam ket|khong lo|bonus)", "Hứa hẹn tiền dễ kiếm, lợi nhuận cao, hoa hồng", 1],
    ["(cong an|toa an|canh sat|co quan (thue|dieu tra|chuc nang)|trieu tap)", "Tự xưng là cơ quan chức năng", 1],
    ["(doi so moi|so moi|muon may|mat dien thoai|dien thoai hu)", "Nói đã đổi số hoặc mượn máy (giả người quen)", 1],
    ["(zalo|telegram|ket ban|inbox)", "Kéo sang kênh chat riêng như Zalo, Telegram", 0.7],
    ["(giu bi mat|dung noi ai|dung goi lai)", "Yêu cầu giữ bí mật, không gọi lại", 1.5],
    ["(cai (dat )?(app|ung dung)|tai ung dung|ho tro tu xa)", "Yêu cầu cài ứng dụng lạ", 1],
  ].map(([p, r, w]) => ({ re: new RegExp(p), reason: r, w }));

  function flags(text) {
    const n = normalize(text);
    return FLAGS.filter((f) => f.re.test(n)).map((f) => f.reason);
  }

  root.ScamCore = { normalize, score, flags, wordTerms, charTerms };
  if (typeof module !== "undefined") module.exports = root.ScamCore;
})(typeof window !== "undefined" ? window : globalThis);
