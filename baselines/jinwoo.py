"""Baseline cá nhân của jinwoo – Sprint 1.

Ý tưởng: cộng điểm theo từ khóa và theo dấu hiệu, rồi so với một ngưỡng.
Mọi từ khóa và dấu hiệu đều chọn từ thống kê trên tập train (scripts/top_words.py).
Ngưỡng chọn bằng cách quét trên tập dev. Không đọc tập test.

Chạy:  python scripts/evaluate.py baselines/jinwoo.py --split dev
"""
import re

NAME = "jinwoo"

SPAM, HAM = "spam", "ham"


# ---- Bước 2: tiền xử lý ---------------------------------------------------
# Giữ chữ số và ký hiệu £, vì "150p", "£1000", "18" là dấu hiệu spam mạnh.
TOKEN_RE = re.compile(r"[a-z0-9£]+")


def preprocess(text: str) -> list:
    return TOKEN_RE.findall(text.lower())


# ---- Bước 3: luật chấm điểm ------------------------------------------------
# Từ khóa: hầu như chỉ gặp trong spam trên train (số lần spam / ham trong ghi chú).
KEYWORDS = {
    "claim": 2.0, "prize": 2.0, "guaranteed": 2.0, "awarded": 2.0,  # 62/0 58/0 32/0 26/0
    "urgent": 1.5, "winner": 1.5, "ringtone": 1.5, "tone": 1.0, "tones": 1.0,
    "valid": 1.0, "entry": 1.0, "bonus": 1.0, "vouchers": 1.0, "club": 1.0,
    "dating": 1.0, "unsubscribe": 1.0, "nokia": 1.0, "landline": 1.0,
    "txt": 1.0, "free": 1.0, "mobile": 0.5, "cash": 0.5, "win": 0.5,
    "service": 0.5, "customer": 0.5, "contact": 0.5, "draw": 0.5,
}

# Dấu hiệu tìm trên tin gốc. Tỉ lệ trên train: (spam, ham).
SIGNALS = {
    "has_url": (re.compile(r"https?://|www\.|\.com\b|\.co\.uk\b|\.net\b", re.I), 2.0),  # 20%, 0.2%
    "long_phone": (re.compile(r"\b0\d(?:[\s-]?\d){8,}\b"), 2.0),                         # 53%, 0.0%
    "short_code": (re.compile(r"\b\d{5}\b"), 2.0),                                      # 33%, 0.0%
    "per_msg_price": (re.compile(r"\d+p\b|\d+ppm", re.I), 2.0),                           # 29%, 0.0%
    "money": (re.compile(r"£\s?\d"), 1.0),  # 33%, 0.1%: ham cũng có "£6 to get in", nên trọng số thấp
    "reply_code": (re.compile(r"\b(?:[Tt]xt|[Tt]ext|[Rr]eply|[Ss]end)\s+[A-Z]{2,}\b"), 1.5),  # 24%, 0.0%
}


def score(text: str, tokens: list) -> float:
    total = sum(KEYWORDS.get(tok, 0.0) for tok in set(tokens))
    total += sum(weight for pattern, weight in SIGNALS.values() if pattern.search(text))
    return total


# ---- Bước 5: dự đoán (HỢP ĐỒNG – bắt buộc) ---------------------------------
THRESHOLD = 2.0  # chọn bằng cách quét trên dev


def predict(text: str) -> str:
    return SPAM if score(text, preprocess(text)) >= THRESHOLD else HAM


# ---- Bước 4: metric tự cài đặt ----------------------------------------------
def my_report(y_true: list, y_pred: list) -> dict:
    tp = sum(t == SPAM and p == SPAM for t, p in zip(y_true, y_pred))
    fp = sum(t == HAM and p == SPAM for t, p in zip(y_true, y_pred))
    fn = sum(t == SPAM and p == HAM for t, p in zip(y_true, y_pred))
    tn = sum(t == HAM and p == HAM for t, p in zip(y_true, y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1}
