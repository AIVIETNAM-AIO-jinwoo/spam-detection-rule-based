"""Đặc trưng cho mô hình học máy.

Hợp đồng chung của mọi bộ đặc trưng:
  fit(texts) -> self                học từ điển / thống kê CHỈ trên dữ liệu train
  transform(texts) -> list[dict]    mỗi tin thành một vector thưa {chỉ số: giá trị}
  feature_names -> list[str]        tên của từng chỉ số, để đọc trọng số
"""
import math
import re
from collections import Counter

SparseVector = dict  # {int: float}

# Mẫu dấu hiệu, lấy từ phân tích tập train ở sprint 1.
URL_RE = re.compile(r"https?://\S+|www\.\S+|\b\S+\.(?:com|co\.uk|net|org|biz)\b", re.IGNORECASE)
PHONE_RE = re.compile(r"\b0\d(?:[\s-]?\d){8,}\b")
SHORTCODE_RE = re.compile(r"\b\d{5}\b")
PRICE_RE = re.compile(r"\b\d+(?:\.\d+)?p\b|\b\d+ppm\b|\b\d+p/(?:min|msg|txt)\b", re.IGNORECASE)
MONEY_RE = re.compile(r"[£$€]\s?\d[\d,.]*")
CALL_TO_ACTION_RE = re.compile(r"\b(?:call|txt|text|reply|send|claim)\b", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9£$€_]+(?:'[a-z]+)?")

# Thay chuỗi cụ thể bằng nhãn chung: "08712460324" và "09061701461" cùng thành "_phone_",
# nên mô hình học được "có số điện thoại" thay vì học thuộc từng số.
PLACEHOLDERS = (
    (URL_RE, " _url_ "),
    (MONEY_RE, " _money_ "),
    (PHONE_RE, " _phone_ "),
    (PRICE_RE, " _price_ "),
    (SHORTCODE_RE, " _shortcode_ "),
)


def normalize(text: str) -> str:
    for pattern, placeholder in PLACEHOLDERS:
        text = pattern.sub(placeholder, text)
    return " ".join(text.lower().split())


def tokenize(text: str) -> list:
    return TOKEN_RE.findall(normalize(text))


def word_ngrams(tokens: list, n_max: int) -> list:
    grams = list(tokens)
    for n in range(2, n_max + 1):
        grams += [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return grams


def char_ngrams(text: str, lo: int, hi: int) -> list:
    """n-gram ký tự trong từng từ, có dấu cách hai đầu: bắt được 'fr33', 'w1n', 'txt'."""
    grams = []
    for word in normalize(text).split():
        if word.startswith("_") and word.endswith("_"):
            continue  # nhãn chung như _phone_ đã có ở n-gram từ, không cắt vụn thêm
        padded = f" {word} "
        for n in range(lo, hi + 1):
            grams += ["#" + padded[i:i + n] for i in range(len(padded) - n + 1)]
    return grams


def l2_normalize(vec: SparseVector) -> SparseVector:
    norm = math.sqrt(sum(v * v for v in vec.values()))
    return {k: v / norm for k, v in vec.items()} if norm else vec


class TfidfVectorizer:
    """TF-IDF thưa, cùng công thức với scikit-learn (smooth_idf, sublinear_tf, chuẩn hóa L2).

    idf(t) = ln((1 + n) / (1 + df(t))) + 1   từ hiếm được trọng số cao hơn từ phổ biến
    tf(t)  = 1 + ln(count)                    lặp "free free free" không gấp ba điểm
    """

    def __init__(self, word_n: int = 2, char_range=None, min_df: int = 2,
                 use_idf: bool = True, sublinear_tf: bool = True, normalize_rows: bool = True):
        self.word_n = word_n
        self.char_range = char_range
        self.min_df = min_df
        self.use_idf = use_idf
        self.sublinear_tf = sublinear_tf
        self.normalize_rows = normalize_rows
        self.vocab = {}
        self.idf = []
        self.feature_names = []

    def analyze(self, text: str) -> list:
        terms = word_ngrams(tokenize(text), self.word_n) if self.word_n else []
        if self.char_range:
            terms += char_ngrams(text, *self.char_range)
        return terms

    def fit(self, texts) -> "TfidfVectorizer":
        texts = list(texts)
        df = Counter()
        for text in texts:
            df.update(set(self.analyze(text)))
        kept = sorted(t for t, c in df.items() if c >= self.min_df)
        self.vocab = {t: i for i, t in enumerate(kept)}
        self.feature_names = kept
        n = len(texts)
        self.idf = [math.log((1 + n) / (1 + df[t])) + 1 for t in kept]
        return self

    def transform(self, texts) -> list:
        rows = []
        for text in texts:
            counts = Counter(t for t in self.analyze(text) if t in self.vocab)
            vec = {}
            for term, c in counts.items():
                j = self.vocab[term]
                tf = 1 + math.log(c) if self.sublinear_tf else float(c)
                vec[j] = tf * (self.idf[j] if self.use_idf else 1.0)
            rows.append(l2_normalize(vec) if self.normalize_rows else vec)
        return rows


class HandcraftedFeatures:
    """10 đặc trưng con người thiết kế, chuẩn hóa về trung bình 0, độ lệch chuẩn 1 trên train.

    Cả khối được chia cho căn bậc hai số đặc trưng, để độ dài của nó ngang một hàng TF-IDF (bằng 1)
    khi ghép chung. Nếu không, khối này sẽ lấn át TF-IDF.
    """

    NAMES = ["has_url", "has_phone", "has_shortcode", "has_price", "has_money",
             "call_to_action", "digit_ratio", "upper_ratio", "exclaim_count", "log_length"]

    def __init__(self, block_scale: bool = True):
        self.block_scale = block_scale
        self.mean = []
        self.std = []
        self.feature_names = ["hand:" + n for n in self.NAMES]

    @staticmethod
    def raw(text: str) -> list:
        letters = [c for c in text if c.isalpha()]
        n_chars = max(len(text), 1)
        return [
            float(bool(URL_RE.search(text))),
            float(bool(PHONE_RE.search(text))),
            float(bool(SHORTCODE_RE.search(text))),
            float(bool(PRICE_RE.search(text))),
            float(bool(MONEY_RE.search(text))),
            float(len(CALL_TO_ACTION_RE.findall(text))),
            sum(c.isdigit() for c in text) / n_chars,
            sum(c.isupper() for c in letters) / len(letters) if letters else 0.0,
            float(text.count("!")),
            math.log1p(len(text)),
        ]

    def fit(self, texts) -> "HandcraftedFeatures":
        rows = [self.raw(t) for t in texts]
        n = len(rows)
        self.mean = [sum(r[j] for r in rows) / n for j in range(len(self.NAMES))]
        self.std = [math.sqrt(sum((r[j] - self.mean[j]) ** 2 for r in rows) / n) or 1.0
                    for j in range(len(self.NAMES))]
        return self

    def transform(self, texts) -> list:
        scale = 1 / math.sqrt(len(self.NAMES)) if self.block_scale else 1.0
        out = []
        for text in texts:
            r = self.raw(text)
            out.append({j: scale * (r[j] - self.mean[j]) / self.std[j]
                        for j in range(len(r)) if r[j] != self.mean[j]})
        return out


class FeatureUnion:
    """Ghép nhiều bộ đặc trưng thành một vector dài: khối sau nối tiếp chỉ số của khối trước."""

    def __init__(self, parts: list):
        self.parts = parts
        self.offsets = []
        self.feature_names = []

    def fit(self, texts) -> "FeatureUnion":
        texts = list(texts)
        self.offsets, self.feature_names, offset = [], [], 0
        for part in self.parts:
            part.fit(texts)
            self.offsets.append(offset)
            self.feature_names += part.feature_names
            offset += len(part.feature_names)
        return self

    def transform(self, texts) -> list:
        texts = list(texts)
        rows = [{} for _ in texts]
        for part, offset in zip(self.parts, self.offsets):
            for row, vec in zip(rows, part.transform(texts)):
                for j, v in vec.items():
                    row[offset + j] = v
        return rows

    @property
    def n_features(self) -> int:
        return len(self.feature_names)


FEATURE_SETS = ("hand", "word", "word+char", "word+char+hand")


def make_features(kind: str, counts: bool = False) -> FeatureUnion:
    """Tạo bộ đặc trưng theo tên. counts=True: đếm thô (cho Naive Bayes), không IDF, không chuẩn hóa."""
    if kind not in FEATURE_SETS:
        raise ValueError(f"bộ đặc trưng không hợp lệ: {kind}; chọn một trong {FEATURE_SETS}")
    tfidf_args = dict(use_idf=False, sublinear_tf=False, normalize_rows=False) if counts else {}
    parts = []
    if kind != "hand":
        parts.append(TfidfVectorizer(word_n=2, **tfidf_args))
    if "char" in kind:
        parts.append(TfidfVectorizer(word_n=0, char_range=(3, 5), min_df=3, **tfidf_args))
    if "hand" in kind:
        if counts:
            raise ValueError("Naive Bayes chỉ nhận số đếm, không dùng được đặc trưng tự thiết kế")
        parts.append(HandcraftedFeatures())
    return FeatureUnion(parts)
