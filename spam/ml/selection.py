"""Chọn mô hình mà không nhìn tập dev: k-fold phân tầng trên train, chọn ngưỡng, đường cong.

Quy trình (mọi bước chỉ dùng train):
  1. Chia train thành k phần, giữ tỉ lệ spam/ham như nhau ở mỗi phần (phân tầng).
  2. Lần lượt giữ lại một phần, học trên k−1 phần còn lại, chấm điểm phần giữ lại.
     Sau k lần, mỗi tin train có đúng một điểm "ngoài phần học" (out-of-fold).
  3. Dùng điểm out-of-fold để so cấu hình và chọn ngưỡng. Dev chỉ dùng một lần ở cuối.
"""
import math
import random

from spam.metrics import report


def stratified_kfold(y01: list, k: int = 5, seed: int = 42) -> list:
    """Trả về k danh sách chỉ số (phần kiểm tra của từng fold)."""
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]
    for label in (0, 1):
        idx = [i for i, v in enumerate(y01) if v == label]
        rng.shuffle(idx)
        for pos, i in enumerate(idx):
            folds[pos % k].append(i)
    return [sorted(f) for f in folds]


def labels(y01: list) -> list:
    return ["spam" if v else "ham" for v in y01]


def report_at(scores: list, y01: list, threshold: float) -> dict:
    """Metric khi gọi spam mọi tin có điểm >= ngưỡng."""
    return report(labels(y01), labels([int(s >= threshold) for s in scores]))


def best_threshold(scores: list, y01: list) -> tuple:
    """Quét mọi ngưỡng có thể, trả (ngưỡng, F1) tốt nhất.

    Ngưỡng đặt ở giữa hai điểm liên tiếp, để không phụ thuộc vào một tin nằm đúng trên ngưỡng.
    Khi nhiều ngưỡng cùng F1, chọn ngưỡng cao hơn: ít chặn nhầm hơn.
    """
    pairs = sorted(zip(scores, y01), key=lambda p: -p[0])
    n_pos = sum(y01)
    tp = fp = 0
    best = (float("inf"), 0.0)
    for i, (s, y) in enumerate(pairs):
        tp += y
        fp += 1 - y
        nxt = pairs[i + 1][0] if i + 1 < len(pairs) else s - 1.0
        if nxt == s:
            continue
        f1 = 2 * tp / (tp + fp + n_pos) if tp else 0.0
        if f1 > best[1]:
            best = ((s + nxt) / 2, f1)
    return best


def min_cost_threshold(scores: list, y01: list, cost_fp: float = 3.0, cost_fn: float = 1.0) -> tuple:
    """Ngưỡng có tổng chi phí cost_fp·FP + cost_fn·FN nhỏ nhất. Hòa thì chọn ngưỡng cao hơn."""
    pairs = sorted(zip(scores, y01), key=lambda p: -p[0])
    n_pos = sum(y01)
    tp = fp = 0
    best = (pairs[0][0] + 1.0, cost_fn * n_pos)  # ngưỡng trên mọi điểm: không chặn gì
    for i, (s, y) in enumerate(pairs):
        tp += y
        fp += 1 - y
        nxt = pairs[i + 1][0] if i + 1 < len(pairs) else s - 1.0
        if nxt == s:
            continue
        cost = cost_fp * fp + cost_fn * (n_pos - tp)
        if cost < best[1]:
            best = ((s + nxt) / 2, cost)
    return best


def _f1(y01: list, pred: list) -> float:
    tp = sum(1 for t, p in zip(y01, pred) if t and p)
    fp = sum(1 for t, p in zip(y01, pred) if not t and p)
    fn = sum(1 for t, p in zip(y01, pred) if t and not p)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def bootstrap_f1(y01: list, preds: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Khoảng tin cậy 95% của F1 khi lấy mẫu lại tập chấm (có hoàn lại), cùng mẫu cho mọi mô hình.

    preds: {tên: list 0/1}. Trả về F1 gốc, khoảng [2,5%; 97,5%] của từng mô hình, và của hiệu
    F1 giữa mỗi cặp. Hiệu có khoảng chứa 0 nghĩa là chưa đủ bằng chứng mô hình nào hơn.
    """
    rng = random.Random(seed)
    n = len(y01)
    names = list(preds)
    samples = {name: [] for name in names}
    diffs = {(a, b): [] for i, a in enumerate(names) for b in names[i + 1:]}
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        yb = [y01[i] for i in idx]
        f = {name: _f1(yb, [preds[name][i] for i in idx]) for name in names}
        for name in names:
            samples[name].append(f[name])
        for a, b in diffs:
            diffs[(a, b)].append(f[a] - f[b])

    def ci(values):
        v = sorted(values)
        return [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]

    return {"models": {name: {"f1": _f1(y01, preds[name]), "ci95": ci(samples[name])} for name in names},
            "diffs": {f"{a} − {b}": {"diff": _f1(y01, preds[a]) - _f1(y01, preds[b]), "ci95": ci(d)}
                      for (a, b), d in diffs.items()}}


def mcnemar(y01: list, pred_a: list, pred_b: list) -> dict:
    """Kiểm định McNemar chính xác: chỉ xét các tin hai mô hình đoán khác nhau.

    b = A đúng, B sai; c = A sai, B đúng. Nếu hai mô hình ngang nhau, b và c như tung đồng xu.
    p nhỏ (< 0,05) mới là khác biệt có ý nghĩa.
    """
    b = sum(1 for t, pa, pb in zip(y01, pred_a, pred_b) if pa == t and pb != t)
    c = sum(1 for t, pa, pb in zip(y01, pred_a, pred_b) if pa != t and pb == t)
    n = b + c
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": p}


def pr_curve(scores: list, y01: list, n_points: int = 60) -> list:
    """Các điểm (ngưỡng, precision, recall, F1) để vẽ đường đánh đổi."""
    lo, hi = min(scores), max(scores)
    points = []
    for k in range(n_points + 1):
        t = lo + (hi - lo) * k / n_points
        r = report_at(scores, y01, t)
        points.append({"threshold": t, "precision": r["precision"], "recall": r["recall"],
                       "f1": r["f1"], "fp": r["fp"], "fn": r["fn"]})
    return points


def calibration_bins(probs: list, y01: list, n_bins: int = 10) -> list:
    """Chia xác suất dự đoán thành các khoảng, so trung bình dự đoán với tỉ lệ spam thật."""
    bins = [[] for _ in range(n_bins)]
    for p, y in zip(probs, y01):
        bins[min(int(p * n_bins), n_bins - 1)].append((p, y))
    out = []
    for k, items in enumerate(bins):
        if items:
            out.append({"lo": k / n_bins, "hi": (k + 1) / n_bins, "count": len(items),
                        "mean_pred": sum(p for p, _ in items) / len(items),
                        "frac_spam": sum(y for _, y in items) / len(items)})
    return out


def brier(probs: list, y01: list) -> float:
    return sum((p - y) ** 2 for p, y in zip(probs, y01)) / len(y01)
