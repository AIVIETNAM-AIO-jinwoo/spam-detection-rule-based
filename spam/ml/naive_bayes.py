"""Multinomial Naive Bayes, để so sánh với Logistic Regression.

Mô hình sinh: giả sử mỗi từ trong tin được rút độc lập từ phân phối từ của lớp đó.
    log P(lớp | x) = log P(lớp) + Σ_j x_j · log P(từ j | lớp) + hằng số
    P(từ j | lớp) = (số lần j trong lớp + α) / (tổng số từ của lớp + α·d)   (làm trơn Laplace)
Điểm quyết định là hiệu log của hai lớp, nên NB cũng là một bộ phân loại tuyến tính theo x.
Khác LR: NB đếm rồi suy ra trọng số, không tối ưu trọng số để dự đoán đúng.
"""
import math

from spam.ml.linear import sigmoid


class MultinomialNB:
    name = "nb"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.coef_ = []  # log P(j | spam) − log P(j | ham)
        self.intercept_ = 0.0  # log P(spam) − log P(ham)

    def fit(self, X: list, y01: list) -> "MultinomialNB":
        d = 1 + max((j for x in X for j in x), default=-1)
        counts = {0: [0.0] * d, 1: [0.0] * d}
        n_docs = {0: 0, 1: 0}
        for x, c in zip(X, y01):
            n_docs[c] += 1
            row = counts[c]
            for j, v in x.items():
                row[j] += v
        totals = {c: sum(counts[c]) + self.alpha * d for c in (0, 1)}
        log_p = {c: [math.log((counts[c][j] + self.alpha) / totals[c]) for j in range(d)] for c in (0, 1)}
        self.coef_ = [a - b for a, b in zip(log_p[1], log_p[0])]
        self.intercept_ = math.log(n_docs[1] / n_docs[0])
        return self

    def decision_function(self, x: dict) -> float:
        return sum(self.coef_[j] * v for j, v in x.items() if j < len(self.coef_)) + self.intercept_

    def predict_proba(self, x: dict) -> float:
        return sigmoid(self.decision_function(x))

    def contributions(self, x: dict) -> list:
        parts = [(j, self.coef_[j] * v) for j, v in x.items() if j < len(self.coef_)]
        return sorted(parts, key=lambda p: -abs(p[1]))
