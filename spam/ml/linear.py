"""Logistic Regression và Linear SVM, tự cài bằng thư viện chuẩn.

Hai mô hình giống nhau ở hai mảnh và chỉ khác nhau ở một mảnh:
  Giống: điểm z = w·x + b, regularization L2, học bằng gradient descent.
  Khác:  hàm loss. Viết theo biên m = y·z, với y = +1 (spam) hoặc −1 (ham):
    Logistic Regression  ℓ(m) = ln(1 + e^(−m))     dℓ/dm = −σ(−m)          (trơn, luôn > 0)
    Linear SVM           ℓ(m) = max(0, 1 − m)      dℓ/dm = −1 nếu m < 1    (gãy ở m = 1, bằng 0 khi an toàn)

Hàm mục tiêu cần nhỏ nhất (s_i là trọng số lớp của tin i):
    J(w, b) = (1/n)·Σ s_i·ℓ(y_i·(w·x_i + b)) + (λ/2)·‖w‖²,    λ = 1 / (C·n)
Nhân hai vế với C·n ra đúng dạng scikit-learn dùng: C·Σ ℓ + ½‖w‖². C lớn = ít regularization.

Với Logistic Regression, đạo hàm theo z rút gọn rất đẹp: dℓ/dz = p − y01, trong đó p = σ(z)
là xác suất spam và y01 = 1 (spam) hoặc 0 (ham). "Đoán lệch bao nhiêu thì sửa bấy nhiêu."
"""
import math
import random


def sigmoid(z: float) -> float:
    """σ(z) = 1 / (1 + e^(−z)), viết hai nhánh để không tràn số khi |z| lớn."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def log1pexp(z: float) -> float:
    """ln(1 + e^z) ổn định số."""
    if z > 35:
        return z
    if z < -35:
        return math.exp(z)
    return math.log1p(math.exp(z))


def sparse_dot(w: list, x: dict) -> float:
    return sum(w[j] * v for j, v in x.items() if j < len(w))


class LinearClassifier:
    """Phần chung của hai mô hình tuyến tính. Lớp con chỉ định nghĩa loss và đạo hàm của nó."""

    name = "linear"

    def __init__(self, C: float = 1.0, class_weight=None, epochs: int = 60, eta0: float = 2.0,
                 seed: int = 0, track: bool = False):
        self.C = C
        self.class_weight = class_weight
        self.epochs = epochs
        self.eta0 = eta0
        self.seed = seed
        self.track = track  # True: tính J sau mỗi epoch (tốn thêm một lượt qua dữ liệu)
        self.coef_ = []
        self.intercept_ = 0.0
        self.history = []  # J(w, b) sau mỗi epoch, để vẽ đường hội tụ

    # ---- Mảnh khác nhau: loss theo biên m = y·z --------------------------------
    def loss(self, m: float) -> float:
        raise NotImplementedError

    def dloss(self, m: float) -> float:
        raise NotImplementedError

    # ---- Mảnh chung -----------------------------------------------------------
    def sample_weights(self, y: list) -> list:
        if self.class_weight is None:
            return [1.0] * len(y)
        if self.class_weight == "balanced":
            n, n_pos = len(y), sum(1 for v in y if v > 0)
            w_pos, w_neg = n / (2 * n_pos), n / (2 * (n - n_pos))
            return [w_pos if v > 0 else w_neg for v in y]
        return [self.class_weight.get(1 if v > 0 else 0, 1.0) for v in y]

    def objective(self, X: list, y: list, s: list, w: list, b: float) -> float:
        n = len(X)
        lam = 1.0 / (self.C * n)
        data = sum(si * self.loss(yi * (sparse_dot(w, x) + b)) for x, yi, si in zip(X, y, s)) / n
        return data + 0.5 * lam * sum(v * v for v in w)

    def fit(self, X: list, y01: list) -> "LinearClassifier":
        """Averaged stochastic gradient descent.

        X: list vector thưa; y01: list 1 (spam) / 0 (ham).
        - Mỗi bước dùng gradient của MỘT tin, theo thứ tự xáo trộn (stochastic).
        - Bước học giảm dần: η = η0 / √(1 + epoch).
        - Kết quả là trung bình trọng số cuối mỗi epoch, tính từ nửa sau. Lấy trung bình khử
          dao động của SGD, nên đến gần nghiệm tối ưu hơn nhiều so với lấy bước cuối.
        - Regularization co w lại mỗi bước bằng một hệ số chung (scale), nên chi phí mỗi bước
          chỉ tỉ lệ với số đặc trưng khác 0 của tin đó.
        """
        y = [1 if v else -1 for v in y01]
        s = self.sample_weights(y)
        n = len(X)
        d = 1 + max((j for x in X for j in x), default=-1)
        lam = 1.0 / (self.C * n)
        v, scale, b = [0.0] * d, 1.0, 0.0  # w thật = scale · v
        avg_w, avg_b, n_avg = [0.0] * d, 0.0, 0
        order = list(range(n))
        rng = random.Random(self.seed)
        self.history = []
        for epoch in range(self.epochs):
            eta = self.eta0 / math.sqrt(1 + epoch)
            shrink = 1.0 - eta * lam
            rng.shuffle(order)
            for i in order:
                x, yi = X[i], y[i]
                z = scale * sum(v[j] * xv for j, xv in x.items()) + b
                g = s[i] * yi * self.dloss(yi * z)  # dℓ/dz cho tin i
                scale *= shrink  # bước của regularization: w ← (1 − ηλ)·w
                if g:
                    step = eta * g / scale  # bước của loss: w ← w − η·g·x
                    for j, xv in x.items():
                        v[j] -= step * xv
                    b -= eta * g
                if scale < 1e-9:
                    v, scale = [vj * scale for vj in v], 1.0
            if epoch >= self.epochs // 2:
                for j in range(d):
                    avg_w[j] += v[j] * scale
                avg_b += b
                n_avg += 1
            if self.track:
                w_now = [a / n_avg for a in avg_w] if n_avg else [vj * scale for vj in v]
                self.history.append(self.objective(X, y, s, w_now, avg_b / n_avg if n_avg else b))
        self.coef_, self.intercept_ = [a / n_avg for a in avg_w], avg_b / n_avg
        return self

    def fit_batch(self, X: list, y01: list, lr: float = 1.0, iters: int = 500) -> "LinearClassifier":
        """Gradient descent toàn bộ (batch): mỗi bước dùng gradient trung bình của cả tập.

        Chậm hơn SGD trên dữ liệu lớn, nhưng đường đi trơn và tất định. Dùng để giảng dạy
        và để kiểm tra rằng SGD hội tụ về cùng một nghiệm.
        """
        y = [1 if v else -1 for v in y01]
        s = self.sample_weights(y)
        n = len(X)
        d = 1 + max((j for x in X for j in x), default=-1)
        lam = 1.0 / (self.C * n)
        w, b = [0.0] * d, 0.0
        self.history = []
        for _ in range(iters):
            gw, gb = [lam * wj for wj in w], 0.0
            for x, yi, si in zip(X, y, s):
                g = si * yi * self.dloss(yi * (sparse_dot(w, x) + b)) / n
                if g:
                    for j, xv in x.items():
                        gw[j] += g * xv
                    gb += g
            w = [wj - lr * gj for wj, gj in zip(w, gw)]
            b -= lr * gb
            self.history.append(self.objective(X, y, s, w, b))
        self.coef_, self.intercept_ = w, b
        return self

    def decision_function(self, x: dict) -> float:
        return sparse_dot(self.coef_, x) + self.intercept_

    def contributions(self, x: dict) -> list:
        """Đóng góp w_j·x_j của từng đặc trưng vào điểm z, lớn nhất trước. Giải thích được vì sao."""
        parts = [(j, self.coef_[j] * v) for j, v in x.items() if j < len(self.coef_)]
        return sorted(parts, key=lambda p: -abs(p[1]))


class LogisticRegression(LinearClassifier):
    name = "logreg"

    def loss(self, m: float) -> float:
        return log1pexp(-m)

    def dloss(self, m: float) -> float:
        return -sigmoid(-m)

    def predict_proba(self, x: dict) -> float:
        """Xác suất tin là spam: p = σ(w·x + b)."""
        return sigmoid(self.decision_function(x))


class LinearSVM(LinearClassifier):
    """Linear SVM với hinge loss, học bằng subgradient descent (kiểu Pegasos)."""

    name = "svm"

    def loss(self, m: float) -> float:
        return max(0.0, 1.0 - m)

    def dloss(self, m: float) -> float:
        return -1.0 if m < 1.0 else 0.0
