"""Ghép đặc trưng + mô hình thành một bộ lọc theo hợp đồng chung (spam/schema.py).

  clf = SpamClassifier("logreg", "word+char", C=10, class_weight="balanced").fit(train_messages)
  clf.predict("WINNER! Claim your prize") -> Prediction(label, score, reasons)

score là xác suất spam (Logistic Regression, Naive Bayes) hoặc điểm có dấu (SVM).
reasons là các đặc trưng đẩy tin về phía spam mạnh nhất, ví dụ ["claim", "_phone_"].
"""
from spam.ml.features import make_features
from spam.ml.linear import LinearSVM, LogisticRegression
from spam.ml.naive_bayes import MultinomialNB
from spam.schema import HAM, SPAM, Prediction

MODELS = {"logreg": LogisticRegression, "svm": LinearSVM, "nb": MultinomialNB}


def default_threshold(model_name: str) -> float:
    """Ngưỡng 'mặc định' khi chưa chọn: xác suất 0,5 với LR/NB, điểm 0 với SVM."""
    return 0.0 if model_name == "svm" else 0.5


class SpamClassifier:
    def __init__(self, model: str = "logreg", features: str = "word+char", threshold=None, **params):
        if model not in MODELS:
            raise ValueError(f"mô hình không hợp lệ: {model}; chọn một trong {sorted(MODELS)}")
        self.model_name = model
        self.features_name = features
        self.params = params
        self.threshold = default_threshold(model) if threshold is None else threshold
        self.features = make_features(features, counts=(model == "nb"))
        self.model = MODELS[model](**params)

    def fit(self, messages) -> "SpamClassifier":
        messages = list(messages)
        X = self.features.fit([m.text for m in messages]).transform([m.text for m in messages])
        self.model.fit(X, [int(m.label == SPAM) for m in messages])
        return self

    def score_vector(self, x: dict) -> float:
        if self.model_name == "svm":
            return self.model.decision_function(x)
        return self.model.predict_proba(x)

    def scores(self, texts) -> list:
        return [self.score_vector(x) for x in self.features.transform(list(texts))]

    def score(self, text: str) -> float:
        return self.scores([text])[0]

    def explain(self, text: str, k: int = 5) -> list:
        """k cặp (tên đặc trưng, đóng góp vào z) có |đóng góp| lớn nhất."""
        x = self.features.transform([text])[0]
        names = self.features.feature_names
        return [(names[j], c) for j, c in self.model.contributions(x)[:k]]

    def predict(self, text: str) -> Prediction:
        s = self.score(text)
        label = SPAM if s >= self.threshold else HAM
        reasons = [name for name, c in self.explain(text, k=8) if c > 0][:3]
        return Prediction(label=label, score=s, reasons=reasons)

    def predict_many(self, texts) -> list:
        return [self.predict(t) for t in texts]
