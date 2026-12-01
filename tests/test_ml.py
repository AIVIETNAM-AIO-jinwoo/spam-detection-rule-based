"""Kiểm tra phần học máy (spam/ml): toán đúng, học được, giữ hợp đồng chung. Không cần bộ chia."""
import math

import pytest

from spam.ml.classifier import SpamClassifier
from spam.ml.features import TfidfVectorizer, make_features, normalize
from spam.ml.linear import LinearSVM, LogisticRegression, sigmoid
from spam.ml.naive_bayes import MultinomialNB
from spam.ml.selection import best_threshold, mcnemar, min_cost_threshold, stratified_kfold
from spam.schema import LABELS, Message

TOY_X = [{0: 2.0, 1: 0.5}, {0: 1.5}, {0: 3.0, 2: 1.0}, {1: 2.0}, {1: 1.5, 2: 0.2}, {2: 0.5, 1: 1.0}]
TOY_Y = [1, 1, 1, 0, 0, 0]

SPAMS = ["WINNER! Claim your FREE prize now, call 09061701461", "Txt WIN to 80086 to claim £1000 cash",
         "URGENT! Your mobile won a prize. Call 08712300220 now", "FREE ringtone! Reply POLY to 69669, 150p/msg"]
HAMS = ["Ok see you at lunch tomorrow", "I'll call you when I get home", "Are we still meeting at 7?",
        "Sorry, I am running late. See you soon"]


def numeric_grad(f, w, j, h=1e-6):
    plus, minus = list(w), list(w)
    plus[j] += h
    minus[j] -= h
    return (f(plus) - f(minus)) / (2 * h)


def test_sigmoid_is_stable_and_symmetric():
    assert sigmoid(0) == 0.5
    assert sigmoid(1000) == 1.0 and sigmoid(-1000) == 0.0
    assert math.isclose(sigmoid(2) + sigmoid(-2), 1.0)


@pytest.mark.parametrize("Model", [LogisticRegression, LinearSVM])
@pytest.mark.parametrize("m", [-2.0, -0.3, 0.4, 2.5])
def test_dloss_matches_numeric_derivative(Model, m):
    model = Model()
    numeric = (model.loss(m + 1e-6) - model.loss(m - 1e-6)) / 2e-6
    assert math.isclose(model.dloss(m), numeric, abs_tol=1e-5)


def test_logreg_gradient_is_p_minus_y():
    """Gradient giải tích (1/n)·Σ(p − y)·x + λw khớp đạo hàm số của hàm mục tiêu J."""
    model = LogisticRegression(C=2.0)
    y = [1 if v else -1 for v in TOY_Y]
    s = [1.0] * len(y)
    w, b = [0.3, -0.2, 0.1], 0.05
    n, lam = len(TOY_X), 1 / (2.0 * len(TOY_X))
    for j in range(3):
        analytic = sum((sigmoid(sum(w[k] * v for k, v in x.items()) + b) - t) * x.get(j, 0.0)
                       for x, t in zip(TOY_X, TOY_Y)) / n + lam * w[j]
        numeric = numeric_grad(lambda ww: model.objective(TOY_X, y, s, ww, b), w, j)
        assert math.isclose(analytic, numeric, abs_tol=1e-6)


def test_sgd_reaches_same_optimum_as_batch_gd():
    sgd = LogisticRegression(C=1.0, epochs=200, track=True).fit(TOY_X, TOY_Y)
    batch = LogisticRegression(C=1.0).fit_batch(TOY_X, TOY_Y, lr=1.0, iters=3000)
    assert math.isclose(sgd.history[-1], batch.history[-1], rel_tol=0.02)


@pytest.mark.parametrize("Model", [LogisticRegression, LinearSVM, MultinomialNB])
def test_models_separate_toy_data(Model):
    model = Model().fit(TOY_X, TOY_Y)
    assert all((model.decision_function(x) > 0) == bool(t) for x, t in zip(TOY_X, TOY_Y))


def test_logreg_probability_increases_with_spam_signal():
    model = LogisticRegression(C=10).fit(TOY_X, TOY_Y)
    probs = [model.predict_proba({0: v}) for v in (0.0, 1.0, 2.0, 3.0)]
    assert probs == sorted(probs) and 0 < probs[0] < probs[-1] < 1


def test_tfidf_matches_formula():
    vec = TfidfVectorizer(word_n=1, min_df=1).fit(["free prize", "free lunch"])
    row = vec.transform(["free prize prize"])[0]
    idf_free = math.log(3 / 3) + 1
    idf_prize = math.log(3 / 2) + 1
    raw = {"free": idf_free, "prize": (1 + math.log(2)) * idf_prize}
    norm = math.sqrt(sum(v * v for v in raw.values()))
    for term, value in raw.items():
        assert math.isclose(row[vec.vocab[term]], value / norm)


def test_normalize_replaces_patterns():
    text = normalize("Call 09061701461 or txt WIN to 80086, 150p/msg, £1000 at www.win.com")
    for placeholder in ("_phone_", "_shortcode_", "_price_", "_money_", "_url_"):
        assert placeholder in text


def test_feature_sets_fit_only_on_given_texts():
    feats = make_features("word+char+hand").fit(SPAMS + HAMS)
    rows = feats.transform(["completely unseen words here"])
    assert len(rows) == 1 and all(j < feats.n_features for j in rows[0])


def test_stratified_kfold_covers_each_index_once_and_keeps_ratio():
    y = [1] * 20 + [0] * 80
    folds = stratified_kfold(y, k=5)
    assert sorted(i for f in folds for i in f) == list(range(100))
    assert all(sum(y[i] for i in f) == 4 for f in folds)


def test_best_threshold_on_separable_scores():
    threshold, f1 = best_threshold([0.9, 0.8, 0.3, 0.1], [1, 1, 0, 0])
    assert f1 == 1.0 and 0.3 < threshold < 0.8


def test_cost_threshold_avoids_expensive_false_positive():
    # Ngưỡng 0,5 bắt thêm 1 spam nhưng chặn nhầm 1 ham: với chi phí 3:1 thì không đáng.
    scores, y = [0.9, 0.6, 0.55, 0.2], [1, 0, 1, 0]
    threshold, cost = min_cost_threshold(scores, y, cost_fp=3, cost_fn=1)
    assert cost == 1 and threshold > 0.6


def test_mcnemar_counts_disagreements():
    y = [1, 1, 1, 0, 0, 0]
    result = mcnemar(y, [1, 1, 1, 0, 0, 0], [0, 0, 1, 0, 0, 1])
    assert result["a_right_b_wrong"] == 3 and result["a_wrong_b_right"] == 0
    assert math.isclose(result["p_value"], 0.25)


@pytest.mark.parametrize("model", ["logreg", "svm", "nb"])
def test_classifier_keeps_shared_contract(model):
    train = [Message("spam", t) for t in SPAMS] + [Message("ham", t) for t in HAMS]
    feats = "word" if model == "nb" else "word+char+hand"
    clf = SpamClassifier(model, feats, **({} if model == "nb" else {"C": 10})).fit(train)
    pred = clf.predict("Claim your FREE prize now, call 09061701461")
    assert pred.label in LABELS and isinstance(pred.score, float) and isinstance(pred.reasons, list)
    assert pred.label == "spam"
    assert clf.predict("See you at lunch").label == "ham"
