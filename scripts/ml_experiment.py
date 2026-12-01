"""Thực nghiệm phase 2: Logistic Regression so với Linear SVM và Multinomial Naive Bayes.

  python scripts/ml_experiment.py            # chạy tất cả (khoảng vài phút, dùng mọi nhân CPU)
  python scripts/ml_experiment.py --quick    # lưới nhỏ, để thử nhanh

Nguyên tắc: mọi lựa chọn (bộ đặc trưng, C, cân lớp, ngưỡng) đều làm bằng 5-fold CV trên TRAIN.
Dev chỉ dùng để chấm cấu hình đã chọn, một lần. Không đọc tập test.

Kết quả:
  results/ml/cv_results.json        điểm CV của mọi cấu hình
  results/ml/summary.json           cấu hình được chọn và điểm trên dev
  results/ml/logreg_analysis.json   phân tích sâu Logistic Regression (trọng số, ngưỡng, hiệu chuẩn, lỗi…)
  results/<tên>__dev.json           cùng định dạng với scripts/evaluate.py, để compare_results.py đọc
"""
import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import _bootstrap  # noqa: F401
from spam.data import ROOT, load_split
from spam.metrics import report
from spam.ml.classifier import SpamClassifier, default_threshold
from spam.ml.features import make_features
from spam.ml.linear import LogisticRegression
from spam.ml.selection import (best_threshold, bootstrap_f1, brier, calibration_bins, mcnemar,
                               min_cost_threshold, pr_curve, report_at, stratified_kfold)

OUT = ROOT / "results" / "ml"
K = 5
# Chặn nhầm một tin thật được coi là tệ gấp 3 lần bỏ sót một tin spam, theo nguyên tắc của dự án
# từ sprint 1: chặn nhầm là lỗi nặng nhất. Với xác suất đã hiệu chuẩn, ngưỡng tối ưu lý thuyết là
# p* = COST_FP / (COST_FP + COST_FN) = 0,75.
COST_FP, COST_FN = 3.0, 1.0
GRID = {
    "logreg": {"features": ["hand", "word", "word+char", "word+char+hand"],
               "params": [{"C": c, "class_weight": w} for c in (0.3, 1, 3, 10, 30, 100) for w in (None, "balanced")]},
    "svm": {"features": ["hand", "word", "word+char", "word+char+hand"],
            "params": [{"C": c, "class_weight": w} for c in (0.03, 0.1, 0.3, 1, 3, 10) for w in (None, "balanced")]},
    "nb": {"features": ["word", "word+char"],
           "params": [{"alpha": a} for a in (0.03, 0.1, 0.3, 1.0)]},
}
QUICK_GRID = {
    "logreg": {"features": ["word"], "params": [{"C": c, "class_weight": None} for c in (1, 10)]},
    "svm": {"features": ["word"], "params": [{"C": 1, "class_weight": None}]},
    "nb": {"features": ["word"], "params": [{"alpha": 0.1}]},
}

TRAIN = []  # tin train, nạp một lần cho mỗi tiến trình con
DEV_TEXTS = []


def _init(train, dev_texts):
    global TRAIN, DEV_TEXTS
    TRAIN, DEV_TEXTS = train, dev_texts


def _fold_task(task):
    """Học trên phần train của fold (có thể chỉ một tỉ lệ), chấm phần giữ lại (và dev nếu cần)."""
    model, feats, params, fit_idx, val_idx, with_dev = task
    clf = SpamClassifier(model, feats, **params).fit([TRAIN[i] for i in fit_idx])
    return clf.scores([TRAIN[i].text for i in val_idx]), (clf.scores(DEV_TEXTS) if with_dev else None)


def key_of(model, feats, params):
    return f"{model}|{feats}|" + ",".join(f"{k}={v}" for k, v in sorted(params.items()))


def run_cv(pool, train, y, configs, folds, fractions=(1.0,), with_dev=False):
    """Điểm out-of-fold trên train cho mỗi (cấu hình, tỉ lệ dữ liệu).

    with_dev=True: cũng trả điểm trên dev, là trung bình điểm của k mô hình fold. Ngưỡng chọn
    trên điểm out-of-fold của chính k mô hình này, nên dùng được ngay cho điểm dev của chúng.
    """
    rng = random.Random(7)
    tasks, index = [], []
    for frac in fractions:
        for cfg in configs:
            for f, val_idx in enumerate(folds):
                val = set(val_idx)
                fit_idx = [i for i in range(len(train)) if i not in val]
                if frac < 1.0:  # lấy mẫu phân tầng một tỉ lệ của phần học
                    sub = []
                    for label in (0, 1):
                        idx = [i for i in fit_idx if y[i] == label]
                        sub += rng.sample(idx, max(2, round(frac * len(idx))))
                    fit_idx = sorted(sub)
                tasks.append((cfg[0], cfg[1], cfg[2], fit_idx, val_idx, with_dev))
                index.append((frac, cfg, val_idx))
    oof, ens = {}, {}
    for (frac, cfg, val_idx), (scores, dev_scores) in zip(index, pool.map(_fold_task, tasks, chunksize=1)):
        key = (frac, key_of(*cfg))
        arr = oof.setdefault(key, [0.0] * len(train))
        for i, s in zip(val_idx, scores):
            arr[i] = s
        if dev_scores is not None:
            acc = ens.setdefault(key, [0.0] * len(dev_scores))
            for i, s in enumerate(dev_scores):
                acc[i] += s / len(folds)
    return (oof, ens) if with_dev else oof


def summarize_cv(scores, y, model):
    t_default = default_threshold(model)
    t_best, _ = best_threshold(scores, y)
    t_cost, _ = min_cost_threshold(scores, y, COST_FP, COST_FN)
    return {"default": report_at(scores, y, t_default), "tuned": report_at(scores, y, t_best),
            "threshold": t_best, "cost": report_at(scores, y, t_cost), "threshold_cost": t_cost}


def dev_eval(clf, dev, threshold):
    scores = clf.scores([m.text for m in dev])
    y = [int(m.label == "spam") for m in dev]
    return scores, report_at(scores, y, threshold)


def save_standard(name, dev, scores, threshold, metrics):
    errors = [{"true": m.label, "pred": "spam" if s >= threshold else "ham", "score": round(s, 4), "text": m.text}
              for m, s in zip(dev, scores) if (s >= threshold) != (m.label == "spam")]
    path = ROOT / "results" / f"{name}__dev.json"
    path.write_text(json.dumps({"name": name, "split": "dev", "n": len(dev),
                                "time": datetime.now().isoformat(timespec="seconds"),
                                "threshold": threshold,
                                "threshold_policy": f"chi phí FP:FN = {COST_FP:g}:{COST_FN:g}, chọn bằng {K}-fold CV trên train",
                                "metrics": metrics, "errors": errors}, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def fmt(m):
    return f"F1 {m['f1']:.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}  FP {m['fp']:3d}  FN {m['fn']:3d}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    grid = QUICK_GRID if args.quick else GRID
    OUT.mkdir(parents=True, exist_ok=True)

    train, dev = load_split("train"), load_split("dev")
    y = [int(m.label == "spam") for m in train]
    y_dev = [int(m.label == "spam") for m in dev]
    folds = stratified_kfold(y, K)
    configs = [(model, feats, params) for model, g in grid.items() for feats in g["features"] for params in g["params"]]
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=os.cpu_count(), initializer=_init,
                             initargs=(train, [m.text for m in dev])) as pool:
        # 1. CV trên train cho mọi cấu hình
        print(f"[1/4] {K}-fold CV trên train: {len(configs)} cấu hình × {K} fold")
        oof, ens = run_cv(pool, train, y, configs, folds, with_dev=True)
        cv = {}
        for model, feats, params in configs:
            k = key_of(model, feats, params)
            cv[k] = {"model": model, "features": feats, "params": params, **summarize_cv(oof[(1.0, k)], y, model)}
        print(f"      xong sau {time.time() - t0:.0f}s")

        # 2. Chọn cấu hình tốt nhất cho mỗi (mô hình, bộ đặc trưng) theo F1 out-of-fold
        best = {}
        for k, r in cv.items():
            key = (r["model"], r["features"])
            if key not in best or r["tuned"]["f1"] > cv[best[key]]["tuned"]["f1"]:
                best[key] = k
        best_model = {}
        for (model, _), k in best.items():
            if model not in best_model or cv[k]["tuned"]["f1"] > cv[best_model[model]]["tuned"]["f1"]:
                best_model[model] = k

        # 3. Chấm dev MỘT lần: trung bình điểm của 5 mô hình fold, ngưỡng chọn từ CV
        print("[2/4] Chấm dev bằng 5 mô hình fold, ngưỡng chọn từ CV")
        final = []
        fitted = {}
        for (model, feats), k in sorted(best.items()):
            r = cv[k]
            scores = ens[(1.0, k)]
            row = {"model": model, "features": feats, "params": r["params"], "threshold": r["threshold"],
                   "cv": r["tuned"], "dev": report_at(scores, y_dev, r["threshold"]),
                   "dev_default_threshold": report_at(scores, y_dev, default_threshold(model)),
                   "threshold_cost": r["threshold_cost"], "cv_cost": r["cost"],
                   "dev_cost": report_at(scores, y_dev, r["threshold_cost"]),
                   "chosen": k == best_model[model]}
            if model != "svm":  # mô hình cho xác suất: thử luôn ngưỡng lý thuyết, không cần chọn
                p_star = COST_FP / (COST_FP + COST_FN)
                row["dev_theory"] = {"threshold": p_star, **report_at(scores, y_dev, p_star)}
            if row["chosen"]:
                # Cái bẫy: học lại trên 100% train rồi dùng ngưỡng chọn trên mô hình học 80% train
                clf = SpamClassifier(model, feats, **r["params"]).fit(train)
                refit_scores, m_refit = dev_eval(clf, dev, r["threshold"])
                row["dev_refit_same_threshold"] = m_refit
                fitted[k] = (clf, scores, refit_scores)
            final.append(row)
        for model, k in best_model.items():
            scores = fitted[k][1]
            save_standard({"logreg": "logreg", "svm": "linear-svm", "nb": "naive-bayes"}[model], dev, scores,
                          cv[k]["threshold_cost"], report_at(scores, y_dev, cv[k]["threshold_cost"]))

        # Cấu hình "mặc định" giống nhóm C: C = 1, không cân lớp, ngưỡng 0,5 / 0
        baseline_rows = []
        for model, feats in (("logreg", "word"), ("logreg", "word+char"), ("svm", "word"), ("svm", "word+char")):
            if model in grid and feats in grid[model]["features"]:
                clf = SpamClassifier(model, feats, C=1, class_weight=None).fit(train)
                _, m = dev_eval(clf, dev, default_threshold(model))
                baseline_rows.append({"model": model, "features": feats, "dev": m})

        # Độ bất định trên dev: bootstrap F1 và McNemar cho các mô hình được chọn
        uncertainty = {}
        for policy, tkey in (("f1", "threshold"), ("cost", "threshold_cost")):
            preds = {}
            for model, k in best_model.items():
                scores = fitted[k][1]
                preds[model] = [int(s >= cv[k][tkey]) for s in scores]
            uncertainty[policy] = {"bootstrap": bootstrap_f1(y_dev, preds),
                                   "mcnemar": {f"logreg vs {o}": mcnemar(y_dev, preds["logreg"], preds[o])
                                               for o in preds if o != "logreg"}}

        summary = {"k": K, "n_train": len(train), "n_dev": len(dev), "chosen": best_model,
                   "cost_fp": COST_FP, "cost_fn": COST_FN, "final": final, "default_config": baseline_rows,
                   "uncertainty": uncertainty, "seconds": round(time.time() - t0)}
        (OUT / "cv_results.json").write_text(json.dumps(cv, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\nTrên dev, ngưỡng tối đa F1 chọn bằng CV trên train:")
        for row in final:
            mark = "*" if row["chosen"] else " "
            print(f" {mark} {row['model']:6s} {row['features']:15s} {fmt(row['dev'])}   CV F1 {row['cv']['f1']:.3f}  {row['params']}")
            if "dev_refit_same_threshold" in row:
                print(f"     (học lại 100% train, cùng ngưỡng: {fmt(row['dev_refit_same_threshold'])})")
        print(f"\nTrên dev, ngưỡng chi phí FP:FN = {COST_FP:g}:{COST_FN:g} chọn bằng CV:")
        for row in final:
            mark = "*" if row["chosen"] else " "
            extra = f"   lý thuyết p*={row['dev_theory']['threshold']:.2f}: {fmt(row['dev_theory'])}" if "dev_theory" in row else ""
            print(f" {mark} {row['model']:6s} {row['features']:15s} {fmt(row['dev_cost'])}{extra}")
        for policy, u in uncertainty.items():
            print(f"\nĐộ bất định (ngưỡng {policy}):")
            for name, r in u["bootstrap"]["models"].items():
                print(f"   {name:6s} F1 {r['f1']:.3f}  CI95 [{r['ci95'][0]:.3f}; {r['ci95'][1]:.3f}]")
            for name, r in u["bootstrap"]["diffs"].items():
                print(f"   {name:16s} hiệu {r['diff']:+.3f}  CI95 [{r['ci95'][0]:+.3f}; {r['ci95'][1]:+.3f}]")
            for name, r in u["mcnemar"].items():
                print(f"   McNemar {name}: {r['a_right_b_wrong']} / {r['a_wrong_b_right']}  p = {r['p_value']:.3f}")
        print("\nCấu hình mặc định (C = 1, ngưỡng 0,5 / 0), như nhóm C:")
        for row in baseline_rows:
            print(f"   {row['model']:6s} {row['features']:15s} {fmt(row['dev'])}")

        if args.quick:
            return

        # 4. Phân tích sâu Logistic Regression
        print("\n[3/4] Phân tích Logistic Regression")
        k_lr = best_model["logreg"]
        lr_cfg = cv[k_lr]
        clf, dev_scores, _ = fitted[k_lr]
        analysis = analyse_logreg(pool, train, dev, y, y_dev, folds, cv, ens, lr_cfg, clf, dev_scores, oof[(1.0, k_lr)],
                                  {m: cv[k] for m, k in best_model.items()}, fitted, best_model)
        (OUT / "logreg_analysis.json").write_text(json.dumps(analysis, indent=1, ensure_ascii=False) + "\n",
                                                  encoding="utf-8")
    print(f"\n[4/4] Xong sau {time.time() - t0:.0f}s. Kết quả trong {OUT.relative_to(ROOT)}/")


def analyse_logreg(pool, train, dev, y, y_dev, folds, cv, ens, lr_cfg, clf, dev_scores, oof_scores, best_cfgs, fitted, best_model):
    feats, params, threshold = lr_cfg["features"], lr_cfg["params"], lr_cfg["threshold"]
    names = clf.features.feature_names
    w = clf.model.coef_
    order = sorted(range(len(w)), key=lambda j: w[j])
    top = {"spam": [{"feature": names[j], "weight": w[j]} for j in reversed(order[-25:])],
           "ham": [{"feature": names[j], "weight": w[j]} for j in order[:25]],
           "intercept": clf.model.intercept_, "n_features": len(w),
           "norm": math.sqrt(sum(v * v for v in w))}

    # Từng bước cải thiện, chấm bằng CV (và dev để đối chiếu)
    def cv_row(f, p, tuned):
        r = cv.get(key_of("logreg", f, p))
        return r["tuned" if tuned else "default"] if r else None

    ladder = []
    steps = [("Như nhóm C: từ, C = 1, ngưỡng 0,5", "word", {"C": 1, "class_weight": None}, "default"),
             ("+ n-gram ký tự", "word+char", {"C": 1, "class_weight": None}, "default"),
             ("+ chọn C bằng CV", "word+char", None, "default"),
             ("+ chọn cấu hình và ngưỡng F1 bằng CV", feats, params, "tuned"),
             ("+ ngưỡng theo chi phí 3:1", feats, params, "cost")]
    for label, f, p, policy in steps:
        if p is None:  # C tốt nhất cho word+char, không cân lớp, ngưỡng 0,5
            cands = [r for r in cv.values() if r["model"] == "logreg" and r["features"] == f and r["params"]["class_weight"] is None]
            p = max(cands, key=lambda r: r["default"]["f1"])["params"]
        r = cv[key_of("logreg", f, p)]
        t = {"default": 0.5, "tuned": r["threshold"], "cost": r["threshold_cost"]}[policy]
        m_dev = report_at(ens[(1.0, key_of("logreg", f, p))], y_dev, t)
        ladder.append({"step": label, "features": f, "params": p, "threshold": t, "cv": r[policy], "dev": m_dev})

    # Cân lớp so với dời ngưỡng: cùng C, cùng đặc trưng
    cw = {}
    for w_name in (None, "balanced"):
        r = cv.get(key_of("logreg", feats, {"C": params["C"], "class_weight": w_name}))
        if r:
            cw[str(w_name)] = {"default": r["default"], "tuned": r["tuned"], "threshold": r["threshold"]}

    # Đường đánh đổi theo ngưỡng (out-of-fold trên train, và dev)
    curves = {"oof": pr_curve(oof_scores, y), "dev": pr_curve(dev_scores, y_dev)}

    # Hiệu chuẩn xác suất trên dev: LR và NB
    nb_scores = fitted[best_model["nb"]][1]
    calib = {"logreg": {"bins": calibration_bins(dev_scores, y_dev), "brier": brier(dev_scores, y_dev)},
             "nb": {"bins": calibration_bins(nb_scores, y_dev), "brier": brier(nb_scores, y_dev)}}

    # Đường regularization: C thay đổi, các tham số khác giữ nguyên
    path = []
    for r in sorted((r for r in cv.values() if r["model"] == "logreg" and r["features"] == feats
                     and r["params"]["class_weight"] == params["class_weight"]), key=lambda r: r["params"]["C"]):
        c = SpamClassifier("logreg", feats, **r["params"]).fit(train)
        wv = c.model.coef_
        path.append({"C": r["params"]["C"], "cv_f1": r["tuned"]["f1"], "cv_f1_default": r["default"]["f1"],
                     "norm": math.sqrt(sum(v * v for v in wv)), "max_abs": max(abs(v) for v in wv)})

    # Đường học: F1 out-of-fold khi chỉ học trên một phần train
    fracs = (0.05, 0.1, 0.2, 0.4, 0.7, 1.0)
    lc_cfgs = [(m, best_cfgs[m]["features"], best_cfgs[m]["params"]) for m in ("logreg", "svm", "nb")]
    lc_oof = run_cv(pool, train, y, lc_cfgs, folds, fractions=fracs)
    learning = []
    for frac in fracs:
        row = {"fraction": frac, "n_train": round(frac * len(train) * (K - 1) / K)}
        for m, f, p in lc_cfgs:
            s = lc_oof[(frac, key_of(m, f, p))]
            row[m] = best_threshold(s, y)[1]
        learning.append(row)

    # Đường hội tụ: SGD trên bộ đặc trưng đã chọn, và batch GD trên 10 đặc trưng tự thiết kế
    fx = make_features(feats).fit([m.text for m in train])
    X = fx.transform([m.text for m in train])
    sgd = LogisticRegression(**params, track=True).fit(X, y)
    fh = make_features("hand").fit([m.text for m in train])
    Xh = fh.transform([m.text for m in train])
    gd = LogisticRegression(C=10).fit_batch(Xh, y, lr=2.0, iters=300)
    convergence = {"sgd_epochs": sgd.history, "batch_gd_hand": gd.history[::5],
                   "hand_weights": dict(zip(fh.feature_names, gd.coef_)), "hand_bias": gd.intercept_}

    # Lỗi trên dev, kèm lý do
    errors = []
    for m, s in zip(dev, dev_scores):
        if (s >= threshold) != (m.label == "spam"):
            errors.append({"true": m.label, "prob": s, "text": m.text,
                           "top": [[n, round(c, 3)] for n, c in clf.explain(m.text, k=5)]})

    # Ví dụ giải thích từng tin
    examples = []
    for text in ("WINNER! Claim your prize, call 09061701461", "Ok lar… see you at lunch",
                 "Text PASS to 69669 to collect your polyphonic ringtones",
                 "Did you hear about the new \"Divorce Barbie\"? It comes with all of Ken's stuff!"):
        x = clf.features.transform([text])[0]
        examples.append({"text": text, "z": clf.model.decision_function(x), "prob": clf.model.predict_proba(x),
                         "top": [[n, round(c, 3)] for n, c in clf.explain(text, k=6)]})

    # Phân bố xác suất trên dev theo lớp
    hist = {lab: [0] * 10 for lab in ("spam", "ham")}
    for m, s in zip(dev, dev_scores):
        hist[m.label][min(int(s * 10), 9)] += 1

    return {"config": {"features": feats, "params": params, "threshold": threshold,
                       "threshold_cost": lr_cfg["threshold_cost"]},
            "dev": report_at(dev_scores, y_dev, threshold), "top_weights": top, "ladder": ladder,
            "class_weight": cw,
            "curves": curves, "calibration": calib, "regularization_path": path, "learning_curve": learning,
            "convergence": convergence, "errors": errors, "examples": examples, "prob_hist": hist}


if __name__ == "__main__":
    main()
