import json

import numpy as np
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import ART, FEATURES, MODEL_PARAMS, load_credit


def oof_proba(X, y):
    proba = np.zeros(len(y))
    for fit_idx, val_idx in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        model = CatBoostClassifier(**MODEL_PARAMS).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        proba[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
    return proba


df = load_credit()
train, test = train_test_split(df, test_size=0.3, stratify=df["bad"], random_state=42)
ART.mkdir(exist_ok=True)
train.to_csv(ART / "train.csv", index=False)
test.to_csv(ART / "test.csv", index=False)

# порог по классу bad подбирается на out-of-fold предсказаниях, тест в выборе не участвует
oof = oof_proba(train[FEATURES], train["bad"])
precision, recall, thresholds = precision_recall_curve(train["bad"], oof)
f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
threshold = float(thresholds[np.argmax(f1[:-1])])
# калибровка для оценки F1 без меток: сырые вероятности переуверены, и на чистых днях оценка выходит на 0.04 выше F1
iso = IsotonicRegression(out_of_bounds="clip").fit(oof, train["bad"])

model = CatBoostClassifier(**MODEL_PARAMS).fit(train[FEATURES], train["bad"])
model.save_model(ART / "model.cbm")

proba = model.predict_proba(test[FEATURES])[:, 1]
meta = {
    "threshold": threshold,
    "test_f1": f1_score(test["bad"], proba >= threshold),
    "test_roc_auc": roc_auc_score(test["bad"], proba),
    "importance": dict(zip(FEATURES, model.get_feature_importance().round(2))),
    "calibration": [iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()],
}
(ART / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
print({k: meta[k] for k in ["threshold", "test_f1", "test_roc_auc"]})
