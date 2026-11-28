import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from fairlearn.metrics import MetricFrame, count, false_positive_rate, selection_rate, true_positive_rate
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import CAT, FEATURES, MODEL_PARAMS, REPORTS, load_artifacts

NAMES = ["разрыв одобрений м−ж", "disparate impact ж/м", "разрыв одобрений среди good м−ж"]
NO_PS = [c for c in FEATURES if c != "personal_status"]


def catboost(features):
    return CatBoostClassifier(**{**MODEL_PARAMS, "cat_features": [c for c in CAT if c in features]})


def gaps(y, pred, female):
    approve = 1 - pred
    good = y == 0
    male_rate, female_rate = approve[~female].mean(), approve[female].mean()
    return np.array([
        male_rate - female_rate,
        female_rate / male_rate,
        approve[~female & good].mean() - approve[female & good].mean(),
    ])


def compare(sample, y, female, preds, b=2000):
    # бутстреп парный: одни и те же индексы для всех вариантов, поэтому изменение разрыва оценивается точнее
    rng = np.random.default_rng(0)
    boot = {name: [] for name in preds}
    for _ in range(b):
        idx = rng.choice(len(y), len(y))
        for name, pred in preds.items():
            boot[name].append(gaps(y[idx], pred[idx], female[idx]))
    base = next(iter(preds))
    rows = []
    for name, pred in preds.items():
        point, est = gaps(y, pred, female), np.array(boot[name])
        lo, hi = np.percentile(est, [2.5, 97.5], axis=0)
        row = {"выборка": sample, "вариант": name, "F1 bad": f"{f1_score(y, pred):.3f}"}
        row.update({m: f"{point[i]:.3f} [{lo[i]:.3f}; {hi[i]:.3f}]" for i, m in enumerate(NAMES)})
        if name != base:
            diff = est[:, 0] - np.array(boot[base])[:, 0]
            d_lo, d_hi = np.percentile(diff, [2.5, 97.5])
            row["изменение разрыва одобрений"] = f"{point[0] - gaps(y, preds[base], female)[0]:+.3f} [{d_lo:+.3f}; {d_hi:+.3f}]"
        rows.append(row)
    return rows


model, meta, train, test = load_artifacts()
threshold = meta["threshold"]
y = test["bad"].to_numpy()
female = (test["sex"] == "female").to_numpy()

no_ps = catboost(NO_PS).fit(train[NO_PS], train["bad"])
no_ps_proba = no_ps.predict_proba(test[NO_PS])[:, 1]
test_preds = {
    "базовая модель": (test["proba"] >= threshold).astype(int).to_numpy(),
    "age +5": (model.predict_proba(test.assign(age=test["age"] + 5)[FEATURES])[:, 1] >= threshold).astype(int),
    "без personal_status": (no_ps_proba >= threshold).astype(int),
}

groups = MetricFrame(
    metrics={"n": count, "доля одобрений": lambda t, p: 1 - selection_rate(t, p),
             "одобрено среди good": lambda t, p: 1 - false_positive_rate(t, p),
             "recall bad": true_positive_rate, "F1 bad": f1_score},
    y_true=y, y_pred=test_preds["базовая модель"], sensitive_features=test["sex"],
).by_group.round(3)

# на тесте 101 женщина, поэтому те же модели дополнительно проверяются out-of-fold на всех 1000 строках
full = pd.concat([train, test.drop(columns="proba")], ignore_index=True)
oof = {"базовая модель": np.zeros(len(full)), "без personal_status": np.zeros(len(full))}
for fit_idx, val_idx in StratifiedKFold(5, shuffle=True, random_state=42).split(full, full["bad"]):
    for name, features in [("базовая модель", FEATURES), ("без personal_status", NO_PS)]:
        m = catboost(features).fit(full.loc[fit_idx, features], full.loc[fit_idx, "bad"])
        oof[name][val_idx] = m.predict_proba(full.loc[val_idx, features])[:, 1]
oof_preds = {k: (v >= threshold).astype(int) for k, v in oof.items()}

table = pd.DataFrame(
    compare("тест, n=300", y, female, test_preds)
    + compare("OOF, n=1000", full["bad"].to_numpy(), (full["sex"] == "female").to_numpy(), oof_preds)
).set_index(["выборка", "вариант"]).fillna("")

# насколько пол восстанавливается из остальных признаков
proxy = catboost(NO_PS).fit(train[NO_PS], train["sex"] == "female")
proxy_auc = roc_auc_score(test["sex"] == "female", proxy.predict_proba(test[NO_PS])[:, 1])
quality = (f"ROC AUC на тесте: базовая {roc_auc_score(y, test['proba']):.3f}, без personal_status "
           f"{roc_auc_score(y, no_ps_proba):.3f}. ROC AUC предсказания пола без personal_status: {proxy_auc:.3f}")

groups.to_csv(REPORTS / "fairness_groups.csv")
table.to_csv(REPORTS / "fairness.csv")
(REPORTS / "fairness.md").write_text(f"{groups.to_markdown()}\n\n{table.to_markdown()}\n\n{quality}\n")
print(groups.to_markdown(), table.to_markdown(), quality, sep="\n\n")
