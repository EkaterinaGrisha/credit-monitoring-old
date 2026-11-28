import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).parent
ART = ROOT / "artifacts"
REPORTS = ROOT / "reports"

NUM = ["duration", "credit_amount", "installment_commitment", "residence_since",
       "age", "existing_credits", "num_dependents"]
CAT = ["checking_status", "credit_history", "purpose", "savings_status", "employment",
       "personal_status", "other_parties", "property_magnitude", "other_payment_plans",
       "housing", "job", "own_telephone", "foreign_worker"]
FEATURES = NUM + CAT
N_DAY = 150
# цикл симуляции: 6 чистых дней, 7 дней нарастающего дрифта из задания, 7 дней concept drift
SCHEDULE = (
    [("clean", {})] * 6
    + [("data_drift", {"age_shift": 5 * k / 7, "bad_share": 0.3 + 0.2 * k / 7}) for k in range(1, 8)]
    + [("concept_drift", {"concept": 0.5})] * 7
)
MODEL_PARAMS = dict(iterations=500, depth=4, learning_rate=0.05, random_seed=42, verbose=0, cat_features=CAT)


def load_credit():
    from sklearn.datasets import fetch_openml
    df = fetch_openml("credit-g", version=1, as_frame=True).frame
    df[CAT] = df[CAT].astype(str)
    df["bad"] = (df.pop("class") == "bad").astype(int)
    # пола в датасете нет, он зашит в personal_status вместе с семейным положением
    df["sex"] = df["personal_status"].str.split().str[0]
    return df


def load_artifacts():
    model = CatBoostClassifier()
    model.load_model(ART / "model.cbm")
    meta = json.loads((ART / "meta.json").read_text())
    train = pd.read_csv(ART / "train.csv")
    test = pd.read_csv(ART / "test.csv")
    test["proba"] = model.predict_proba(test[FEATURES])[:, 1]
    return model, meta, train, test


def make_day(pool, n, rng, age_shift=0.0, bad_share=None, no_checking=None, concept=0.0, phone=0.0):
    """Один «день» продакшена: выборка с возвращением из отложенной части плюс дрифт."""
    # bad_share меняет P(y) при той же P(x | y), no_checking меняет P(x) при той же P(y | x)
    segment = None
    if bad_share is not None:
        segment, share = pool["bad"].to_numpy() == 1, bad_share
    elif no_checking is not None:
        segment, share = pool["checking_status"].to_numpy() == "no checking", no_checking
    if segment is None:
        idx = rng.choice(len(pool), n)
    else:
        k = rng.binomial(n, share)
        idx = np.concatenate([rng.choice(np.flatnonzero(segment), k), rng.choice(np.flatnonzero(~segment), n - k)])
    day = pool.iloc[idx].reset_index(drop=True)
    day["age"] = day["age"] + age_shift
    if concept:
        # клиенты без расчётного счёта, которых модель считает надёжными, начинают чаще не возвращать кредит
        hit = (day["checking_status"] == "no checking") & (day["bad"] == 0)
        day.loc[hit & (rng.random(n) < concept), "bad"] = 1
    if phone:
        day.loc[rng.random(n) < phone, "own_telephone"] = "yes"
    return day


def drift_snapshot(reference, current, columns=FEATURES + ["proba"]):
    definition = DataDefinition(numerical_columns=[c for c in columns if c not in CAT],
                                categorical_columns=[c for c in columns if c in CAT])
    report = Report([DataDriftPreset(columns=columns)])
    return report.run(Dataset.from_pandas(current[columns], data_definition=definition),
                      Dataset.from_pandas(reference[columns], data_definition=definition))


def p_values(snapshot):
    return {m["config"]["column"]: m["value"] for m in snapshot.dict()["metrics"]
            if m["metric_name"].startswith("ValueDrift")}


def estimated_f1(proba, pred, calibration):
    """F1 по классу bad без меток (CBPE): матрица ошибок по калиброванным вероятностям."""
    q = np.interp(proba, *calibration)
    # F1 = 2·TP / (предсказано bad + на самом деле bad), ожидаемое число bad равно сумме вероятностей
    return 2 * (q * pred).sum() / (pred.sum() + q.sum())


def day_metrics(model, meta, reference, day):
    day = day.copy()
    day["proba"] = model.predict_proba(day[FEATURES])[:, 1]
    pred = (day["proba"] >= meta["threshold"]).astype(int).to_numpy()
    y = day["bad"].to_numpy()
    p = p_values(drift_snapshot(reference, day))
    female = (day["sex"] == "female").to_numpy()
    approve = 1 - pred
    return {
        "f1": f1_score(y, pred),
        "f1_est": estimated_f1(day["proba"].to_numpy(), pred, meta["calibration"]),
        "roc_auc": roc_auc_score(y, day["proba"]),
        "bad_share": y.mean(),
        "pred_bad_share": pred.mean(),
        "mean_age": day["age"].mean(),
        "drift_share": np.mean([p[c] < 0.05 for c in FEATURES]),
        "min_p": min(p[c] for c in FEATURES),
        "proba_p": p["proba"],
        "p_values": {c: p[c] for c in FEATURES},
        "approval_gap": approve[~female].mean() - approve[female].mean(),
    }
