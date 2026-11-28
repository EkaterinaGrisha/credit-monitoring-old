import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import ART, N_DAY, REPORTS, day_metrics, load_artifacts, make_day

CALIBRATION_DAYS = 600
DAYS = 200
SCENARIOS = {
    "без дрифта": {},
    "age +5": {"age_shift": 5},
    "доля bad 50%": {"bad_share": 0.5},
    "age +5 и доля bad 50%": {"age_shift": 5, "bad_share": 0.5},
    "доля bad 15%": {"bad_share": 0.15},
    "concept drift": {"concept": 0.5},
    "own_telephone": {"phone": 0.7},
    "без счёта 70%": {"no_checking": 0.7},
}


def simulate(params, seeds):
    model, meta, _, test = load_artifacts()
    rows = []
    for seed in seeds:
        day = make_day(test, N_DAY, np.random.default_rng(seed), **params)
        m = day_metrics(model, meta, test, day)
        del m["p_values"]
        rows.append(m)
    return rows


def run(params, first_seed, n):
    chunks = np.array_split(np.arange(first_seed, first_seed + n), 10)
    parts = Parallel(n_jobs=-1)(delayed(simulate)(params, c) for c in chunks)
    return pd.DataFrame([r for part in parts for r in part])


# все пороги алертов берутся из дней без дрифта: каждый срабатывает в 5% таких дней
clean = run({}, 0, CALIBRATION_DAYS)
thresholds = {
    "f1_low": clean["f1"].quantile(0.05),
    "f1_est_low": clean["f1_est"].quantile(0.05),
    "roc_auc_low": clean["roc_auc"].quantile(0.05),
    "min_p_low": clean["min_p"].quantile(0.05),
    "proba_p_low": clean["proba_p"].quantile(0.05),
    "approval_gap_high": clean["approval_gap"].quantile(0.95),
    # за день набирается около 45 женщин, поэтому fairness проверяется ещё и по среднему за 5 дней
    "approval_gap_5d_high": np.quantile(
        np.random.default_rng(0).choice(clean["approval_gap"], (5000, 5)).mean(axis=1), 0.95),
}
(ART / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
REPORTS.mkdir(exist_ok=True)
clean.to_csv(REPORTS / "calibration_days.csv", index=False)

rows = []
for i, (name, params) in enumerate(SCENARIOS.items()):
    d = run(params, 10_000 * (i + 1), DAYS)
    d.insert(0, "scenario", name)
    rows.append(d)
days = pd.concat(rows)
days.to_csv(REPORTS / "scenario_days.csv", index=False)

table = days.groupby("scenario", sort=False).apply(lambda d: pd.Series({
    "F1 bad": f"{d.f1.mean():.3f} [{d.f1.quantile(.025):.3f}; {d.f1.quantile(.975):.3f}]",
    "F1 без меток": f"{d.f1_est.mean():.3f} [{d.f1_est.quantile(.025):.3f}; {d.f1_est.quantile(.975):.3f}]",
    "ROC AUC": f"{d.roc_auc.mean():.3f}",
    "доля bad": f"{d.bad_share.mean():.2f}",
    "алерт F1": f"{(d.f1 < thresholds['f1_low']).mean():.0%}",
    "алерт F1 без меток": f"{(d.f1_est < thresholds['f1_est_low']).mean():.0%}",
    "алерт ROC AUC": f"{(d.roc_auc < thresholds['roc_auc_low']).mean():.0%}",
    "алерт дрифт признаков": f"{(d.min_p < thresholds['min_p_low']).mean():.0%}",
    "Evidently dataset drift": f"{(d.drift_share >= 0.5).mean():.0%}",
    "алерт дрифт предсказаний": f"{(d.proba_p < thresholds['proba_p_low']).mean():.0%}",
    "разрыв одобрений м−ж": f"{d.approval_gap.mean():.3f}",
    "алерт fairness": f"{(d.approval_gap > thresholds['approval_gap_high']).mean():.0%}",
}), include_groups=False)
table.to_csv(REPORTS / "scenarios.csv")
(REPORTS / "scenarios.md").write_text(table.to_markdown())
print(json.dumps(thresholds, indent=2))
print(table.to_markdown())
