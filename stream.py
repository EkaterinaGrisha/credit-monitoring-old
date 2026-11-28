import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import ART, N_DAY, REPORTS, SCHEDULE, day_metrics, load_artifacts, make_day

CYCLES = 200


def cycle(seed):
    model, meta, _, test = load_artifacts()
    rng = np.random.default_rng(seed)
    rows = []
    for day, (state, params) in enumerate(SCHEDULE, 1):
        m = day_metrics(model, meta, test, make_day(test, N_DAY, rng, **params))
        del m["p_values"]
        rows.append({"seed": seed, "day": day, "phase": state, **m})
    return rows


days = pd.DataFrame([r for rows in Parallel(n_jobs=-1)(delayed(cycle)(s) for s in range(CYCLES)) for r in rows])
days["approval_gap_5d"] = days.groupby("seed")["approval_gap"].transform(lambda s: s.rolling(5).mean())
days.to_csv(REPORTS / "stream_days.csv", index=False)

t = json.loads((ART / "thresholds.json").read_text())
conditions = {
    "F1": days.f1 < t["f1_low"],
    "F1 без меток": days.f1_est < t["f1_est_low"],
    "ROC AUC": days.roc_auc < t["roc_auc_low"],
    "дрифт признаков": days.min_p < t["min_p_low"],
    "дрифт предсказаний": days.proba_p < t["proba_p_low"],
    "fairness за 5 дней": days.approval_gap_5d > t["approval_gap_5d_high"],
}
rows = []
for name, cond in conditions.items():
    # как правило с for: в Prometheus: условие держится два дня подряд
    fired = cond & cond.groupby(days.seed).shift(1, fill_value=False)
    first = days[fired].groupby(["seed", "phase"]).day.min().unstack()
    row = {"алерт": name}
    for phase in ["clean", "data_drift", "concept_drift"]:
        hit = first[phase].dropna() if phase in first else pd.Series(dtype=float)
        row[f"{phase}: доля циклов"] = f"{len(hit) / CYCLES:.1%}"
        row[f"{phase}: медианный день"] = f"{hit.median():.0f}" if len(hit) else "—"
    rows.append(row)
table = pd.DataFrame(rows).set_index("алерт")
any_clean = pd.concat(conditions, axis=1).pipe(
    lambda c: (c & c.groupby(days.seed).shift(1, fill_value=False)).any(axis=1))[days.phase == "clean"]
table.to_csv(REPORTS / "stream_alerts.csv")
(REPORTS / "stream_alerts.md").write_text(table.to_markdown())
print(table.to_markdown())
print("циклов с хотя бы одним ложным алертом в чистой фазе:",
      f"{any_clean.groupby(days.seed[days.phase == 'clean']).any().mean():.0%}")
print("сдвиг возраста по дням фазы data_drift:", [round(p.get("age_shift", 0), 1) for _, p in SCHEDULE[6:13]])
