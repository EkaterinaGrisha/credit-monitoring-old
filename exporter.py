import json
import os
import time
from collections import deque

import numpy as np
from prometheus_client import Enum, Gauge, start_http_server

from common import ART, N_DAY, SCHEDULE, day_metrics, load_artifacts, make_day

DAY_SECONDS = float(os.environ.get("DAY_SECONDS", 15))

GAUGES = {
    "f1": Gauge("credit_model_f1", "F1 по классу bad за день"),
    "f1_est": Gauge("credit_model_f1_estimated", "F1 по классу bad без меток (CBPE)"),
    "roc_auc": Gauge("credit_model_roc_auc", "ROC AUC за день"),
    "bad_share": Gauge("credit_bad_share", "Доля bad среди заявок дня"),
    "pred_bad_share": Gauge("credit_predicted_bad_share", "Доля заявок, которым модель отказала"),
    "mean_age": Gauge("credit_mean_age", "Средний возраст заявителей"),
    "drift_share": Gauge("credit_feature_drift_share", "Доля признаков с p-value < 0.05"),
    "min_p": Gauge("credit_feature_drift_min_p_value", "Минимальный p-value дрифта по 20 признакам"),
    "proba_p": Gauge("credit_prediction_drift_p_value", "p-value KS-теста для предсказанных вероятностей"),
    "approval_gap": Gauge("credit_approval_gap", "Доля одобрений мужчин минус доля одобрений женщин"),
}
feature_p = Gauge("credit_feature_drift_p_value", "p-value дрифта по признаку", ["feature"])
gap_5d = Gauge("credit_approval_gap_5d", "Разрыв одобрений м−ж, среднее за 5 дней")
day_number = Gauge("credit_day", "Номер дня в цикле симуляции")
phase = Enum("credit_drift_phase", "Какой дрифт подмешан", states=["clean", "data_drift", "concept_drift"])
injected = Gauge("credit_injected", "Параметры подмешанного дрифта", ["param"])
threshold = Gauge("credit_alert_threshold", "Порог алерта из калибровки на днях без дрифта", ["name"])

model, meta, _, test = load_artifacts()
for name, value in json.loads((ART / "thresholds.json").read_text()).items():
    threshold.labels(name).set(value)
start_http_server(8000)

rng = np.random.default_rng(int(os.environ.get("SEED", 0)))
gaps = deque(maxlen=5)
while True:
    for day, (state, params) in enumerate(SCHEDULE, 1):
        m = day_metrics(model, meta, test, make_day(test, N_DAY, rng, **params))
        for feature, p in m.pop("p_values").items():
            feature_p.labels(feature).set(p)
        for key, value in m.items():
            GAUGES[key].set(value)
        gaps.append(m["approval_gap"])
        if len(gaps) == gaps.maxlen:
            gap_5d.set(np.mean(gaps))
        day_number.set(day)
        phase.state(state)
        injected.labels("age_shift").set(params.get("age_shift", 0))
        injected.labels("concept").set(params.get("concept", 0))
        print(f"day {day:2d} {state:13s} f1={m['f1']:.3f} f1_est={m['f1_est']:.3f} auc={m['roc_auc']:.3f} "
              f"min_p={m['min_p']:.1e} proba_p={m['proba_p']:.3f}", flush=True)
        time.sleep(DAY_SECONDS)
