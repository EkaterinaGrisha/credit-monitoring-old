import numpy as np
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.presets import ClassificationPreset, DataDriftPreset

from common import CAT, FEATURES, NUM, REPORTS, load_artifacts, make_day, p_values

model, meta, _, test = load_artifacts()
current = make_day(test, len(test), np.random.default_rng(42), age_shift=5, bad_share=0.5)
current["proba"] = model.predict_proba(current[FEATURES])[:, 1]
for df in (test, current):
    df["pred"] = (df["proba"] >= meta["threshold"]).astype(int)

columns = FEATURES + ["proba", "bad"]
definition = DataDefinition(
    numerical_columns=NUM + ["proba"], categorical_columns=CAT + ["bad"],
    classification=[BinaryClassification(target="bad", prediction_labels="pred", prediction_probas="proba", pos_label=1)],
)
report = Report([DataDriftPreset(columns=columns), ClassificationPreset(probas_threshold=meta["threshold"])])
snapshot = report.run(Dataset.from_pandas(current[columns + ["pred"]], data_definition=definition),
                      Dataset.from_pandas(test[columns + ["pred"]], data_definition=definition))
REPORTS.mkdir(exist_ok=True)
snapshot.save_html(str(REPORTS / "evidently_age5_bad50.html"))

p = p_values(snapshot)
print("p < 0.05:", {c: f"{v:.1e}" for c, v in sorted(p.items(), key=lambda kv: kv[1]) if v < 0.05})
for m in snapshot.dict()["metrics"]:
    if m["metric_name"].split("(")[0] in ("F1Score", "RocAuc", "Precision", "Recall"):
        print(m["metric_name"].split("(")[0], m["value"])
