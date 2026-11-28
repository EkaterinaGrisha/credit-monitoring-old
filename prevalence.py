import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from common import ART, FEATURES, REPORTS, estimated_f1, load_artifacts, make_day

model, meta, _, test = load_artifacts()
thresholds = json.loads((ART / "thresholds.json").read_text())
rng = np.random.default_rng(7)

rows = []
for share in np.arange(0.05, 0.71, 0.05).round(2):
    for _ in range(500):
        day = make_day(test, 150, rng, bad_share=share)
        proba = model.predict_proba(day[FEATURES])[:, 1]
        pred = proba >= meta["threshold"]
        rows.append({"share": share, "f1": f1_score(day["bad"], pred),
                     "f1_est": estimated_f1(proba, pred, meta["calibration"]),
                     "precision": precision_score(day["bad"], pred, zero_division=0),
                     "recall": recall_score(day["bad"], pred), "roc_auc": roc_auc_score(day["bad"], proba)})
days = pd.DataFrame(rows)
summary = days.groupby("share").quantile([0.025, 0.5, 0.975]).unstack()

# если модель не меняется, recall и доля ложных отказов среди good остаются прежними, а precision зависит только от доли bad
pred = test["proba"] >= meta["threshold"]
tpr, fpr = pred[test["bad"] == 1].mean(), pred[test["bad"] == 0].mean()
grid = np.linspace(0.03, 0.72, 100)
precision = grid * tpr / (grid * tpr + (1 - grid) * fpr)
f1_theory = 2 * precision * tpr / (precision + tpr)

fig, ax = plt.subplots(figsize=(8, 4.5))
for metric, color, label in [("f1", "C0", "F1 по классу bad"), ("f1_est", "C2", "F1 без меток (CBPE)"),
                             ("roc_auc", "C1", "ROC AUC")]:
    ax.fill_between(summary.index, summary[(metric, 0.025)], summary[(metric, 0.975)], color=color, alpha=0.2)
    ax.plot(summary.index, summary[(metric, 0.5)], color=color, marker="o", ms=3, label=f"{label}, медиана и 95% дней")
ax.plot(grid, f1_theory, "k--", lw=1, label="F1 при неизменных TPR и FPR")
ax.axhline(thresholds["f1_low"], color="C3", lw=1, label=f"порог алерта F1 = {thresholds['f1_low']:.3f}")
ax.axvline(test["bad"].mean(), color="grey", lw=1, ls=":")
ax.set_xlabel("доля bad за день (150 заявок)")
ax.set_ylim(0, 1)
ax.legend(loc="lower right", fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(REPORTS / "f1_vs_prevalence.png", dpi=150)

out = summary.xs(0.5, axis=1, level=1).round(3)
out["f1_theory"] = np.interp(out.index, grid, f1_theory).round(3)
out.to_csv(REPORTS / "f1_vs_prevalence.csv")
print(f"TPR={tpr:.3f} FPR={fpr:.3f}")
print(out.to_string())
