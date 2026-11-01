"""Per-prediction explanation: how much does each input push the result?

For every feature we replace the person's value with a typical ("reference") value and
measure how the probability of the predicted class changes. A positive number means the
person's own value pushes towards the predicted class. Model-agnostic and fast (13 predictions).
"""
from __future__ import annotations

import pandas as pd

from . import schema


def explain(model, x: dict, label_index: int, reference: dict) -> list[dict]:
    base_row = {c: x[c] for c in schema.FEATURES}
    base = float(model.predict_proba(pd.DataFrame([base_row]))[0][label_index])
    rows = []
    for col in schema.FEATURES:
        alt = dict(base_row)
        alt[col] = reference[col]
        p = float(model.predict_proba(pd.DataFrame([alt]))[0][label_index])
        rows.append({"feature": col, "value": x[col], "reference": reference[col], "effect": base - p})
    # Blood pressure is two inputs but one idea: report them together
    sd = [r for r in rows if r["feature"] in ("Systolic", "Diastolic")]
    rows = [r for r in rows if r["feature"] not in ("Systolic", "Diastolic")]
    alt = dict(base_row); alt["Systolic"], alt["Diastolic"] = reference["Systolic"], reference["Diastolic"]
    p = float(model.predict_proba(pd.DataFrame([alt]))[0][label_index])
    rows.append({"feature": "Blood Pressure", "value": f"{x['Systolic']}/{x['Diastolic']}",
                 "reference": f"{reference['Systolic']}/{reference['Diastolic']}", "effect": base - p})
    rows.sort(key=lambda r: -abs(r["effect"]))
    return rows
