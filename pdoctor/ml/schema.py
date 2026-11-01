"""Single source of truth for the dataset schema, form fields and validation."""
from __future__ import annotations

LABEL = "Sleep Disorder"
GENDERS = ["Female", "Male"]
BMI_ORDER = ["Normal", "Overweight", "Obese"]

NUM_COLS = [
    "Age", "Sleep Duration", "Quality of Sleep", "Physical Activity Level",
    "Stress Level", "Systolic", "Diastolic", "Heart Rate", "Daily Steps",
]
ORD_COLS = ["Gender", "BMI Category"]
OCC_COL = "Occupation"
FEATURES = ["Gender", "Age", "Occupation", "Sleep Duration", "Quality of Sleep",
            "Physical Activity Level", "Stress Level", "BMI Category",
            "Systolic", "Diastolic", "Heart Rate", "Daily Steps"]

# Form definition: drives both the HTML form and server-side validation.
FIELDS = [
    dict(name="gender", col="Gender", label="Gender", kind="select", options=GENDERS),
    dict(name="age", col="Age", label="Age", kind="number", min=18, max=100, step=1, default=35, unit="years"),
    dict(name="occupation", col="Occupation", label="Occupation", kind="select", options=[]),
    dict(name="sleep_duration", col="Sleep Duration", label="Sleep duration", kind="number", min=2, max=14, step=0.1, default=7, unit="hours / night"),
    dict(name="quality_of_sleep", col="Quality of Sleep", label="Quality of sleep", kind="range", min=1, max=10, step=1, default=7, unit="1 (poor) - 10 (excellent)"),
    dict(name="physical_activity", col="Physical Activity Level", label="Physical activity", kind="number", min=0, max=300, step=5, default=45, unit="minutes / day"),
    dict(name="stress_level", col="Stress Level", label="Stress level", kind="range", min=1, max=10, step=1, default=5, unit="1 (calm) - 10 (very high)"),
    dict(name="bmi_category", col="BMI Category", label="BMI category", kind="select", options=BMI_ORDER),
    dict(name="systolic", col="Systolic", label="Blood pressure - systolic", kind="number", min=80, max=220, step=1, default=120, unit="mmHg"),
    dict(name="diastolic", col="Diastolic", label="Blood pressure - diastolic", kind="number", min=40, max=140, step=1, default=80, unit="mmHg"),
    dict(name="heart_rate", col="Heart Rate", label="Resting heart rate", kind="number", min=40, max=140, step=1, default=72, unit="bpm"),
    dict(name="daily_steps", col="Daily Steps", label="Daily steps", kind="number", min=0, max=40000, step=100, default=6000, unit="steps"),
]

INT_COLS = {"Age", "Quality of Sleep", "Physical Activity Level", "Stress Level",
            "Systolic", "Diastolic", "Heart Rate", "Daily Steps"}


def fields_with_occupations(occupations):
    out = []
    for f in FIELDS:
        f = dict(f)
        if f["name"] == "occupation":
            f["options"] = list(occupations)
        out.append(f)
    return out


def validate(data, occupations):
    """Validate raw form/JSON data. Returns (clean_by_column, errors_by_name)."""
    clean, errors = {}, {}
    for f in fields_with_occupations(occupations):
        raw = data.get(f["name"])
        if raw is None or str(raw).strip() == "":
            errors[f["name"]] = "This field is required."
            continue
        if f["kind"] == "select":
            if str(raw) not in f["options"]:
                errors[f["name"]] = "Please choose a valid option."
            else:
                clean[f["col"]] = str(raw)
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            errors[f["name"]] = "Enter a valid number."
            continue
        if val != val or val in (float("inf"), float("-inf")):
            errors[f["name"]] = "Enter a valid number."
        elif not f["min"] <= val <= f["max"]:
            errors[f["name"]] = f"Must be between {f['min']} and {f['max']}."
        else:
            clean[f["col"]] = int(round(val)) if f["col"] in INT_COLS else round(val, 1)
    if "Systolic" in clean and "Diastolic" in clean and clean["Systolic"] <= clean["Diastolic"]:
        errors["diastolic"] = "Diastolic must be lower than systolic."
        clean.pop("Diastolic", None)
    return clean, errors
