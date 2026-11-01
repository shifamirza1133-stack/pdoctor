"""Synthetic stand-in for the Kaggle 'Sleep Health and Lifestyle Dataset'.

Used ONLY when the real CSV is not present in data/. It reproduces the same
columns/format (including the 'Blood Pressure' string and the literal 'None'
label) so the whole pipeline behaves identically on the real file.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OCCUPATIONS = {
    "Nurse": 0.19, "Doctor": 0.19, "Engineer": 0.16, "Lawyer": 0.12, "Teacher": 0.10,
    "Accountant": 0.08, "Salesperson": 0.06, "Software Engineer": 0.04,
    "Scientist": 0.03, "Sales Representative": 0.02, "Manager": 0.01,
}

PROFILES = {
    "None":        dict(age=(39, 8), dur=(7.2, .6), q=(7.6, 1.0), act=(58, 17), stress=(4.4, 1.4),
                        hr=(69, 3.5), steps=(7000, 1400), sys=(120, 5), dia=(79, 4), bmi=[.78, .20, .02]),
    "Sleep Apnea": dict(age=(48, 7), dur=(7.0, .8), q=(6.9, 1.3), act=(55, 20), stress=(5.6, 1.8),
                        hr=(76, 5), steps=(5600, 1700), sys=(134, 7), dia=(88, 5), bmi=[.10, .58, .32]),
    "Insomnia":    dict(age=(44, 7), dur=(6.3, .55), q=(5.8, 1.1), act=(42, 17), stress=(6.8, 1.4),
                        hr=(75, 5), steps=(5600, 1900), sys=(129, 7), dia=(85, 5), bmi=[.30, .55, .15]),
}
BMI = ["Normal", "Overweight", "Obese"]


def generate(n: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = rng.choice(list(PROFILES), size=n, p=[.586, .207, .207])
    occ = rng.choice(list(OCCUPATIONS), size=n, p=np.array(list(OCCUPATIONS.values())) / sum(OCCUPATIONS.values()))
    rows = []
    for i in range(n):
        p = PROFILES[labels[i]]
        sys_ = int(np.clip(rng.normal(*p["sys"]), 100, 175))
        dia = int(np.clip(rng.normal(*p["dia"]), 60, 110))
        dia = min(dia, sys_ - 25)
        bmi = rng.choice(BMI, p=p["bmi"])
        if bmi == "Normal" and rng.random() < .06:
            bmi = "Normal Weight"  # real data has both spellings -> exercises cleaning
        label = labels[i]
        if rng.random() < .03:  # small label noise, as in real clinical data
            label = rng.choice(list(PROFILES))
        rows.append({
            "Person ID": i + 1,
            "Gender": rng.choice(["Male", "Female"]),
            "Age": int(np.clip(rng.normal(*p["age"]), 27, 59)),
            "Occupation": occ[i],
            "Sleep Duration": round(float(np.clip(rng.normal(*p["dur"]), 5.4, 8.5)), 1),
            "Quality of Sleep": int(np.clip(round(rng.normal(*p["q"])), 4, 9)),
            "Physical Activity Level": int(np.clip(round(rng.normal(*p["act"]) / 5) * 5, 30, 90)),
            "Stress Level": int(np.clip(round(rng.normal(*p["stress"])), 3, 8)),
            "BMI Category": bmi,
            "Blood Pressure": f"{sys_}/{dia}",
            "Heart Rate": int(np.clip(round(rng.normal(*p["hr"])), 65, 86)),
            "Daily Steps": int(np.clip(round(rng.normal(*p["steps"]) / 100) * 100, 3000, 10000)),
            "Sleep Disorder": label,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(generate().head())
