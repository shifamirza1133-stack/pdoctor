"""Rule-based health insights shown next to the model prediction."""
from __future__ import annotations

DISCLAIMER = (
    "This tool is a machine-learning screening aid built for educational and "
    "research purposes. It is NOT a medical diagnosis. Please consult a qualified "
    "doctor or sleep specialist for any health concern."
)

LABEL_INFO = {
    "None": dict(
        outcome="NONE, PATIENT IS NOT SUFFERING FROM SLEEP DISORDER!",
        title="No sleep disorder detected",
        summary="Your lifestyle and health indicators look consistent with healthy sleep.",
        tone="good",
    ),
    "Insomnia": dict(
        outcome="INSOMNIA, IS A COMMON SLEEP DISORDER THAT CAN MAKE IT HARD TO FALL ASLEEP OR STAY ASLEEP!",
        title="Insomnia pattern detected",
        summary="Insomnia makes it hard to fall asleep or stay asleep and is often linked to stress and short sleep.",
        tone="warn",
    ),
    "Sleep Apnea": dict(
        outcome="SLEEP APNEA, IS A POTENTIALLY SERIOUS SLEEP DISORDER IN WHICH BREATHING REPEATEDLY STOPS AND STARTS!",
        title="Sleep apnea pattern detected",
        summary="Sleep apnea is a potentially serious condition in which breathing repeatedly stops and starts during sleep.",
        tone="risk",
    ),
}

BASE_TIPS = {
    "None": [
        "Keep a consistent sleep and wake time, even on weekends.",
        "Maintain your current activity level and balanced diet.",
        "Limit screens and caffeine in the hours before bed.",
    ],
    "Insomnia": [
        "Follow a fixed bedtime routine and keep the bedroom dark, cool and quiet.",
        "Avoid caffeine after midday and heavy meals or alcohol close to bedtime.",
        "Try relaxation techniques (breathing, meditation) to lower evening stress.",
        "If poor sleep lasts more than 3 nights a week for over a month, see a doctor; CBT-I is a proven treatment.",
    ],
    "Sleep Apnea": [
        "Book an appointment with a doctor or sleep specialist - a sleep study (polysomnography) is the standard test.",
        "Avoid alcohol and sedatives before bed; try sleeping on your side.",
        "Weight management and regular exercise can noticeably reduce symptoms.",
        "Seek care promptly if you have loud snoring, gasping at night or heavy daytime sleepiness.",
    ],
}


def _f(label, value, status, note):
    return dict(label=label, value=value, status=status, note=note)


def build_insights(x: dict, label: str) -> dict:
    """x is keyed by dataset column names."""
    factors, tips = [], []

    d = x["Sleep Duration"]
    if d < 6:
        factors.append(_f("Sleep duration", f"{d} h", "risk", "Below the 7-9 h recommended for adults."))
        tips.append("Aim to extend sleep towards 7-9 hours by moving bedtime earlier in 15-minute steps.")
    elif d < 7 or d > 9:
        factors.append(_f("Sleep duration", f"{d} h", "warn", "Slightly outside the 7-9 h recommended range."))
    else:
        factors.append(_f("Sleep duration", f"{d} h", "ok", "Within the recommended 7-9 h range."))

    q = x["Quality of Sleep"]
    factors.append(_f("Sleep quality", f"{q}/10", "risk" if q <= 5 else "warn" if q == 6 else "ok",
                      "Low self-rated sleep quality." if q <= 5 else "Moderate." if q == 6 else "Good."))

    s = x["Stress Level"]
    if s >= 7:
        factors.append(_f("Stress level", f"{s}/10", "risk", "High stress is strongly linked to insomnia."))
        tips.append("Schedule daily wind-down time; mindfulness or light stretching helps reduce stress.")
    elif s >= 5:
        factors.append(_f("Stress level", f"{s}/10", "warn", "Moderate stress."))
    else:
        factors.append(_f("Stress level", f"{s}/10", "ok", "Low stress."))

    b = x["BMI Category"]
    factors.append(_f("BMI category", b, {"Normal": "ok", "Overweight": "warn", "Obese": "risk"}[b],
                      "Higher BMI increases sleep-apnea risk." if b != "Normal" else "Healthy range."))
    if b != "Normal":
        tips.append("Gradual weight reduction lowers airway pressure during sleep and improves blood pressure.")

    sy, di = x["Systolic"], x["Diastolic"]
    if sy >= 140 or di >= 90:
        st, note = "risk", "High blood pressure range - have it checked by a doctor."
    elif sy >= 130 or di >= 80:
        st, note = "warn", "Elevated blood pressure."
    else:
        st, note = "ok", "Normal range."
    factors.append(_f("Blood pressure", f"{sy}/{di}", st, note))

    h = x["Heart Rate"]
    factors.append(_f("Resting heart rate", f"{h} bpm", "risk" if h > 100 else "warn" if h > 85 or h < 50 else "ok",
                      "Outside the usual 50-85 bpm resting range." if h > 85 or h < 50 else "Normal."))

    st_ = x["Daily Steps"]
    if st_ < 4000:
        factors.append(_f("Daily steps", f"{st_:,}", "risk", "Very low daily movement."))
        tips.append("Build up towards 7,000-10,000 steps a day with short walks.")
    elif st_ < 7000:
        factors.append(_f("Daily steps", f"{st_:,}", "warn", "Below the 7,000-step target."))
        tips.append("Add a 15-20 minute walk to reach about 7,000 steps a day.")
    else:
        factors.append(_f("Daily steps", f"{st_:,}", "ok", "Meets the activity target."))

    a = x["Physical Activity Level"]
    factors.append(_f("Physical activity", f"{a} min/day", "ok" if a >= 30 else "warn",
                      "Meets the 30 min/day guideline." if a >= 30 else "Below the 30 min/day guideline."))

    info = LABEL_INFO[label]
    return dict(info=info, factors=factors, tips=BASE_TIPS[label] + tips[:4],
                flags=sum(1 for f in factors if f["status"] != "ok"))
