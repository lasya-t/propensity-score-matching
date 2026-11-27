"""Observational data: did installing the carrier's app reduce 6-month churn?

Nobody was randomised. Engaged, longer-tenure, younger customers install the app more AND churn less, so a
straight comparison credits the app with their loyalty. The app's true effect is fixed at TRUE_EFFECT.
A 'satisfaction' variable also drives both, but isn't in the dataset unless `observe_satisfaction`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRUE_EFFECT = -0.04  # installing the app lowers 6-month churn probability by 4 points (less near the 1% floor)


def true_att(df: pd.DataFrame) -> float:
    """The effect on those who installed it, from the simulated potential outcomes (unknowable in real data)."""
    return float(df.loc[df.app_installed, "_true_effect"].mean())


def make_customers(n: int = 30_000, seed: int = 0, observe_satisfaction: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.gamma(2.0, 14, n).clip(1, 120)
    age = rng.normal(42, 13, n).clip(18, 85)
    engagement = rng.beta(2, 3, n)              # share of days with data use
    postpaid = rng.random(n) < 0.65
    satisfaction = rng.normal(0, 1, n)          # survey score; often not in the warehouse
    logit_app = -1.2 + 3.0 * engagement + 0.012 * tenure - 0.035 * (age - 42) + 0.6 * postpaid + 0.5 * satisfaction
    app = rng.random(n) < 1 / (1 + np.exp(-logit_app))
    base = 0.34 - 0.0018 * tenure - 0.22 * engagement - 0.06 * postpaid + 0.0012 * (age - 42) - 0.05 * satisfaction
    p0 = np.clip(base, 0.01, 0.95)                  # churn probability without the app
    p1 = np.clip(base + TRUE_EFFECT, 0.01, 0.95)    # ...and with it; the floor caps the effect for loyal customers
    p_churn = np.where(app, p1, p0)
    df = pd.DataFrame({"tenure_months": tenure.round(1), "age": age.round(0), "engagement": engagement.round(3),
                       "postpaid": postpaid, "app_installed": app, "churned": rng.random(n) < p_churn,
                       "_true_effect": p1 - p0})
    if observe_satisfaction:
        df["satisfaction"] = satisfaction.round(2)
    return df


CONFOUNDERS = ["tenure_months", "age", "engagement", "postpaid"]
