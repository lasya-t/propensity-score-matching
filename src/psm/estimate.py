"""Estimators of the app's effect on churn (average treatment effect on the treated, ATT, unless noted)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors


def naive(df: pd.DataFrame) -> float:
    return df[df.app_installed].churned.mean() - df[~df.app_installed].churned.mean()


def regression(df: pd.DataFrame, covs: list[str]) -> float:
    """Linear probability model with the confounders as controls (ATE under a linear model)."""
    X = sm.add_constant(df[covs + ["app_installed"]].astype(float))
    return float(sm.OLS(df.churned.astype(float), X).fit().params["app_installed"])


def propensity(df: pd.DataFrame, covs: list[str]) -> np.ndarray:
    X = df[covs].astype(float).to_numpy()
    X = (X - X.mean(0)) / X.std(0)
    return LogisticRegression(max_iter=1000).fit(X, df.app_installed).predict_proba(X)[:, 1]


def smd(df: pd.DataFrame, covs: list[str], weights: np.ndarray | None = None) -> dict:
    """Standardised mean difference per covariate (|SMD| < 0.1 is the usual 'balanced' bar)."""
    w = np.ones(len(df)) if weights is None else weights
    t = df.app_installed.to_numpy()
    out = {}
    for c in covs:
        x = df[c].astype(float).to_numpy()
        m1, m0 = np.average(x[t], weights=w[t]), np.average(x[~t], weights=w[~t])
        s = np.sqrt((x[t].var() + x[~t].var()) / 2)
        out[c] = round(float((m1 - m0) / s), 3)
    return out


def match(df: pd.DataFrame, covs: list[str], caliper: float = 0.2) -> tuple[float, dict]:
    """1:1 nearest-neighbour matching on the logit of the propensity score, with replacement and a caliper
    of `caliper` standard deviations. Returns the ATT and diagnostics."""
    ps = propensity(df, covs)
    logit = np.log(ps / (1 - ps))
    t = df.app_installed.to_numpy()
    nn = NearestNeighbors(n_neighbors=1).fit(logit[~t].reshape(-1, 1))
    dist, idx = nn.kneighbors(logit[t].reshape(-1, 1))
    ok = dist.ravel() <= caliper * logit.std()
    treated = df[t].iloc[ok]
    controls = df[~t].iloc[idx.ravel()[ok]]
    att = treated.churned.mean() - controls.churned.mean()
    matched = pd.concat([treated, controls])
    return float(att), {"treated_matched_%": round(100 * ok.mean(), 1),
                        "distinct_controls_used": int(len(np.unique(idx.ravel()[ok]))),
                        "smd_before": smd(df, covs), "smd_after": smd(matched, covs)}


def ipw_att(df: pd.DataFrame, covs: list[str]) -> tuple[float, dict]:
    """Weight controls by ps / (1 - ps) so they look like the treated group."""
    ps = propensity(df, covs)
    t = df.app_installed.to_numpy()
    w = np.where(t, 1.0, ps / (1 - ps))
    y = df.churned.astype(float).to_numpy()
    att = y[t].mean() - np.average(y[~t], weights=w[~t])
    return float(att), {"max_control_weight": round(float(w[~t].max()), 1), "smd_after": smd(df, covs, w)}


def bootstrap(fn, df: pd.DataFrame, reps: int = 200, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = [fn(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(reps)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def e_value(df: pd.DataFrame, covs: list[str]) -> dict:
    """VanderWeele & Ding's E-value for the matched risk ratio: the minimum strength (as a risk ratio) an
    unmeasured confounder would need with both the app and churn to fully explain the effect away."""
    ps = propensity(df, covs)
    logit = np.log(ps / (1 - ps))
    t = df.app_installed.to_numpy()
    _, idx = NearestNeighbors(n_neighbors=1).fit(logit[~t].reshape(-1, 1)).kneighbors(logit[t].reshape(-1, 1))
    p1 = df[t].churned.mean()
    p0 = df[~t].iloc[idx.ravel()].churned.mean()
    rr = p0 / p1 if p1 < p0 else p1 / p0  # protective effects are inverted first
    return {"matched_risk_ratio": round(float(p1 / p0), 3), "e_value": round(float(rr + np.sqrt(rr * (rr - 1))), 2)}


def confounder_strength(df_full: pd.DataFrame) -> dict:
    """How strongly the hidden satisfaction score is tied to the app and to churn, as risk ratios (top vs
    bottom half), to compare with the E-value."""
    hi = df_full.satisfaction > df_full.satisfaction.median()
    return {"app_rate_ratio": round(float(df_full[hi].app_installed.mean() / df_full[~hi].app_installed.mean()), 2),
            "churn_rate_ratio": round(float(df_full[~hi].churned.mean() / df_full[hi].churned.mean()), 2)}
