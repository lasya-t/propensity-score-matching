"""The same question through DoWhy: state the graph, identify, estimate, then try to refute."""
from __future__ import annotations

import logging
import warnings

import pandas as pd
from dowhy import CausalModel

warnings.filterwarnings("ignore")
logging.getLogger("dowhy").setLevel(logging.ERROR)


def model(df: pd.DataFrame, covs: list[str]) -> CausalModel:
    data = df[covs + ["app_installed", "churned"]].copy()
    data["app_installed"] = data.app_installed.astype(bool)
    data["churned"] = data.churned.astype(int)
    edges = "; ".join(f"{c} -> app_installed; {c} -> churned" for c in covs)
    return CausalModel(data=data, treatment="app_installed", outcome="churned",
                       graph=f"digraph {{ {edges}; app_installed -> churned; }}")


def estimate_and_refute(df: pd.DataFrame, covs: list[str], sims: int = 20, clean: bool = True) -> dict:
    m = model(df, covs)
    ident = m.identify_effect(proceed_when_unidentifiable=True)
    est = m.estimate_effect(ident, method_name="backdoor.propensity_score_weighting", target_units="att",
                            method_params={"weighting_scheme": "ips_weight"})
    out = {"estimate_att": round(float(est.value), 4)}
    # estimate_effect writes propensity_score and weight columns into the model's own data. Refuters copy that
    # data, so a permuted treatment would be weighted with scores fitted to the real one. Drop them first.
    if clean:
        m._data = m._data[covs + ["app_installed", "churned"]]
    placebo = m.refute_estimate(ident, est, method_name="placebo_treatment_refuter", placebo_type="permute",
                                num_simulations=sims)
    rcc = m.refute_estimate(ident, est, method_name="random_common_cause", num_simulations=sims)
    subset = m.refute_estimate(ident, est, method_name="data_subset_refuter", subset_fraction=0.8,
                               num_simulations=sims)
    out["placebo_effect"] = round(float(placebo.new_effect), 4)
    out["with_random_common_cause"] = round(float(rcc.new_effect), 4)
    out["on_80%_subsets"] = round(float(subset.new_effect), 4)
    return out
