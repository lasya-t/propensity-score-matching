"""python -m psm"""
import warnings

import pandas as pd

from psm.causal import estimate_and_refute
from psm.data import CONFOUNDERS, make_customers, true_att
from psm.estimate import bootstrap, confounder_strength, e_value, ipw_att, match, naive, regression

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)


def main() -> None:
    df = make_customers()
    print(f"customers={len(df)}  installed the app={df.app_installed.mean():.1%}  churned={df.churned.mean():.1%}")
    print(f"true effect on those who installed it (ATT): {true_att(df):.4f}")
    rows = []
    for label, covs in [("observed data (no satisfaction score)", CONFOUNDERS),
                        ("if satisfaction were recorded", CONFOUNDERS + ["satisfaction"])]:
        m, md = match(df, covs)
        w, wd = ipw_att(df, covs)
        lo, hi = bootstrap(lambda x: match(x, covs)[0], df, reps=100)
        rows.append({"adjusting for": label, "naive": round(naive(df), 4), "regression": round(regression(df, covs), 4),
                     "matching (ATT)": round(m, 4), "matching 95% CI": f"[{lo:.4f}, {hi:.4f}]",
                     "IPW (ATT)": round(w, 4), "max |SMD| after matching": max(abs(v) for v in md["smd_after"].values())})
    print("\n" + pd.DataFrame(rows).to_string(index=False))
    print("\nbalance before matching (SMD):", match(df, CONFOUNDERS)[1]["smd_before"])
    print("\n== DoWhy on the observed data: estimate + refuters")
    print("left as DoWhy leaves it:", estimate_and_refute(df, CONFOUNDERS, clean=False))
    print("propensity columns removed:", estimate_and_refute(df, CONFOUNDERS))
    print("\n== sensitivity:", e_value(df, CONFOUNDERS), " actual hidden confounder:", confounder_strength(df))


if __name__ == "__main__":
    main()
