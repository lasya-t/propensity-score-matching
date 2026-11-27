import warnings

import numpy as np
import pytest

from psm.causal import estimate_and_refute
from psm.data import CONFOUNDERS, make_customers, true_att
from psm.estimate import e_value, ipw_att, match, naive, regression

warnings.filterwarnings("ignore")
ALL = CONFOUNDERS + ["satisfaction"]


@pytest.fixture(scope="module")
def df():
    return make_customers(20_000, seed=2)


def test_naive_comparison_is_badly_biased(df):
    assert naive(df) < 2 * true_att(df)


def test_matching_balances_covariates(df):
    _, d = match(df, ALL)
    assert max(abs(v) for v in d["smd_before"].values()) > 0.3
    assert max(abs(v) for v in d["smd_after"].values()) < 0.05


def test_with_all_confounders_estimates_are_close(df):
    truth = true_att(df)
    for est in (match(df, ALL)[0], ipw_att(df, ALL)[0], regression(df, ALL)):
        assert abs(est - truth) < 0.015


def test_missing_confounder_biases_every_method_the_same_way(df):
    truth = true_att(df)
    for est in (match(df, CONFOUNDERS)[0], ipw_att(df, CONFOUNDERS)[0], regression(df, CONFOUNDERS)):
        assert est < truth - 0.008


def test_refuters_pass_even_when_a_confounder_is_missing(df):
    r = estimate_and_refute(df, CONFOUNDERS, sims=5)
    assert abs(r["placebo_effect"]) < 0.01
    assert abs(r["with_random_common_cause"] - r["estimate_att"]) < 0.005


def test_e_value_is_above_one(df):
    assert e_value(df, CONFOUNDERS)["e_value"] > 1.5
