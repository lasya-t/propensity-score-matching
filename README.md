# propensity-score-matching

Does installing the carrier's app reduce churn? Nobody was randomised: engaged, long-tenure, younger
customers install it more, **and** they churn less anyway. This repo estimates the app's effect from
observational data with propensity score matching, inverse probability weighting, regression and DoWhy, on
simulated data where the true effect is known. It then asks the uncomfortable question: what if one
confounder isn't in the warehouse?

## Data

30,000 customers. Tenure, age, engagement and postpaid status drive both the app install and churn. A
**satisfaction score** drives both too, but in the "observed" version of the data it isn't recorded, as is
often the case when survey data lives somewhere else.

The app lowers 6-month churn by 4 points, except near a 1% floor for very loyal customers. So the true
effect on those who installed it is **−0.0368**, computed from the simulated potential outcomes.

## Results (`PYTHONPATH=src python -m psm`)

| Adjusting for | Naive | Regression | Matching (ATT) | Matching 95% CI | IPW (ATT) |
|---|---|---|---|---|---|
| observed confounders only | −0.0917 | −0.0556 | −0.0529 | [−0.0646, −0.0409] | −0.0528 |
| + satisfaction score | −0.0917 | −0.0343 | −0.0283 | [−0.0435, −0.0207] | −0.0305 |
| *truth* | | | *−0.0368* | | |

- **The naive comparison is 2.5× the true effect.** App users churn 9.2 points less, but most of that
  difference was there before the app.
- **Matching balances what it's given.** Before matching, engagement differs by 0.54 standard deviations
  and age by −0.38. After 1:1 nearest-neighbour matching on the logit of the propensity score (caliper 0.2
  SD), every standardised mean difference is under 0.02.
- **But balance on observed variables says nothing about the missing one.** Without satisfaction, all three
  methods agree on about −0.053, which is 44% too large, and the confidence interval **excludes the
  truth**. Methods agreeing with each other here means they share the same blind spot.
- With satisfaction recorded, the estimates bracket the truth, and the matching interval contains it.

### DoWhy's refuters

On the observed data (satisfaction missing, estimate biased):

| Refuter | Result | Verdict |
|---|---|---|
| placebo treatment (shuffled) | +0.0002 | passes |
| add a random common cause | −0.0529 (unchanged) | passes |
| re-estimate on 80% subsets | −0.0532 | passes |

**Every refuter passes on a biased estimate.** They check that the estimator behaves sensibly, not whether
the causal graph is missing a variable.

**A DoWhy quirk.** With `backdoor.propensity_score_weighting`, the placebo refuter first reported an
effect of **+0.045**, which made the analysis look broken. `estimate_effect` writes `propensity_score` and a
dozen weight columns into the model's own data, and the refuter copies that data, so the shuffled treatment
was weighted with scores fitted to the real one. With those columns removed before refuting, the placebo
effect is +0.0002. `causal.py` does this, and the report prints both versions.

### Sensitivity: the E-value

The matched risk ratio is 0.662, which gives an **E-value of 2.39**. To explain the whole effect away, an
unmeasured confounder would need a risk-ratio association of at least 2.39 with both app installs and churn.
The real hidden factor is weaker: satisfaction's top half is 1.27× as likely to install and its bottom half
is 1.79× as likely to churn. So the E-value correctly says "the effect is real". It doesn't say "the size is
right", and satisfaction still inflated the size by 44%. An E-value bounds whether an effect exists, not
how big it is.

## Run

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m psm      # ~1 minute (bootstrap + refuters)
pytest -q
```
