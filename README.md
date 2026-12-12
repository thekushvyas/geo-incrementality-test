# Geo Incrementality Test for Paid Social: design, readout and validation

How many extra conversions did a paid social campaign really cause? A city-level (geo) holdout
test is the standard answer when user-level tracking is incomplete. This project designs the
test, reads it out with a **synthetic control**, attaches a **p-value and 95% interval**, and then
**proves the method works** by checking it against a known true effect.

![Readout](charts/01_readout.png)

## Result

| | Result |
|---|---|
| Design chosen | 3 treated markets, 21-day test (minimum detectable lift 1.7%) |
| Estimated lift | **+8.2%** incremental conversions (true planted lift: +8.0%) |
| 95% interval | **+7.3% to +9.1%** (placebo-in-time) |
| Significance | p = 0.026 (placebo-in-space: the treated lift beats all 37 control markets) |
| Pre-period fit | 2.2% mean absolute percentage error |
| Business readout | ~3,590 incremental conversions, ~$222K incremental revenue, **iROAS 4.9** on $45K spend* |
| Validation (200 re-runs) | mean estimate 8.24%, bias +0.24 pp, RMSE 0.77 pp; **100% of runs within 2 pp of the truth** |

\*Average order value ($62) and spend ($45K) are assumptions for the business readout.

## Method

1. **Simulated market panel.** 40 markets × 141 days of daily conversions (120 pre-period + 21 test) from a latent-factor model:
   a shared national trend, weekend seasonality, a monthly promo cycle, market-specific sensitivity
   and noise. This is how geo-test tools such as Meta's GeoLift and Google's time-based regression
   are validated: plant a known effect, then check that the method recovers it.
2. **Design by power analysis.** For 3, 5 and 8 treated markets and 21 or 28 days, run placebo
   tests on pre-period data only to estimate the noise of the estimator, then convert it into a
   minimum detectable lift. Pick the smallest design that detects a 6% lift.
3. **Synthetic control readout.** Each market is indexed to its own pre-period average, then
   non-negative weights that sum to 1 are fit (SLSQP) so a blend of control markets tracks the
   treated markets before launch. That blend is the counterfactual during the test.
4. **Inference.** *Placebo in space*: pretend each control market was treated and see how often a
   fake lift is as large as the real one (p-value). *Placebo in time*: slide the test window back
   into the pre-period to get the error distribution for a 95% interval.
5. **Validation.** Repeat the full readout 200 times with fresh noise and compare with the truth.

![Placebo](charts/02_placebo.png)
![Power](charts/03_power.png)
![Validation](charts/04_validation.png)

## Takeaways for a real test

- Spend the time on **market selection and pre-period length**: with 120 days of history, 3 well-matched markets were enough to detect a 1.7% lift.
- Report the **interval and the placebo test**, not just the point estimate; a lift that doesn't beat the placebo markets isn't evidence.
- Translate lift into **incremental revenue and iROAS** so the readout answers the budget question.

## Files

```
geo_test.py                        simulation, design, readout, inference, validation, charts
results.json                       every number above, including the full design grid
data/market_daily_conversions.csv  the simulated panel (40 markets x 141 days)
charts/                            readout, placebo, power and validation charts
```

**Run:** `pip install numpy pandas scipy matplotlib` then `python geo_test.py` (about 5 seconds; seeded, so results reproduce).

*Simulated data with a planted effect, so the method can be checked against the truth. Built with AI assistance (Claude); all numbers are real outputs of the code.*
