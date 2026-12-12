"""Geo incrementality test for a paid social campaign: design, readout and validation.

Simulation study. Market-level daily conversions are generated from a latent-factor model
(shared national trend + weekly seasonality + market-specific loadings + noise), the
standard way geo-test methods (e.g., Meta's GeoLift, Google's TBR/CausalImpact) are
validated. A known true lift is planted in the treated markets so the method's accuracy
can be checked against the truth.

Steps
 1. Design: pick treatment markets and test length by simulated power (placebo tests on
    pre-period data), the same logic GeoLift's market selection uses.
 2. Readout: synthetic control (non-negative weights summing to 1 over control markets,
    fit on the pre-period) gives the counterfactual; lift = actual - counterfactual.
 3. Inference: placebo-in-space permutation test (each control market treated as fake
    treatment) for a p-value, plus a placebo-in-time distribution for a 95% interval.
 4. Business readout: incremental conversions, incremental revenue and iROAS.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).parent
(ROOT / "charts").mkdir(exist_ok=True)
(ROOT / "data").mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
BLUE, GREY, RED = "#1a73e8", "#9aa0a6", "#d93025"
rng = np.random.default_rng(2026)

# ---------------- 1. Simulated market panel ----------------
N_MKT, PRE, TEST = 40, 120, 28          # 40 markets, 120 pre-period days, 28-day test
T = PRE + TEST
TRUE_LIFT = 0.08                        # planted: +8% conversions in treated markets
AOV, SPEND = 62.0, 45_000.0             # assumed average order value and test media spend

size = np.exp(rng.normal(np.log(400), 0.7, N_MKT))           # baseline daily conversions per market
t = np.arange(T)
trend = 1 + 0.0012 * t + 0.08 * np.sin(2 * np.pi * t / 365)
weekly = 1 + 0.12 * np.isin(t % 7, [5, 6])
f1 = rng.normal(0, 1, T).cumsum() * 0.004                       # national demand shock
f2 = np.sin(2 * np.pi * t / 30)                                 # monthly promo cycle
load1, load2 = rng.normal(1, 0.3, N_MKT), rng.normal(0, 0.04, N_MKT)
mu = size[:, None] * trend * weekly * (1 + load1[:, None] * f1 + load2[:, None] * f2)
y0 = rng.poisson(mu * np.exp(rng.normal(0, 0.03, mu.shape)))    # untreated outcome
markets = [f"Market_{i+1:02d}" for i in range(N_MKT)]


def synth(y_tr, y_ctrl, pre):
    """Synthetic control on indexed series: each market is divided by its own pre-period mean,
    then non-negative weights summing to 1 are fit so the weighted control index tracks the
    treated index in the pre-period. The counterfactual is that index times the treated level."""
    k = y_ctrl.shape[0]
    ctrl_ix = y_ctrl / y_ctrl[:, :pre].mean(1, keepdims=True)
    tr_ix = y_tr / y_tr[:pre].mean()
    a, b = ctrl_ix[:, :pre].T, tr_ix[:pre]
    obj = lambda w: np.mean((a @ w - b) ** 2)
    jac = lambda w: 2 * a.T @ (a @ w - b) / len(b)
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},)
    w = minimize(obj, np.full(k, 1 / k), jac=jac, bounds=[(0, 1)] * k, constraints=cons, method="SLSQP").x
    cf = (ctrl_ix.T @ w) * y_tr[:pre].mean()
    return w, cf


def lift_estimate(y_tr, y_ctrl, pre, test):
    _, cf = synth(y_tr, y_ctrl, pre)
    post = slice(pre, pre + test)
    return y_tr[post].sum() / cf[post].sum() - 1, cf


# ---------------- 2. Design: choose treated markets and duration by simulated power ----------------
# Candidate designs: k treated markets (mid-sized, so they are representative), 21 or 28 days.
order = np.argsort(size)
mid = order[8:32]                                               # avoid the smallest/largest markets
designs = []
for k in [3, 5, 8]:
    for dur in [21, 28]:
        cand = rng.choice(mid, size=k, replace=False)
        ctrl_idx = np.setdiff1d(np.arange(N_MKT), cand)
        # placebo-in-time on pre-period only: shift the "test window" back, estimate fake lifts
        fake = []
        for end in range(60, PRE - dur + 1, 4):
            ytr = y0[cand, :end + dur].sum(0)
            ef, _ = lift_estimate(ytr, y0[ctrl_idx, :end + dur], end, dur)
            fake.append(ef)
        sd = np.std(fake)
        mde = 2.8 * sd                                           # ~80% power, two-sided alpha .05
        designs.append({"treated_markets": k, "days": dur, "placebo_sd": round(float(sd), 4),
                        "mde": round(float(mde), 4), "markets": [markets[i] for i in cand]})
designs_df = pd.DataFrame(designs)
feasible = designs_df[designs_df.mde <= 0.06].sort_values(["treated_markets", "days"])
chosen = (feasible.iloc[0] if len(feasible) else designs_df.sort_values("mde").iloc[0]).to_dict()
treat_idx = np.array([markets.index(m) for m in chosen["markets"]])
ctrl_idx = np.setdiff1d(np.arange(N_MKT), treat_idx)
DUR = int(chosen["days"])
T_USE = PRE + DUR

# ---------------- 3. Run the test: apply the true lift, then read it out ----------------
y = y0[:, :T_USE].astype(float).copy()
y[treat_idx, PRE:] = rng.poisson(mu[treat_idx, PRE:T_USE] * (1 + TRUE_LIFT))
y_tr = y[treat_idx].sum(0)
est, cf = lift_estimate(y_tr, y[ctrl_idx], PRE, DUR)
w, _ = synth(y_tr, y[ctrl_idx], PRE)
pre_mape = np.mean(np.abs(cf[:PRE] - y_tr[:PRE]) / y_tr[:PRE])

# placebo in space: each control market pretends to be treated
placebo = []
for j in ctrl_idx:
    others = np.setdiff1d(ctrl_idx, [j])
    e, _ = lift_estimate(y[j], y[others], PRE, DUR)
    placebo.append(e)
placebo = np.array(placebo)
p_value = (np.sum(np.abs(placebo) >= abs(est)) + 1) / (len(placebo) + 1)

# placebo in time for an interval: distribution of fake lifts in the pre-period
fake = []
for end in range(60, PRE - DUR + 1, 2):
    e, _ = lift_estimate(y_tr[:end + DUR], y[ctrl_idx, :end + DUR], end, DUR)
    fake.append(e)
fake = np.array(fake)
ci = (est - np.quantile(fake, 0.975), est - np.quantile(fake, 0.025))

inc_conv = y_tr[PRE:].sum() - cf[PRE:].sum()
inc_rev = inc_conv * AOV
res = {
    "design_grid": designs, "chosen_design": {k: chosen[k] for k in ["treated_markets", "days", "mde", "markets"]},
    "true_lift": TRUE_LIFT, "estimated_lift": round(float(est), 4),
    "ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)], "p_value_placebo_in_space": round(float(p_value), 4),
    "pre_period_mape": round(float(pre_mape), 4), "incremental_conversions": int(round(inc_conv)),
    "incremental_revenue": int(round(inc_rev)), "spend": SPEND, "iroas": round(float(inc_rev / SPEND), 2),
    "top_control_weights": {markets[ctrl_idx[i]]: round(float(w[i]), 3) for i in np.argsort(-w)[:5]},
}

# ---------------- 4. Validation: repeat the whole readout 200 times with fresh noise ----------------
sims = []
for s in range(200):
    r = np.random.default_rng(s)
    ys = r.poisson(mu[:, :T_USE] * np.exp(r.normal(0, 0.03, (N_MKT, T_USE)))).astype(float)
    ys[treat_idx, PRE:] = r.poisson(mu[treat_idx, PRE:T_USE] * (1 + TRUE_LIFT))
    e, _ = lift_estimate(ys[treat_idx].sum(0), ys[ctrl_idx], PRE, DUR)
    sims.append(e)
sims = np.array(sims)
res["validation"] = {"runs": 200, "mean_estimate": round(float(sims.mean()), 4),
                     "bias": round(float(sims.mean() - TRUE_LIFT), 4),
                     "rmse": round(float(np.sqrt(np.mean((sims - TRUE_LIFT) ** 2))), 4),
                     "share_within_2pp": round(float(np.mean(np.abs(sims - TRUE_LIFT) <= 0.02)), 3)}
json.dump(res, open(ROOT / "results.json", "w"), indent=1)

pd.DataFrame(y.T, columns=markets).assign(day=np.arange(T_USE)).to_csv(ROOT / "data" / "market_daily_conversions.csv", index=False)

# ---------------- charts ----------------
fig, ax = plt.subplots(figsize=(10, 3.8))
d = np.arange(T_USE)
ax.plot(d, y_tr, color=BLUE, lw=1.4, label="Treated markets (actual)")
ax.plot(d, cf, color=GREY, lw=1.4, ls="--", label="Synthetic control (counterfactual)")
ax.axvspan(PRE, T_USE, color="#e8f0fe")
ax.text(PRE + 1, ax.get_ylim()[1] * 0.97, "Paid social test", va="top", fontsize=9)
ax.set_xlabel("Day"); ax.set_ylabel("Daily conversions"); ax.legend(frameon=False, loc="upper left")
ax.set_title(f"Geo test readout: +{est:.1%} incremental conversions (true +{TRUE_LIFT:.0%}), p = {p_value:.3f}", loc="left")
plt.tight_layout(); plt.savefig(ROOT / "charts" / "01_readout.png"); plt.close()

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.hist(placebo * 100, bins=15, color=GREY, label="Placebo markets (no ads)")
ax.axvline(est * 100, color=RED, lw=2, label=f"Treated: {est:+.1%}")
ax.set_xlabel("Estimated lift (%)"); ax.set_ylabel("Markets"); ax.legend(frameon=False)
ax.set_title("Treated lift vs. placebo lifts in untreated markets", loc="left")
plt.tight_layout(); plt.savefig(ROOT / "charts" / "02_placebo.png"); plt.close()

fig, ax = plt.subplots(figsize=(8, 3.4))
for dur, mk in [(21, "o"), (28, "s")]:
    sub = designs_df[designs_df.days == dur]
    ax.plot(sub.treated_markets, sub.mde * 100, marker=mk, label=f"{dur}-day test")
ax.axhline(6, color=RED, ls=":", lw=1); ax.text(3, 6.2, "6% target MDE", color=RED, fontsize=8)
ax.set_xlabel("Treated markets"); ax.set_ylabel("Minimum detectable lift (%)"); ax.legend(frameon=False)
ax.set_title("Design: smallest test that can detect a 6% lift", loc="left")
plt.tight_layout(); plt.savefig(ROOT / "charts" / "03_power.png"); plt.close()

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.hist(sims * 100, bins=25, color=BLUE)
ax.axvline(TRUE_LIFT * 100, color=RED, lw=2, label="True lift (8%)")
ax.set_xlabel("Estimated lift (%) across 200 simulated tests"); ax.legend(frameon=False)
ax.set_title("Validation: the method recovers the planted effect", loc="left")
plt.tight_layout(); plt.savefig(ROOT / "charts" / "04_validation.png"); plt.close()

print(json.dumps({k: v for k, v in res.items() if k != "design_grid"}, indent=1))
print(designs_df[["treated_markets", "days", "placebo_sd", "mde"]].to_string())
