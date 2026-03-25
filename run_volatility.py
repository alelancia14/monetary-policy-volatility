"""
03 — Volatility Modeling
Fits GARCH(1,1) and GJR-GARCH(1,1,1) models to each sector's return series.
Extracts conditional volatility for use in the VAR model.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from arch import arch_model
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# --- Setup ---
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
FIG_DIR = os.path.join(PROJECT_ROOT, "output", "figures")
TABLE_DIR = os.path.join(PROJECT_ROOT, "output", "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

# Load data
merged = pd.read_csv(os.path.join(DATA_DIR, "merged_dataset.csv"), index_col="date", parse_dates=True)

SECTOR_TICKERS = ["XLF", "XLK", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLRE", "XLC", "XLU"]
SECTOR_NAMES = {
    "XLF": "Financials", "XLK": "Technology", "XLE": "Energy",
    "XLV": "Health Care", "XLY": "Cons. Disc.", "XLP": "Cons. Staples",
    "XLI": "Industrials", "XLB": "Materials", "XLRE": "Real Estate",
    "XLC": "Comms", "XLU": "Utilities"
}


# ============================================================
# STEP 1: Fit GARCH(1,1) to each sector
# ============================================================
print("="*60)
print("STEP 1: GARCH(1,1) Estimation")
print("="*60)

# Scale returns to percentage for numerical stability (arch library convention)
returns_pct = merged[SECTOR_TICKERS] * 100

garch_results = {}
garch_params = []
cond_vol = pd.DataFrame(index=merged.index)

for ticker in SECTOR_TICKERS:
    y = returns_pct[ticker].dropna()

    # Fit GARCH(1,1) with constant mean
    model = arch_model(y, mean="Constant", vol="Garch", p=1, q=1, dist="normal")
    res = model.fit(disp="off")

    garch_results[ticker] = res

    # Extract conditional volatility (annualized)
    # res.conditional_volatility is daily std dev in percentage points
    cond_vol[ticker] = res.conditional_volatility / 100 * np.sqrt(252)

    # Store parameters
    params = {
        "Sector": SECTOR_NAMES[ticker],
        "mu": res.params.get("mu", np.nan),
        "omega": res.params["omega"],
        "alpha": res.params["alpha[1]"],
        "beta": res.params["beta[1]"],
        "alpha+beta": res.params["alpha[1]"] + res.params["beta[1]"],
        "Log-Lik": res.loglikelihood,
        "AIC": res.aic,
        "BIC": res.bic,
    }
    garch_params.append(params)

    print(f"  {SECTOR_NAMES[ticker]:18s}  alpha={params['alpha']:.4f}  beta={params['beta']:.4f}  "
          f"persistence={params['alpha+beta']:.4f}")

garch_table = pd.DataFrame(garch_params).set_index("Sector").round(4)
garch_table.to_csv(os.path.join(TABLE_DIR, "garch_parameters.csv"))
print(f"\nSaved garch_parameters.csv")


# ============================================================
# STEP 2: Fit GJR-GARCH(1,1,1) — asymmetric model
# ============================================================
print("\n" + "="*60)
print("STEP 2: GJR-GARCH(1,1,1) — Asymmetric Leverage Effects")
print("="*60)

gjr_results = {}
gjr_params = []
cond_vol_gjr = pd.DataFrame(index=merged.index)

for ticker in SECTOR_TICKERS:
    y = returns_pct[ticker].dropna()

    # GJR-GARCH adds gamma term for asymmetry
    model = arch_model(y, mean="Constant", vol="Garch", p=1, o=1, q=1, dist="normal")
    res = model.fit(disp="off")

    gjr_results[ticker] = res
    cond_vol_gjr[ticker] = res.conditional_volatility / 100 * np.sqrt(252)

    params = {
        "Sector": SECTOR_NAMES[ticker],
        "omega": res.params["omega"],
        "alpha": res.params["alpha[1]"],
        "gamma": res.params["gamma[1]"],
        "beta": res.params["beta[1]"],
        "Log-Lik": res.loglikelihood,
        "AIC": res.aic,
        "BIC": res.bic,
    }
    gjr_params.append(params)

    print(f"  {SECTOR_NAMES[ticker]:18s}  alpha={params['alpha']:.4f}  gamma={params['gamma']:.4f}  "
          f"beta={params['beta']:.4f}")

gjr_table = pd.DataFrame(gjr_params).set_index("Sector").round(4)
gjr_table.to_csv(os.path.join(TABLE_DIR, "gjr_garch_parameters.csv"))
print(f"\nSaved gjr_garch_parameters.csv")


# ============================================================
# STEP 3: Model comparison — GARCH vs GJR-GARCH by AIC/BIC
# ============================================================
print("\n" + "="*60)
print("STEP 3: Model Comparison (AIC / BIC)")
print("="*60)

comparison = pd.DataFrame({
    "GARCH AIC": garch_table["AIC"],
    "GJR AIC": gjr_table["AIC"],
    "GARCH BIC": garch_table["BIC"],
    "GJR BIC": gjr_table["BIC"],
})
comparison["AIC Prefers"] = np.where(comparison["GJR AIC"] < comparison["GARCH AIC"], "GJR", "GARCH")
comparison["BIC Prefers"] = np.where(comparison["GJR BIC"] < comparison["GARCH BIC"], "GJR", "GARCH")
comparison.to_csv(os.path.join(TABLE_DIR, "model_comparison.csv"))

print(comparison[["AIC Prefers", "BIC Prefers"]].to_string())
print(f"\nAIC prefers GJR for {(comparison['AIC Prefers']=='GJR').sum()}/{len(SECTOR_TICKERS)} sectors")
print(f"BIC prefers GJR for {(comparison['BIC Prefers']=='GJR').sum()}/{len(SECTOR_TICKERS)} sectors")


# ============================================================
# STEP 4: Select best model per sector and save conditional vol
# ============================================================
print("\n" + "="*60)
print("STEP 4: Save Conditional Volatility (best model per sector)")
print("="*60)

# Use BIC as the selection criterion (more conservative, penalizes complexity)
best_vol = pd.DataFrame(index=merged.index)
for ticker in SECTOR_TICKERS:
    if comparison.loc[SECTOR_NAMES[ticker], "BIC Prefers"] == "GJR":
        best_vol[ticker] = cond_vol_gjr[ticker]
    else:
        best_vol[ticker] = cond_vol[ticker]

best_vol.to_csv(os.path.join(DATA_DIR, "conditional_volatility.csv"))
print("Saved conditional_volatility.csv to data/processed/")


# ============================================================
# FIGURE 8: Conditional volatility time series (best model)
# ============================================================
print("\n--- Figure 8: Conditional Volatility ---")
fig, axes = plt.subplots(3, 4, figsize=(16, 10), sharex=True, sharey=True)
axes = axes.flatten()

for i, ticker in enumerate(SECTOR_TICKERS):
    axes[i].plot(best_vol.index, best_vol[ticker], linewidth=0.6, color="#9467bd")
    axes[i].set_title(SECTOR_NAMES[ticker], fontsize=10, fontweight="bold")
    axes[i].set_ylim(0, best_vol.quantile(0.99).max() * 1.1)
    axes[i].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[i].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[i].tick_params(axis="x", rotation=45, labelsize=7)

axes[11].set_visible(False)
fig.suptitle("GARCH Conditional Volatility by Sector (Annualized)", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "08_conditional_volatility.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved 08_conditional_volatility.png")


# ============================================================
# FIGURE 9: GARCH persistence comparison across sectors
# ============================================================
print("--- Figure 9: Persistence Bar Chart ---")
fig, ax = plt.subplots(figsize=(10, 6))
sectors_sorted = garch_table.sort_values("alpha+beta", ascending=True)
colors = ["#d62728" if x > 0.99 else "#1f77b4" for x in sectors_sorted["alpha+beta"]]
ax.barh(sectors_sorted.index, sectors_sorted["alpha+beta"], color=colors)
ax.axvline(x=1.0, color="black", linestyle="--", linewidth=1, label="Unit root (α+β=1)")
ax.axvline(x=0.99, color="red", linestyle=":", linewidth=1, label="Near unit root")
ax.set_xlabel("α + β (Persistence)", fontsize=11)
ax.set_title("GARCH(1,1) Volatility Persistence by Sector", fontsize=14, fontweight="bold")
ax.legend()
ax.set_xlim(0.9, 1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "09_persistence_comparison.png"), dpi=150)
plt.close()
print("Saved 09_persistence_comparison.png")


# ============================================================
# FIGURE 10: Asymmetry — gamma coefficients from GJR-GARCH
# ============================================================
print("--- Figure 10: Asymmetry (Gamma) Bar Chart ---")
fig, ax = plt.subplots(figsize=(10, 6))
gamma_sorted = gjr_table.sort_values("gamma", ascending=True)
ax.barh(gamma_sorted.index, gamma_sorted["gamma"], color="#ff7f0e")
ax.axvline(x=0, color="black", linewidth=0.5)
ax.set_xlabel("γ (Asymmetry Coefficient)", fontsize=11)
ax.set_title("GJR-GARCH Leverage Effect by Sector", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "10_asymmetry_gamma.png"), dpi=150)
plt.close()
print("Saved 10_asymmetry_gamma.png")


# ============================================================
# STEP 5: Standardized residual diagnostics
# ============================================================
print("\n" + "="*60)
print("STEP 5: Residual Diagnostics")
print("="*60)

print("\nLjung-Box test on standardized squared residuals (lag=10):")
print("(Tests whether GARCH has captured all volatility clustering)")
print(f"{'Sector':<18s} {'Q-stat':>10s} {'p-value':>10s} {'Adequate?':>10s}")
print("-"*50)

from statsmodels.stats.diagnostic import acorr_ljungbox

for ticker in SECTOR_TICKERS:
    res = garch_results[ticker]
    std_resid = res.resid / res.conditional_volatility
    std_resid_sq = std_resid ** 2
    lb = acorr_ljungbox(std_resid_sq.dropna(), lags=[10], return_df=True)
    q_stat = lb["lb_stat"].values[0]
    p_val = lb["lb_pvalue"].values[0]
    adequate = "Yes" if p_val > 0.05 else "No"
    print(f"  {SECTOR_NAMES[ticker]:<18s} {q_stat:>10.2f} {p_val:>10.4f} {adequate:>10s}")

print("\n" + "="*60)
print("VOLATILITY MODELING COMPLETE")
print("="*60)
