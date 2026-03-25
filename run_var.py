"""
04 — VAR Analysis
Estimates Vector Autoregressions for each sector's conditional volatility
against monetary policy and control variables.
Produces impulse response functions and forecast error variance decompositions.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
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
cond_vol = pd.read_csv(os.path.join(DATA_DIR, "conditional_volatility.csv"), index_col="date", parse_dates=True)

SECTOR_TICKERS = ["XLF", "XLK", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLRE", "XLC", "XLU"]
SECTOR_NAMES = {
    "XLF": "Financials", "XLK": "Technology", "XLE": "Energy",
    "XLV": "Health Care", "XLY": "Cons. Disc.", "XLP": "Cons. Staples",
    "XLI": "Industrials", "XLB": "Materials", "XLRE": "Real Estate",
    "XLC": "Comms", "XLU": "Utilities"
}

macro_cols = ["fed_funds_rate", "vix", "treasury_10y", "credit_spread"]


# ============================================================
# STEP 1: Stationarity Testing (ADF)
# ============================================================
print("="*60)
print("STEP 1: Augmented Dickey-Fuller Stationarity Tests")
print("="*60)
print("\nVAR requires stationary series. Testing levels and first differences.\n")

adf_results = []

def run_adf(series, name):
    """Run ADF test and return results."""
    clean = series.dropna()
    result = adfuller(clean, autolag="AIC")
    return {
        "Variable": name,
        "ADF Stat": result[0],
        "p-value": result[1],
        "Lags Used": result[2],
        "Stationary?": "Yes" if result[1] < 0.05 else "No"
    }

# Test macro variables in levels
for col in macro_cols:
    adf_results.append(run_adf(merged[col], col))

# Test macro variables in first differences
for col in macro_cols:
    adf_results.append(run_adf(merged[col].diff().dropna(), f"d_{col}"))

# Test conditional volatility for a few sectors
for ticker in ["XLF", "XLK", "XLE", "XLRE"]:
    adf_results.append(run_adf(cond_vol[ticker], f"vol_{ticker}"))
    adf_results.append(run_adf(cond_vol[ticker].diff().dropna(), f"d_vol_{ticker}"))

adf_table = pd.DataFrame(adf_results).round(4)
adf_table.to_csv(os.path.join(TABLE_DIR, "adf_tests.csv"), index=False)
print(adf_table.to_string(index=False))


# ============================================================
# STEP 2: Prepare VAR dataset — use differences where needed
# ============================================================
print("\n" + "="*60)
print("STEP 2: Preparing Stationary VAR Dataset")
print("="*60)

# First-difference the macro variables that are non-stationary in levels
# Fed funds rate, treasury yield, and credit spread are typically I(1)
# VIX is borderline — we'll difference it for consistency
var_macro = pd.DataFrame(index=merged.index)
var_macro["d_fed_funds"] = merged["fed_funds_rate"].diff()
var_macro["d_vix"] = merged["vix"].diff()
var_macro["d_treasury_10y"] = merged["treasury_10y"].diff()
var_macro["d_credit_spread"] = merged["credit_spread"].diff()

# Conditional volatility — check ADF results; if non-stationary, difference
# We'll difference all for consistency
var_vol = cond_vol.diff()
var_vol.columns = [f"d_vol_{t}" for t in SECTOR_TICKERS]

var_data_full = var_macro.join(var_vol).dropna()
print(f"VAR dataset shape: {var_data_full.shape}")
print(f"Date range: {var_data_full.index.min().date()} to {var_data_full.index.max().date()}")


# ============================================================
# STEP 3: Lag Selection
# ============================================================
print("\n" + "="*60)
print("STEP 3: Optimal Lag Selection")
print("="*60)

# Use Financials as representative for lag selection
test_data = var_data_full[["d_fed_funds", "d_vix", "d_treasury_10y", "d_credit_spread", "d_vol_XLF"]].dropna()
model_test = VAR(test_data)
lag_selection = model_test.select_order(maxlags=15)

print("\nInformation Criteria by Lag (using Financials):")
print(lag_selection.summary())

# Extract BIC-optimal lag
optimal_lag_bic = lag_selection.selected_orders["bic"]
optimal_lag_aic = lag_selection.selected_orders["aic"]
print(f"\nAIC optimal lag: {optimal_lag_aic}")
print(f"BIC optimal lag: {optimal_lag_bic}")

# Use BIC lag (more conservative) but floor at 2
SELECTED_LAG = max(optimal_lag_bic, 2)
print(f"Selected lag for estimation: {SELECTED_LAG}")


# ============================================================
# STEP 4: Estimate VAR for each sector
# ============================================================
print("\n" + "="*60)
print("STEP 4: VAR Estimation — One model per sector")
print("="*60)

var_results = {}
granger_results = []

for ticker in SECTOR_TICKERS:
    vol_col = f"d_vol_{ticker}"
    var_cols = ["d_fed_funds", "d_vix", "d_treasury_10y", "d_credit_spread", vol_col]
    sector_data = var_data_full[var_cols].dropna()

    # Estimate VAR
    model = VAR(sector_data)
    result = model.fit(SELECTED_LAG)
    var_results[ticker] = result

    # Granger causality: does Fed funds rate Granger-cause sector volatility?
    try:
        gc = grangercausalitytests(
            sector_data[[vol_col, "d_fed_funds"]].values,
            maxlag=SELECTED_LAG,
            verbose=False
        )
        # Get p-value at selected lag
        gc_pval = gc[SELECTED_LAG][0]["ssr_ftest"][1]
    except:
        gc_pval = np.nan

    granger_results.append({
        "Sector": SECTOR_NAMES[ticker],
        "Granger p-value": gc_pval,
        "Significant (5%)": "Yes" if gc_pval < 0.05 else "No",
        "Significant (10%)": "Yes" if gc_pval < 0.10 else "No",
    })

    print(f"  {SECTOR_NAMES[ticker]:18s}  lag={SELECTED_LAG}  "
          f"Granger p={gc_pval:.4f}  {'***' if gc_pval < 0.01 else '**' if gc_pval < 0.05 else '*' if gc_pval < 0.10 else ''}")

granger_table = pd.DataFrame(granger_results).set_index("Sector")
granger_table.to_csv(os.path.join(TABLE_DIR, "granger_causality.csv"))
print(f"\nSaved granger_causality.csv")


# ============================================================
# STEP 5: Impulse Response Functions
# ============================================================
print("\n" + "="*60)
print("STEP 5: Impulse Response Functions")
print("="*60)

IRF_PERIODS = 30  # 30 trading days ≈ 6 weeks

# --- Figure 11: IRF of Fed Funds shock on each sector's volatility ---
print("--- Figure 11: IRFs — Fed Funds → Sector Volatility ---")

fig, axes = plt.subplots(3, 4, figsize=(18, 12), sharex=True)
axes = axes.flatten()

irf_summary = []

for i, ticker in enumerate(SECTOR_TICKERS):
    result = var_results[ticker]
    vol_col = f"d_vol_{ticker}"
    var_cols = ["d_fed_funds", "d_vix", "d_treasury_10y", "d_credit_spread", vol_col]

    irf = result.irf(IRF_PERIODS)

    # Index of impulse variable (fed funds) and response variable (sector vol)
    impulse_idx = var_cols.index("d_fed_funds")
    response_idx = var_cols.index(vol_col)

    # Extract IRF and confidence bands (Monte Carlo, 500 replications)
    irf_values = irf.irfs[:, response_idx, impulse_idx]
    lower_all, upper_all = irf.errband_mc(orth=False, repl=500, signif=0.05, seed=42)
    lower = lower_all[:, response_idx, impulse_idx]
    upper = upper_all[:, response_idx, impulse_idx]

    periods = np.arange(IRF_PERIODS + 1)

    axes[i].plot(periods, irf_values, color="#1f77b4", linewidth=2)
    axes[i].fill_between(periods, lower, upper, alpha=0.2, color="#1f77b4")
    axes[i].axhline(y=0, color="black", linewidth=0.5)
    axes[i].set_title(SECTOR_NAMES[ticker], fontsize=11, fontweight="bold")

    if i >= 8:
        axes[i].set_xlabel("Days After Shock")
    if i % 4 == 0:
        axes[i].set_ylabel("Response")

    # Store cumulative response for summary
    irf_summary.append({
        "Sector": SECTOR_NAMES[ticker],
        "Peak Response": irf_values[1:].max() if irf_values[1:].max() > abs(irf_values[1:].min()) else irf_values[1:].min(),
        "Peak Day": np.argmax(np.abs(irf_values[1:])) + 1,
        "Cumulative (10d)": irf_values[:11].sum(),
        "Cumulative (30d)": irf_values.sum(),
    })

axes[11].set_visible(False)
fig.suptitle("Impulse Response: Fed Funds Rate Shock → Sector Volatility\n(95% Confidence Bands)",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "11_irf_fed_to_vol.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved 11_irf_fed_to_vol.png")

irf_summary_table = pd.DataFrame(irf_summary).set_index("Sector").round(6)
irf_summary_table.to_csv(os.path.join(TABLE_DIR, "irf_summary.csv"))
print("Saved irf_summary.csv")
print(irf_summary_table.to_string())


# --- Figure 12: IRF comparison — overlay all sectors ---
print("\n--- Figure 12: IRF Comparison Overlay ---")
fig, ax = plt.subplots(figsize=(12, 7))

colors = plt.cm.tab10(np.linspace(0, 1, len(SECTOR_TICKERS)))
for i, ticker in enumerate(SECTOR_TICKERS):
    result = var_results[ticker]
    vol_col = f"d_vol_{ticker}"
    var_cols = ["d_fed_funds", "d_vix", "d_treasury_10y", "d_credit_spread", vol_col]

    irf = result.irf(IRF_PERIODS)
    impulse_idx = var_cols.index("d_fed_funds")
    response_idx = var_cols.index(vol_col)
    irf_values = irf.irfs[:, response_idx, impulse_idx]

    ax.plot(np.arange(IRF_PERIODS + 1), irf_values, linewidth=1.5,
            label=SECTOR_NAMES[ticker], color=colors[i])

ax.axhline(y=0, color="black", linewidth=0.5)
ax.set_xlabel("Days After Shock", fontsize=11)
ax.set_ylabel("Response of Sector Volatility", fontsize=11)
ax.set_title("Comparative IRFs: Fed Funds Shock → All Sectors", fontsize=14, fontweight="bold")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "12_irf_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved 12_irf_comparison.png")


# ============================================================
# STEP 6: Forecast Error Variance Decomposition
# ============================================================
print("\n" + "="*60)
print("STEP 6: Forecast Error Variance Decomposition")
print("="*60)

FEVD_PERIODS = 30

# --- Figure 13: FEVD for each sector ---
print("--- Figure 13: FEVD ---")

fig, axes = plt.subplots(3, 4, figsize=(18, 12))
axes = axes.flatten()

fevd_summary = []

for i, ticker in enumerate(SECTOR_TICKERS):
    result = var_results[ticker]
    vol_col = f"d_vol_{ticker}"
    var_cols = ["d_fed_funds", "d_vix", "d_treasury_10y", "d_credit_spread", vol_col]

    fevd = result.fevd(FEVD_PERIODS)
    response_idx = var_cols.index(vol_col)

    # FEVD values: decomp shape is (n_vars, periods, n_vars) — index by response first
    fevd_data = fevd.decomp[response_idx, :, :]

    labels = ["Fed Funds", "VIX", "10Y Treasury", "Credit Spread", "Own Volatility"]
    colors_fevd = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    axes[i].stackplot(range(1, FEVD_PERIODS + 1), fevd_data.T,
                      labels=labels, colors=colors_fevd, alpha=0.8)
    axes[i].set_title(SECTOR_NAMES[ticker], fontsize=10, fontweight="bold")
    axes[i].set_ylim(0, 1)

    if i >= 8:
        axes[i].set_xlabel("Horizon (Days)")
    if i % 4 == 0:
        axes[i].set_ylabel("Share of Variance")

    # Store 30-day decomposition (fevd_data shape: periods × n_vars)
    final_decomp = fevd_data[-1, :]
    fevd_summary.append({
        "Sector": SECTOR_NAMES[ticker],
        "Fed Funds %": final_decomp[var_cols.index("d_fed_funds")] * 100,
        "VIX %": final_decomp[var_cols.index("d_vix")] * 100,
        "10Y Treasury %": final_decomp[var_cols.index("d_treasury_10y")] * 100,
        "Credit Spread %": final_decomp[var_cols.index("d_credit_spread")] * 100,
        "Own Vol %": final_decomp[response_idx] * 100,
    })

axes[11].set_visible(False)
# Add legend to the empty subplot space
handles, labels_leg = axes[0].get_legend_handles_labels()
axes[11] = fig.add_subplot(3, 4, 12)
axes[11].legend(handles, labels_leg, loc="center", fontsize=11)
axes[11].axis("off")

fig.suptitle("Forecast Error Variance Decomposition of Sector Volatility (30-Day Horizon)",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "13_fevd.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved 13_fevd.png")

fevd_table = pd.DataFrame(fevd_summary).set_index("Sector").round(2)
fevd_table.to_csv(os.path.join(TABLE_DIR, "fevd_30day.csv"))
print("\n30-Day Forecast Error Variance Decomposition (%):")
print(fevd_table.to_string())


# ============================================================
# Summary
# ============================================================
print("\n" + "="*60)
print("VAR ANALYSIS COMPLETE")
print("="*60)
print(f"\nSelected lag order: {SELECTED_LAG}")
print(f"Granger causality (Fed → Vol) significant at 5% for: "
      f"{granger_table['Significant (5%)'].value_counts().get('Yes', 0)}/{len(SECTOR_TICKERS)} sectors")
print(f"Granger causality (Fed → Vol) significant at 10% for: "
      f"{granger_table['Significant (10%)'].value_counts().get('Yes', 0)}/{len(SECTOR_TICKERS)} sectors")
print(f"\nFigures saved: 11, 12, 13")
print(f"Tables saved: adf_tests, granger_causality, irf_summary, fevd_30day")
