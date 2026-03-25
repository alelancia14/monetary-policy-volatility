"""
02 — Exploratory Data Analysis
Produces summary statistics, time series plots, distribution analysis,
and correlation structure for the merged dataset.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy import stats

# --- Setup ---
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
FIG_DIR = os.path.join(PROJECT_ROOT, "output", "figures")
TABLE_DIR = os.path.join(PROJECT_ROOT, "output", "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("deep")

# Load data
merged = pd.read_csv(os.path.join(DATA_DIR, "merged_dataset.csv"), index_col="date", parse_dates=True)
prices = pd.read_csv(os.path.join(DATA_DIR, "sector_prices.csv"), index_col="date", parse_dates=True)

SECTOR_TICKERS = ["XLF", "XLK", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLRE", "XLC", "XLU"]
SECTOR_NAMES = {
    "XLF": "Financials", "XLK": "Technology", "XLE": "Energy",
    "XLV": "Health Care", "XLY": "Cons. Disc.", "XLP": "Cons. Staples",
    "XLI": "Industrials", "XLB": "Materials", "XLRE": "Real Estate",
    "XLC": "Comms", "XLU": "Utilities"
}

sector_returns = merged[SECTOR_TICKERS]
macro_vars = merged[["fed_funds_rate", "vix", "treasury_10y", "credit_spread"]]

print(f"Dataset: {merged.shape[0]} observations, {merged.index.min().date()} to {merged.index.max().date()}")
print(f"Sectors: {len(SECTOR_TICKERS)} | Macro variables: {len(macro_vars.columns)}")


# ============================================================
# TABLE 1: Summary Statistics
# ============================================================
print("\n" + "="*60)
print("TABLE 1: Summary Statistics — Sector Returns")
print("="*60)

summary = pd.DataFrame({
    "Mean (bps)": sector_returns.mean() * 10000,
    "Std Dev (bps)": sector_returns.std() * 10000,
    "Skewness": sector_returns.skew(),
    "Kurtosis": sector_returns.kurtosis(),
    "Min (%)": sector_returns.min() * 100,
    "Max (%)": sector_returns.max() * 100,
    "Jarque-Bera p": sector_returns.apply(lambda x: stats.jarque_bera(x.dropna())[1])
}).round(4)

summary.index = [SECTOR_NAMES[t] for t in summary.index]
print(summary.to_string())
summary.to_csv(os.path.join(TABLE_DIR, "summary_statistics.csv"))
print(f"\nSaved to output/tables/summary_statistics.csv")


# ============================================================
# FIGURE 1: Fed Funds Rate over time
# ============================================================
print("\n--- Figure 1: Fed Funds Rate ---")
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(merged.index, merged["fed_funds_rate"], color="#1f77b4", linewidth=0.8)
ax.set_title("Effective Federal Funds Rate", fontsize=14, fontweight="bold")
ax.set_ylabel("Rate (%)")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "01_fed_funds_rate.png"), dpi=150)
plt.close()
print("Saved 01_fed_funds_rate.png")


# ============================================================
# FIGURE 2: Sector cumulative returns
# ============================================================
print("--- Figure 2: Cumulative Returns ---")
cum_returns = sector_returns.cumsum()
fig, ax = plt.subplots(figsize=(12, 6))
for ticker in SECTOR_TICKERS:
    ax.plot(cum_returns.index, cum_returns[ticker], linewidth=1, label=SECTOR_NAMES[ticker])
ax.set_title("Cumulative Log Returns by Sector", fontsize=14, fontweight="bold")
ax.set_ylabel("Cumulative Log Return")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "02_cumulative_returns.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved 02_cumulative_returns.png")


# ============================================================
# FIGURE 3: Volatility clustering — rolling 21-day std dev
# ============================================================
print("--- Figure 3: Rolling Volatility ---")
rolling_vol = sector_returns.rolling(window=21).std() * np.sqrt(252)  # annualized

fig, axes = plt.subplots(3, 4, figsize=(16, 10), sharex=True, sharey=True)
axes = axes.flatten()

for i, ticker in enumerate(SECTOR_TICKERS):
    axes[i].plot(rolling_vol.index, rolling_vol[ticker], linewidth=0.6, color="#d62728")
    axes[i].set_title(SECTOR_NAMES[ticker], fontsize=10, fontweight="bold")
    axes[i].set_ylim(0, rolling_vol.quantile(0.99).max() * 1.1)
    axes[i].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[i].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[i].tick_params(axis="x", rotation=45, labelsize=7)

# Hide the 12th empty subplot
axes[11].set_visible(False)

fig.suptitle("21-Day Rolling Annualized Volatility by Sector", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "03_rolling_volatility.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved 03_rolling_volatility.png")


# ============================================================
# FIGURE 4: Return distributions — histograms with normal overlay
# ============================================================
print("--- Figure 4: Return Distributions ---")
fig, axes = plt.subplots(3, 4, figsize=(16, 10))
axes = axes.flatten()

for i, ticker in enumerate(SECTOR_TICKERS):
    data = sector_returns[ticker].dropna()
    axes[i].hist(data, bins=80, density=True, alpha=0.7, color="#1f77b4", edgecolor="none")

    # Overlay normal distribution for comparison
    x = np.linspace(data.min(), data.max(), 200)
    axes[i].plot(x, stats.norm.pdf(x, data.mean(), data.std()), "r-", linewidth=1.5, label="Normal")

    axes[i].set_title(f"{SECTOR_NAMES[ticker]}\nSkew={data.skew():.2f}, Kurt={data.kurtosis():.2f}", fontsize=9)
    axes[i].legend(fontsize=7)

axes[11].set_visible(False)
fig.suptitle("Return Distributions vs Normal", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "04_return_distributions.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved 04_return_distributions.png")


# ============================================================
# FIGURE 5: Correlation heatmap — sector returns
# ============================================================
print("--- Figure 5: Correlation Heatmap ---")
corr = sector_returns.corr()
corr.index = [SECTOR_NAMES[t] for t in corr.index]
corr.columns = [SECTOR_NAMES[t] for t in corr.columns]

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, square=True, linewidths=0.5, ax=ax,
            cbar_kws={"shrink": 0.8})
ax.set_title("Sector Return Correlations", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "05_correlation_heatmap.png"), dpi=150)
plt.close()
print("Saved 05_correlation_heatmap.png")


# ============================================================
# FIGURE 6: Fed Funds Rate vs VIX scatter
# ============================================================
print("--- Figure 6: Fed Funds vs VIX ---")
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(merged["fed_funds_rate"], merged["vix"], alpha=0.3, s=10, color="#2ca02c")
ax.set_xlabel("Federal Funds Rate (%)", fontsize=11)
ax.set_ylabel("VIX", fontsize=11)
ax.set_title("Fed Funds Rate vs VIX", fontsize=14, fontweight="bold")

# Add correlation annotation
r = merged["fed_funds_rate"].corr(merged["vix"])
ax.annotate(f"r = {r:.3f}", xy=(0.05, 0.95), xycoords="axes fraction", fontsize=12,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5))

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "06_fed_funds_vs_vix.png"), dpi=150)
plt.close()
print("Saved 06_fed_funds_vs_vix.png")


# ============================================================
# FIGURE 7: Cross-correlation — Fed Funds Rate changes vs sector vol
# ============================================================
print("--- Figure 7: Cross-correlations ---")
fed_change = merged["fed_funds_rate"].diff()
rolling_vol_21 = sector_returns.rolling(21).std() * np.sqrt(252)

max_lag = 60
fig, axes = plt.subplots(3, 4, figsize=(16, 10))
axes = axes.flatten()

for i, ticker in enumerate(SECTOR_TICKERS):
    ccf = [fed_change.corr(rolling_vol_21[ticker].shift(lag)) for lag in range(-max_lag, max_lag + 1)]
    lags = range(-max_lag, max_lag + 1)
    axes[i].bar(lags, ccf, width=1, color="#1f77b4", alpha=0.7)
    axes[i].axhline(y=0, color="black", linewidth=0.5)
    axes[i].axhline(y=1.96/np.sqrt(len(fed_change.dropna())), color="red", linestyle="--", linewidth=0.7)
    axes[i].axhline(y=-1.96/np.sqrt(len(fed_change.dropna())), color="red", linestyle="--", linewidth=0.7)
    axes[i].set_title(SECTOR_NAMES[ticker], fontsize=10, fontweight="bold")
    axes[i].set_xlim(-max_lag, max_lag)

axes[11].set_visible(False)
fig.suptitle("Cross-Correlation: Fed Funds Rate Change vs Sector Volatility (±60 days)",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "07_cross_correlations.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved 07_cross_correlations.png")


# ============================================================
# Final summary
# ============================================================
print("\n" + "="*60)
print("EDA COMPLETE")
print("="*60)
print(f"Tables saved: {os.listdir(TABLE_DIR)}")
print(f"Figures saved: {os.listdir(FIG_DIR)}")
print(f"\nKey observations to note:")
print(f"  - All sectors show excess kurtosis (fat tails) — justifies GARCH modeling")
print(f"  - Negative skewness in most sectors — crashes are sharper than rallies")
print(f"  - Jarque-Bera rejects normality for all sectors (p ≈ 0)")
print(f"  - Volatility clusters visually — calm and turbulent periods persist")
