import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

# Parameters
BOND_TICKER = "ZN=F"     # 10-Year T-Note Futures (alternative: "IEF" or "TLT")
GOLD_TICKER = "GC=F"     # Gold Futures (alternative: "GLD")
SP500_TICKER = "^GSPC"   # S&P 500 Index
ENERGY_TICKER = "XLE"    # S&P 500 Energy Select Sector proxy ETF
MA_DAYS = 1750           # Shared moving average window in trading days (~7 years)


def build_rebased_ratio(close_df: pd.DataFrame, num_ticker: str, den_ticker: str, ma_days: int):
    """Align two close series on their longest common history and compute rebased ratio + MA."""
    pair = close_df[[num_ticker, den_ticker]].dropna(how="any").sort_index()
    num_perf = (pair[num_ticker] / pair[num_ticker].iloc[0]) * 100.0
    den_perf = (pair[den_ticker] / pair[den_ticker].iloc[0]) * 100.0
    ratio = (num_perf / den_perf) * 100.0
    ma = ratio.rolling(window=ma_days, min_periods=ma_days).mean()
    return ratio, ma


def create_regime_window(ratio: pd.Series, ma: pd.Series, title: str, ylabel: str):
    """Create a standalone figure window colored green above MA and red below MA."""
    fig, ax = plt.subplots(figsize=(12, 6))

    # Match the OS/GUI window title to the graph title
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title(title)

    x = np.arange(len(ratio))
    y = ratio.to_numpy()
    ma_vals = ma.to_numpy()

    for i in range(1, len(x)):
        if np.isnan(ma_vals[i]) or np.isnan(ma_vals[i - 1]):
            ax.plot(x[i - 1 : i + 1], y[i - 1 : i + 1], color="slategray", linewidth=1.3)
        else:
            seg_color = "forestgreen" if y[i] >= ma_vals[i] else "crimson"
            ax.plot(x[i - 1 : i + 1], y[i - 1 : i + 1], color=seg_color, linewidth=1.5)

    ax.plot(x, ma_vals, color="navy", linestyle="--", linewidth=1.4, label=f"{MA_DAYS}-Day MA")
    ax.plot([], [], color="forestgreen", linewidth=2, label="Above MA")
    ax.plot([], [], color="crimson", linewidth=2, label="Below MA")

    tick_step = max(len(ratio) // 8, 1)
    tick_positions = np.arange(0, len(ratio), tick_step)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([ratio.index[pos].strftime("%Y-%m-%d") for pos in tick_positions])

    #ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    fig.tight_layout()
    return fig


# 1. Download maximum available daily history for all four tickers
tickers = [BOND_TICKER, GOLD_TICKER, SP500_TICKER, ENERGY_TICKER]
data = yf.download(
    tickers,
    period="max",
    interval="1d",
    auto_adjust=True,
    progress=False,
)
close = data["Close"]

# 2. Compute both relative performance indices and their 1750-day moving averages
bond_gold_ratio, bond_gold_ma = build_rebased_ratio(close, BOND_TICKER, GOLD_TICKER, MA_DAYS)
sp500_en_ratio, sp500_en_ma = build_rebased_ratio(close, SP500_TICKER, ENERGY_TICKER, MA_DAYS)

# 3. Create two separate windows with matching window titles
create_regime_window(
    bond_gold_ratio,
    bond_gold_ma,
    title=f"BOND vs GOLD market relative performance index ({BOND_TICKER}/{GOLD_TICKER})",
    ylabel="Index (Base = 100)",
)

create_regime_window(
    sp500_en_ratio,
    sp500_en_ma,
    title=f"STOCK vs ENERGY market relative performance index ({SP500_TICKER}/{ENERGY_TICKER})",
    ylabel="Index (Base = 100)",
)

# Display both windows simultaneously
plt.show()