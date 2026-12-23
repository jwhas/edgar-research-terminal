"""Step 3: a few PNG charts from quarters.csv (also reused by the Streamlit app)."""
import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import pandas as pd

from config import CHARTS_DIR, QUARTERS_CSV


def load(ticker="NVDA", last_n=16):
    df = pd.read_csv(QUARTERS_CSV)
    return df[df.ticker == ticker].tail(last_n)


def bar_chart(df, col, title, fname, scale=1e9, unit="$B"):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = ["#9db8d9" if d else "#2a6fb0" for d in df.derived_q4]
    ax.bar(df.label, df[col] / scale, color=colors)
    ax.set_title(title, loc="left", fontsize=13)
    ax.set_ylabel(unit)
    ax.tick_params(axis="x", rotation=60, labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0, -0.32, "Lighter bars = Q4, derived as annual minus Q1-Q3",
            transform=ax.transAxes, fontsize=8, color="#666")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / fname, dpi=150)
    plt.close(fig)


def margin_chart(df):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for col, name in [("gross_margin", "Gross"), ("operating_margin", "Operating"),
                      ("net_margin", "Net")]:
        ax.plot(df.label, df[col] * 100, marker="o", label=name)
    ax.set_title(f"{df.ticker.iloc[0]} margins by quarter (%)", loc="left", fontsize=13)
    ax.tick_params(axis="x", rotation=60, labelsize=8)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "margins.png", dpi=150)
    plt.close(fig)


def main():
    import sys
    df = load(sys.argv[1] if len(sys.argv) > 1 else "NVDA")
    bar_chart(df, "revenue", f"{df.ticker.iloc[0]} quarterly revenue", "revenue.png")
    bar_chart(df, "net_income", f"{df.ticker.iloc[0]} quarterly net income", "net_income.png")
    margin_chart(df)
    print(f"saved {len(list(CHARTS_DIR.glob('*.png')))} charts to {CHARTS_DIR.name}/")


if __name__ == "__main__":
    main()
