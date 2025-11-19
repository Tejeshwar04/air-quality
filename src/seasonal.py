import pandas as pd
import matplotlib.pyplot as plt


def monthly_summary(ts):
    df = ts.copy()
    df['month'] = df.index.month
    monthly = df.groupby('month')['Index Value'].mean()
    return monthly


def categorize_months(monthly_series):
    # use quantiles to categorize
    q1 = monthly_series.quantile(0.33)
    q2 = monthly_series.quantile(0.66)

    categories = {}

    for m, v in monthly_series.items():
        if v <= q1:
            categories[m] = 'Clean'
        elif v <= q2:
            categories[m] = 'Moderate'
        else:
            categories[m] = 'High'

    return categories


def seasonal_insight(categories, monthly_series):
    high = [m for m, c in categories.items() if c == 'High']

    insight = f"Months with consistently high pollution: {high}.\n"
    insight += "Monthly averages:\n"

    for m, v in monthly_series.items():
        insight += f" - {m}: {v:.1f}\n"

    return insight


def plot_monthly(monthly_series, outpath='plots/monthly_avg.png'):
    plt.figure(figsize=(8, 4))
    monthly_series.plot(marker='o')
    plt.title('Monthly average Index Value')
    plt.xlabel('Month')
    plt.ylabel('Avg Index Value')
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
