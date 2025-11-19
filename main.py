import os
import numpy as np
import pandas as pd
from src.utils import load_data
from src.preprocess import prepare_time_series, impute_missing
from src.eda import plot_time_series, plot_pollutant_distribution, detect_abnormal
from src.models import HybridForecaster, evaluate_forecast
from src.clustering import cluster_index_values, plot_cluster_distribution
from src.seasonal import monthly_summary, categorize_months, seasonal_insight, plot_monthly
import matplotlib.pyplot as plt


DATA_PATH = '/Users/antojonith/Desktop/air-quality/data/air_quality_coimbatore.csv'
PLOTS_DIR = 'plots'

os.makedirs(PLOTS_DIR, exist_ok=True)


def run_all():
    print('Loading data...')
    df = load_data(DATA_PATH)

    print('Preparing time series...')
    ts = prepare_time_series(df)
    ts_imputed = impute_missing(ts)

    print('Running EDA...')
    plot_time_series(ts_imputed, outpath=f'{PLOTS_DIR}/timeseries.png')
    plot_pollutant_distribution(df, outpath=f'{PLOTS_DIR}/pollutant_dist.png')

    outliers = detect_abnormal(ts_imputed)
    print('Detected outliers (if any):')
    print(outliers)

    # ---------------------------------------------------------
    #  FORECASTING SECTION ADDED HERE
    # ---------------------------------------------------------
    print("\nTraining forecasting model...")

    series = ts_imputed["Index Value"]
    values = series.values

    split = int(len(values) * 0.8)
    train_series = series.iloc[:split]
    test_series = series.iloc[split:]

    # Train hybrid forecaster
    model = HybridForecaster()
    model.fit(train_series)

    # Predict step-by-step
    preds = []
    full_series = train_series.copy()

    for actual in test_series:
        next_val = model.predict_next(full_series)
        preds.append(next_val)

        # Extend full_series (required for hybrid ARIMA pipeline)
        next_index = full_series.index[-1] + pd.Timedelta(days=1)
        full_series.loc[next_index] = actual

    preds = np.array(preds)
    y_true = test_series.values

    # Evaluate forecast
    metrics = evaluate_forecast(y_true, preds)
    print("\nForecasting Performance:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    # Plot predicted vs actual
    plt.figure(figsize=(10, 5))
    plt.plot(y_true, label="Actual")
    plt.plot(preds, label="Predicted")
    plt.legend()
    plt.title("Predicted vs Actual Index Value")
    plt.savefig(f"{PLOTS_DIR}/forecast_vs_actual.png")
    plt.close()

    print("Forecast plot saved to plots/forecast_vs_actual.png")

    # ---------------------------------------------------------
    #  CLUSTERING
    # ---------------------------------------------------------
    print('\nClustering...')
    ts_for_cluster = ts_imputed.copy()
    ts_clustered, centers = cluster_index_values(ts_for_cluster.ffill())
    print('Cluster centers:', centers)
    plot_cluster_distribution(ts_clustered, outpath=f'{PLOTS_DIR}/cluster_dist.png')

    # ---------------------------------------------------------
    #  SEASONAL ANALYSIS
    # ---------------------------------------------------------
    print('Seasonal analysis...')
    monthly = monthly_summary(ts_imputed.ffill())
    cats = categorize_months(monthly)
    insight = seasonal_insight(cats, monthly)

    print("\nSeasonal Insights:")
    print(insight)

    plot_monthly(monthly, outpath=f'{PLOTS_DIR}/monthly_avg.png')

    print("\nAll analysis completed successfully.")


if __name__ == "__main__":
    run_all()
