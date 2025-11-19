import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def plot_time_series(ts, outpath='plots/timeseries.png'):
    plt.figure(figsize=(12,4))
    plt.plot(ts.index, ts['Index Value'], marker='o')
    plt.title('Index Value — Time Series')
    plt.xlabel('Date')
    plt.ylabel('Index Value')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_pollutant_distribution(df, outpath='plots/pollutant_dist.png'):
    plt.figure(figsize=(8,4))
    order = df['Prominent Pollutant'].value_counts().index
    sns.countplot(data=df, x='Prominent Pollutant', order=order)
    plt.title('Prominent Pollutant Distribution')
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def detect_abnormal(ts, z_thresh=3):
# simple z-score outlier detection on Index Value
    s = ts['Index Value']
    z = (s - s.mean()) / s.std()
    outliers = ts[np.abs(z) > z_thresh]
    return outliers