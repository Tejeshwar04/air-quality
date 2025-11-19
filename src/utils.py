import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def load_data(path):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.rename(columns={"date": "Date"})
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def train_test_split_series(series, test_size=0.2):
    n = len(series)
    test_n = max(1, int(n * test_size))
    train = series.iloc[:-test_n]
    test = series.iloc[-test_n:]
    return train, test


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))