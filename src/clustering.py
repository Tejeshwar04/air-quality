import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt


def cluster_index_values(ts, n_clusters=3):
# ts: DataFrame with Index Value and Date index
    X = ts[['Index Value']].values
    kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(X)
    ts2 = ts.copy()
    ts2['cluster'] = kmeans.labels_
    centers = kmeans.cluster_centers_.flatten()
    ordering = np.argsort(centers)
    # remap labels to low(0), med(1), high(2)
    mapping = {old: new for new, old in enumerate(ordering)}
    ts2['cluster_ordered'] = ts2['cluster'].map(mapping)
    label_map = {0: 'Low', 1: 'Medium', 2: 'High'}
    ts2['cluster_label'] = ts2['cluster_ordered'].map(label_map)
    return ts2, centers


def plot_cluster_distribution(ts_clustered, outpath='plots/cluster_dist.png'):
    counts = ts_clustered['cluster_label'].value_counts().reindex(['Low','Medium','High'])
    plt.figure(figsize=(6,4))
    counts.plot(kind='bar')
    plt.title('Pollution clusters')
    plt.ylabel('Number of days')
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()