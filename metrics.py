import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.neighbors import KNeighborsClassifier
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, SpectralClustering
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             homogeneity_score, completeness_score, v_measure_score)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from mode_local import SINDyEMSoft
from mode_global import SINDyMoE



def assign_by_knn(train_X, train_labels, test_X, n_neighbors=1):
    """Map labels from train points to test points by nearest neighbor(s)."""
    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn.fit(train_X, train_labels)
    return knn.predict(test_X)

def _map_cluster_labels_to_true(y_true, y_pred):
    """
    Map predicted cluster labels to true labels using the Hungarian algorithm
    to maximize matching. Unmapped predicted labels keep their original value.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels_true = np.unique(y_true)
    labels_pred = np.unique(y_pred)

    # contingency matrix: rows=true labels, cols=pred labels
    cont = np.zeros((labels_true.size, labels_pred.size), dtype=int)
    for i, lt in enumerate(labels_true):
        for j, lp in enumerate(labels_pred):
            cont[i, j] = int(np.sum((y_true == lt) & (y_pred == lp)))

    # maximize total correct matches
    if cont.size == 0:
        return y_pred.copy()
    row_ind, col_ind = linear_sum_assignment(-cont)

    mapping = {}
    for r, c in zip(row_ind, col_ind):
        mapping[labels_pred[c]] = labels_true[r]

    # apply mapping (leave unmapped preds unchanged)
    mapped = np.array([mapping.get(p, p) for p in y_pred])
    return mapped


def evaluate_methods_on_test(X_train, Xdot_train, X_test, Xdot_test,
                             true_y_train, true_y_test, prior_number_cluster=2,n_test = 10,
                             verbose=False, relabel=True, methods=None):
    """
    Train baseline models on (X_train, Xdot_train), predict on (X_test, Xdot_test),
    compute clustering metrics and return (metrics_df, labels_dict_test, fig).

    New parameter:
      methods: list or iterable of method names to run (e.g. ['GMM','MLP']).
               If None (default) all methods are executed (original behaviour).

    Supported names:
      'KMeans','GMM','DBSCAN','Agglomerative','Spectral','SOM',
      'MLP','SINDy EM','MODE Local','SINDy EM Spatial','SINDy MoE','MLP EM'
    """
    def should_run(name):
        return (methods is None) or (name in methods)

    X_train_full = np.concatenate((X_train, Xdot_train), axis=1)
    X_test_full  = np.concatenate((X_test,  Xdot_test),  axis=1)
    scaler = StandardScaler().fit(X_train_full)
    X_full_train_s = scaler.transform(X_train_full)
    X_full_test_s  = scaler.transform(X_test_full)

    scaler_X = StandardScaler().fit(X_train)
    X_train_s = scaler_X.transform(X_train)
    X_test_s  = scaler_X.transform(X_test)
    scaler_Xdot = StandardScaler().fit(Xdot_train)
    Xdot_train_s = scaler_Xdot.transform(Xdot_train)
    Xdot_test_s  = scaler_Xdot.transform(Xdot_test)

    labels_dict_test = {}
    metrics = []

    # --- KMeans ---
    if should_run('KMeans'):
        kmeans = KMeans(n_clusters=prior_number_cluster, random_state=0).fit(X_train_full)
        labels_dict_test['KMeans'] = kmeans.predict(X_test_full)

    # --- GMM ---
    if should_run('GMM'):
        gmm = GaussianMixture(n_components=prior_number_cluster, covariance_type='full', random_state=42)
        gmm.fit(X_train_full)
        labels_dict_test['GMM'] = gmm.predict(X_test_full)

    # --- DBSCAN (no predict) -> map by knn from train to test ---
    if should_run('DBSCAN'):
        dbscan = DBSCAN(eps=0.5, min_samples=10).fit(X_train_full)
        labels_db_train = dbscan.labels_
        labels_dict_test['DBSCAN'] = assign_by_knn(X_train_full, labels_db_train, X_test_full, n_neighbors=1)

    # --- Agglomerative (no predict) -> map by knn ---
    if should_run('Agglomerative'):
        agglo = AgglomerativeClustering(n_clusters=prior_number_cluster)
        labels_agg_train = agglo.fit_predict(X_train_full)
        labels_dict_test['Agglomerative'] = assign_by_knn(X_train_full, labels_agg_train, X_test_full, n_neighbors=1)

    # --- Spectral (fit on train, then map) ---
    if should_run('Spectral'):
        spectral = SpectralClustering(n_clusters=prior_number_cluster, affinity='nearest_neighbors', random_state=42)
        labels_spec_train = spectral.fit_predict(X_train_full)
        labels_dict_test['Spectral'] = assign_by_knn(X_train_full, labels_spec_train, X_test_full, n_neighbors=1)

    # --- SOM (optional) ---
    if should_run('SOM'):
        try:
            from minisom import MiniSom
            som = MiniSom(10, 10, X_train_full.shape[1], sigma=1.0, learning_rate=0.5)
            som.random_weights_init(X_train_full)
            som.train_random(X_train_full, 100)
            labels_som_train = np.array([som.winner(x)[0]*10 + som.winner(x)[1] for x in X_train_full])
            labels_dict_test['SOM'] = assign_by_knn(X_train_full, labels_som_train, X_test_full, n_neighbors=1)
        except Exception:
            if verbose: print("MiniSom not available -> skipping SOM")

    # --- Supervised MLP: train on concatenated features ---
    if should_run('MLP'):
        mlp = MLPClassifier(hidden_layer_sizes=(100,50), activation='relu',
                            solver='adam', max_iter=1000, random_state=42)
        mlp.fit(X_full_train_s, true_y_train)
        labels_dict_test['MLP'] = mlp.predict(X_full_test_s)

    # --- SINDy EM: train fresh using class SINDyEM if available ---
    alpha_ = 1e-4  # regularization parameter for SINDy
    degree_ = 2  # polynomial degree for SINDy

    if should_run('MODE Local'):
        sindyemsoft = SINDyEMSoft(
            n_clusters=prior_number_cluster,
            degree=degree_,
            alpha=alpha_,
            tol=1e-7,
            verbose=verbose,
        )
        if n_test != 0:
            res = sindyemsoft.fit_restarts(X_train_s, Xdot_train_s,n_runs=n_test)
        else:
            sindyemsoft.fit(X_train_s, Xdot_train_s)
        labels_dict_test['MODE Local'], _ = sindyemsoft.predict(X_test_s, Xdot_test_s)


    if should_run('SINDy MoE'):
        sindymoe = SINDyMoE(
            K=prior_number_cluster,
            hidden=64,
            epochs=500,
            verbose=verbose,
        )
        sindymoe.fit(X_train_s, Xdot_train_s)
        labels_dict_test['SINDy MoE'],_ = sindymoe.predict(X_test_s, Xdot_test_s)


    # --- Compute metrics for each method vs true_y_test ---
    for method, labels in labels_dict_test.items():
        if labels is None or labels.shape[0] != true_y_test.shape[0]:
            if verbose: print(f"Skipping {method}: size mismatch {getattr(labels,'shape',None)} vs {true_y_test.shape}")
            continue
        # if relabeling was not applied earlier, optionally apply it here for metrics/plots:
        if relabel and method not in ('MLP',):  # supervised MLP already uses true labels
            try:
                labels = _map_cluster_labels_to_true(true_y_test, labels)
                labels_dict_test[method] = labels
            except Exception:
                pass
        ari = adjusted_rand_score(true_y_test, labels)
        nmi = normalized_mutual_info_score(true_y_test, labels)
        hom = homogeneity_score(true_y_test, labels)
        comp = completeness_score(true_y_test, labels)
        vm = v_measure_score(true_y_test, labels)
        metrics.append((method, ari, nmi)) #, hom, comp, vm))

    metrics_df = pd.DataFrame(metrics, columns=['Method','ARI','NMI']) #,'Homogeneity','Completeness','V-measure'])
    metrics_df = metrics_df.set_index('Method').round(4)

    # --- Plot table figure ---
    if 0==1:
        fig, ax = plt.subplots(figsize=(8, max(2, 0.6 * len(metrics_df))))
        ax.axis('off')
        tbl = ax.table(cellText=metrics_df.values,
                    colLabels=metrics_df.columns,
                    rowLabels=metrics_df.index,
                    cellLoc='center', rowLoc='center',
                    loc='center')
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10)
        tbl.scale(1, 1.2)
        plt.title("Clustering metrics per method (test set)")
        plt.tight_layout()
    else:
        fig = None

    return metrics_df, labels_dict_test, fig
