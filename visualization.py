import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D  # for 3D plotting
from metrics import _map_cluster_labels_to_true
from matplotlib.patches import Patch


def plot_clusters(X, Xdot, labels, method_name="Clustering", cluster_names=None, mode="auto"):
    """
    Combined plotting for clusters:
    - mode="auto": 3D if X has >=2 dims and user didn't force 2D, otherwise 2D (or 1D x vs xdot).
    - mode="2d": force 2D projection (x[:,0], x[:,1] or x vs xdot if 1D)
    - mode="3d": force 3D plot (requires X.shape[1] >= 2, else falls back to 2D)
    """

    # safety
    X = np.asarray(X)
    Xdot = np.asarray(Xdot)
    labels = np.asarray(labels)

    unique_labels = np.unique(labels)
    n_clusters = unique_labels.size
    # map arbitrary labels (e.g. -1 from DBSCAN) to color indices
    label_to_idx = {lab: i for i, lab in enumerate(unique_labels)}
    color_idx = np.array([label_to_idx[l] for l in labels])

    colors = list(plt.cm.tab10.colors)
    cmap = plt.cm.get_cmap('tab10')

    # decide plotting mode
    if mode == "auto":
        use_3d = (X.shape[1] >= 2)
    elif mode == "3d":
        use_3d = (X.shape[1] >= 2)
    else:
        use_3d = False

    # ---- Global plot ----
    main_fig = True
    if use_3d:
        main_fig = plt.figure(figsize=(10, 7))
        ax = main_fig.add_subplot(111, projection='3d')
        # remove default pane background and grid to get a clean white 3D plot
        try:
            # Matplotlib >=3.2 API
            ax.set_facecolor('white')
            ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        except Exception:
            try:
                # older API
                ax.w_xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
                ax.w_yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
                ax.w_zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            except Exception:
                pass
        # disable grid and ticks (graduations)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        try:
            ax.set_zticks([])
        except Exception:
            # some mpl versions raise for z ticks when not available
            pass

        # use discrete colors mapped by label index
        pts = [ax.scatter(X[labels == lab, 0], X[labels == lab, 1], Xdot[labels == lab, 1],
                          color=colors[i % len(colors)], s=1, alpha=0.8,
                          label=(cluster_names[i] if cluster_names and i < len(cluster_names) else f'Cluster {lab}'))
               for i, lab in enumerate(unique_labels)]
        ax.set_xlabel('x coordinate')
        ax.set_ylabel('y coordinate')
        # increase label padding to avoid clipping when saving
        ax.set_zlabel('velocity (y component)', labelpad=12)
        ax.set_title(f'{method_name} (3D Cluster Plot)')
        # no colorbar for discrete clusters, only legend
        ax.legend(loc='upper left')
        # make room on right/top so z label and ticks aren't clipped when saving
        try:
            main_fig.tight_layout()
        except Exception:
            pass
        main_fig.subplots_adjust(right=0.88, top=0.92)
        plt.show()
    else:
        # create and keep a reference to the 2D figure so we can return it
        main_fig = plt.figure(figsize=(10, 7))
        if X.shape[1] == 1:
            # 1D case: scatter x vs xdot with discrete colors
            for i, lab in enumerate(unique_labels):
                mask = (labels == lab)
                plt.scatter(X[mask, 0], Xdot[mask, 0], color=colors[i % len(colors)], alpha=0.7, s=5,
                            label=(cluster_names[i] if cluster_names and i < len(cluster_names) else f'Cluster {lab}'))
            plt.title(f'{method_name} (x vs x_dot)')
            plt.xlabel('position (x)')
            plt.ylabel('velocity (x_dot)')
        else:
            # 2D projection: quiver background in light grey lines without box shading
            plt.gca().set_facecolor('white')
            # plot vector field lightly
            plt.quiver(X[:, 0], X[:, 1], Xdot[:, 0], Xdot[:, 1], angles='xy', scale=500, color='lightgrey', alpha=0.4)
            # plot points per cluster with discrete colors
            for i, lab in enumerate(unique_labels):
                mask = (labels == lab)
                plt.scatter(X[mask, 0], X[mask, 1], color=colors[i % len(colors)], alpha=0.7, s=1,
                            label=(cluster_names[i] if cluster_names and i < len(cluster_names) else f'Cluster {lab}'))
            plt.title(f'{method_name} (2D projection)')
            plt.xlabel('x coordinate')
            plt.ylabel('y coordinate')
        # discrete legend only
        plt.legend(frameon=False)
        try:
            main_fig.tight_layout()
        except Exception:
            pass
        plt.show()

    # ---- Per-cluster plots ----
    # create subplots (2D or 3D depending on use_3d)
    if n_clusters == 0:
        return main_fig, None

    if use_3d:
        cluster_fig, axes = plt.subplots(1, n_clusters, figsize=(4 * n_clusters, 4), subplot_kw={'projection': '3d'})
    else:
        cluster_fig, axes = plt.subplots(1, n_clusters, figsize=(4 * n_clusters, 4), sharex=True, sharey=True)

    if n_clusters == 1:
        axes = [axes]

    for k_idx, lab in enumerate(unique_labels):
        ax_k = axes[k_idx]
        idx = (labels == lab)
        xk = X[idx]
        xdotk = Xdot[idx]
        color = colors[k_idx % len(colors)]
        name = cluster_names[k_idx] if (cluster_names is not None and k_idx < len(cluster_names)) else f'Cluster {lab}'

        if use_3d:
            # remove pane background and ticks for per-cluster 3D axes as well
            try:
                ax_k.set_facecolor('white')
                ax_k.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
                ax_k.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
                ax_k.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            except Exception:
                try:
                    ax_k.w_xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
                    ax_k.w_yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
                    ax_k.w_zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
                except Exception:
                    pass
            ax_k.grid(False)
            ax_k.set_xticks([])
            ax_k.set_yticks([])
            try:
                ax_k.set_zticks([])
            except Exception:
                pass
            ax_k.scatter(xk[:, 0], xk[:, 1], xdotk[:, 1], c=color, s=10, alpha=0.7)
            ax_k.set_xlabel('x[0]')
            ax_k.set_ylabel('x[1]')
            ax_k.set_zlabel('xdot[1]')
        else:
            if X.shape[1] == 1:
                ax_k.scatter(xk[:, 0], xdotk[:, 0], c=color, alpha=0.6)
                ax_k.set_xlabel('x')
                ax_k.set_ylabel('x_dot')
            else:
                ax_k.quiver(xk[:, 0], xk[:, 1], xdotk[:, 0], xdotk[:, 1],
                            angles='xy', scale=500, color=color, alpha=0.7)
                ax_k.scatter(xk[:, 0], xk[:, 1], color=color, alpha=0.5, s=10)
                ax_k.set_xlabel('x[0]')
                ax_k.set_ylabel('x[1]')

        ax_k.set_title(f'Positions and speeds - {name}')

    plt.suptitle(f'Positions and speeds for every cluster ({method_name})')
    try:
        cluster_fig.tight_layout()
    except Exception:
        pass
    plt.show()

    # return the main/global figure (for saving the overall plot) and the per-cluster axes
    return (main_fig if main_fig is not None else cluster_fig), axes

def plot_true_vs_pred_correctness(X, Xdot, true_labels, pred_labels,
                                  method_name="Prediction correctness",
                                  cluster_names=None, mode="2d"):
    """
    Create a figure with 2 subplots:
     - left: X vs Xdot (quiver if 2D) colored by true_labels
     - right: same plot but points are green if predicted label (after mapping)
              matches true label, red otherwise.

    Parameters
    - X: (N, d)
    - Xdot: (N, d)
    - true_labels: (N,)
    - pred_labels: (N,)
    - cluster_names: optional list for true label names (order follows np.unique(true_labels))
    - mode: '2d' or 'auto' (auto uses 2D when X has >=2 dims)
    Returns (fig, axes)
    """
    X = np.asarray(X)
    Xdot = np.asarray(Xdot)
    true_labels = np.asarray(true_labels)
    pred_labels = np.asarray(pred_labels)

    # map predicted labels to best matching true labels (if possible)
    try:
        pred_mapped = _map_cluster_labels_to_true(true_labels, pred_labels)
    except Exception:
        pred_mapped = pred_labels.copy()

    correct = (pred_mapped == true_labels)

    # plotting mode
    use_3d = False
    if mode == "auto":
        use_3d = (X.shape[1] >= 2)
    elif mode == "3d":
        use_3d = (X.shape[1] >= 2)

    # colors for true clusters
    colors = list(plt.cm.tab10.colors)
    unique_true = np.unique(true_labels)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), squeeze=False)
    ax_left = axes[0, 0]
    ax_right = axes[0, 1]

    # Left: true labels
    if X.shape[1] == 1:
        for i, lab in enumerate(unique_true):
            mask = (true_labels == lab)
            ax_left.scatter(X[mask, 0], Xdot[mask, 0],
                            color=colors[i % len(colors)], s=20, alpha=0.7,
                            label=(cluster_names[i] if cluster_names and i < len(cluster_names) else f'Cluster {lab}'))
        ax_left.set_xlabel('x')
        ax_left.set_ylabel('x_dot')
        ax_left.set_title('True labels')
        ax_left.legend(frameon=False)
    else:
        ax_left.set_facecolor('white')
        ax_left.quiver(X[:, 0], X[:, 1], Xdot[:, 0], Xdot[:, 1],
                       angles='xy', scale=500, color='lightgrey', alpha=0.4)
        for i, lab in enumerate(unique_true):
            mask = (true_labels == lab)
            ax_left.scatter(X[mask, 0], X[mask, 1],
                            color=colors[i % len(colors)], s=10, alpha=0.7,
                            label=(cluster_names[i] if cluster_names and i < len(cluster_names) else f'Cluster {lab}'))
        ax_left.set_xlabel('x[0]')
        ax_left.set_ylabel('x[1]')
        ax_left.set_title('True labels')
        ax_left.legend(frameon=False)

    # Right: correctness (green = correct, red = incorrect)
    if X.shape[1] == 1:
        ax_right.scatter(X[correct, 0], Xdot[correct, 0], color='green', s=20, alpha=0.8, label='Correct')
        ax_right.scatter(X[~correct, 0], Xdot[~correct, 0], color='red', s=20, alpha=0.8, label='Incorrect')
        ax_right.set_xlabel('x')
        ax_right.set_ylabel('x_dot')
    else:
        ax_right.set_facecolor('white')
        ax_right.quiver(X[:, 0], X[:, 1], Xdot[:, 0], Xdot[:, 1],
                        angles='xy', scale=500, color='lightgrey', alpha=0.4)
        ax_right.scatter(X[correct, 0], X[correct, 1], color='green', s=10, alpha=0.8, label='Correct')
        ax_right.scatter(X[~correct, 0], X[~correct, 1], color='red', s=10, alpha=0.8, label='Incorrect')
        ax_right.set_xlabel('x[0]')
        ax_right.set_ylabel('x[1]')

    ax_right.set_title(f'{method_name} (green=correct)')
    # combined legend: keep simple correctness legend on right
    legend_patches = [Patch(color='green', label='Correct'), Patch(color='red', label='Incorrect')]
    ax_right.legend(handles=legend_patches, frameon=False)

    plt.suptitle(method_name)
    plt.tight_layout()
    plt.show()
    return fig, (ax_left, ax_right)
