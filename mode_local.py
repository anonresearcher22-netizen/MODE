import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Lasso,Ridge
from sklearn.cluster import KMeans
from tqdm.notebook import tqdm
from sklearn.preprocessing import StandardScaler

def sindy_fit(X, Xdot, alpha=0.1, degree=2):
    """
    Régression SINDy (Lasso) sur les monômes polynomiaux jusqu'au degré 'degree' pour chaque composante de Xdot.
    Adapté à n'importe quelle dimension.
    """
    # Génère tous les monômes polynomiaux jusqu'au degré demandé
    poly = PolynomialFeatures(degree, include_bias=True)
    Z = poly.fit_transform(X)
    models = []
    for d in range(Xdot.shape[1]):
        lasso = Lasso(alpha=alpha, fit_intercept=False)
        lasso.fit(Z, Xdot[:,d])
        models.append(lasso.coef_)
    return np.array(models), poly.get_feature_names_out()

def sindy_fit_weighted(X, Xdot, R, alpha=0.1, degree=4, max_iter=10000, tol=1e-6):
    """
    Weighted SINDy fit using responsibilities matrix R (N, K).
    Returns: coefs_list, feature_names
      - coefs_list: list of length K, each element is array shape (d, P) where
        d = output dim (Xdot.shape[1]) and P = number of polynomial features.
      - feature_names: names of polynomial features (length P)
    Notes:
      - Uses weighted row-scaling: Xw = Z * sqrt(w) and yw = Xdot * sqrt(w)
      - Standardizes columns of Xw (without centering) to improve Lasso convergence,
        then rescales coefficients back to original feature scale.
      - If a cluster has (almost) zero effective samples, returns zeros for that cluster.
    """
    X = np.asarray(X)
    Xdot = np.asarray(Xdot)
    R = np.asarray(R, dtype=float)

    if Xdot.ndim == 1:
        Y = Xdot.reshape(-1, 1)
    else:
        Y = Xdot

    N, P_in = X.shape
    _, d = Y.shape
    if R.ndim != 2 or R.shape[0] != N:
        raise ValueError("R must have shape (N, K)")

    poly = PolynomialFeatures(degree, include_bias=True)
    Z = poly.fit_transform(X)          # (N, P)
    feature_names = poly.get_feature_names_out()
    P = Z.shape[1]

    K = R.shape[1]
    coefs_list = []
    eps = 1e-12

    for k in range(K):
        w = R[:, k].astype(float)
        Nk = w.sum()
        if Nk < eps:
            # no effective points for this cluster -> zeros
            coefs_list.append(np.zeros((d, P)))
            continue

        s = np.sqrt(np.clip(w, eps, None))
        Zw = Z * s[:, None]               # weighted design (N, P)
        Yw = Y * s[:, None]               # weighted targets (N, d)

        # standardize columns of Zw without centering (keep intercept column if present)
        col_std = Zw.std(axis=0)
        col_std = np.where(col_std < 1e-12, 1.0, col_std)
        Zw_scaled = Zw / col_std

        models = []
        for out in range(d):
            yw = Yw[:, out]
            lasso = Lasso(alpha=alpha, fit_intercept=False, max_iter=max_iter, tol=tol)
            lasso.fit(Zw_scaled, yw)
            coef_scaled = lasso.coef_
            coef_original = coef_scaled / col_std
            models.append(coef_original)
        coefs_list.append(np.vstack(models))  # shape (d, P)

    return coefs_list, feature_names

def em_sindy(X, Xdot, n_clusters=3, n_iter=10, alpha=0.1, degree=2, init_method='random', penalty=0.0, labels_custom=None):
    """
    EM pour SINDy avec choix d'initialisation des labels :
    - init_method: 'kmeans_x', 'kmeans_xdot', 'kmeans_full', 'random', 'custom'
    Adapté à n'importe quelle dimension.
    """
    N = X.shape[0]
    # Initialisation des labels selon la méthode choisie
    if init_method == 'kmeans_x':
        labels = KMeans(n_clusters=n_clusters, random_state=0).fit(X).labels_
    elif init_method == 'kmeans_xdot':
        labels = KMeans(n_clusters=n_clusters, random_state=0).fit(Xdot).labels_
    elif init_method == 'kmeans_full':
        labels = KMeans(n_clusters=n_clusters, random_state=0).fit(np.concatenate((X,Xdot),axis=1)).labels_
    elif init_method == 'custom':
        labels = labels_custom
    elif init_method == 'random':
        np.random.seed(123)
        labels = np.random.randint(0, n_clusters, size=N)
    else:
        raise ValueError(f"Méthode d'initialisation inconnue: {init_method}")
    losses_history = []
    old_coefs = [None]*n_clusters
    poly = PolynomialFeatures(degree, include_bias=True)
    Z = poly.fit_transform(X)
    feature_names = poly.get_feature_names_out()
    for it in tqdm(range(n_iter), desc="EM SINDy Progress"):
        # M-step: fit SINDy sur chaque cluster
        coefs = []
        for k in range(n_clusters):
            idx = (labels == k)
            if np.sum(idx) > 0:
                coef_k, _ = sindy_fit(X[idx], Xdot[idx], alpha=alpha, degree=degree)
                coefs.append(coef_k)
            else:
                coefs.append(old_coefs[k])
        # E-step: réassigner chaque point au cluster qui reconstruit le mieux sa vitesse
        losses = np.zeros((N, n_clusters))
        for k in range(n_clusters):
            Xdot_pred = np.zeros_like(Xdot)
            for d in range(Xdot.shape[1]):
                Xdot_pred[:,d] = Z @ coefs[k][d]
            losses[:,k] = np.sum((Xdot - Xdot_pred)**2, axis=1)
            losses[:,k] += penalty * np.log(1 + np.sum(labels == k))
        labels = np.argmin(losses, axis=1)
        min_losses = np.min(losses, axis=1)
        losses_history.append(min_losses)
        old_coefs = coefs
        if (it+1) % 25 == 0 or it == 0:
            print(f'EM iter {it+1}: mean loss = {np.mean(min_losses):.4f}')
    return labels, coefs, losses_history, feature_names


def em_sindy_soft(X, Xdot, n_clusters=3, max_iter=150, tol=1e-5, alpha=1e-6, degree=2,
                  seed=0, verbose=True):
    """
    EM with soft assignments (responsibilities R) for the model:
      Xdot_i | z_i=k ~ N( mu_i,k , Sigma_k )
      with mu_i,k = Z(X_i) @ coef_k.T  and independent dims (Sigma_k diagonal).
    - X: (N, d_in)
    - Xdot: (N, d_out)
    Returns: labels, R, coefs_list, sigmas (K x d_out), pis (K,), history (loglik per iter), feature_names
    coefs_list: list length K, each entry array shape (d_out, P) (same format as sindy_fit_weighted)
    """
    X = np.asarray(X)
    Xdot = np.asarray(Xdot)
    rng = np.random.default_rng(seed)

    if Xdot.ndim == 1:
        Y = Xdot.reshape(-1, 1)
    else:
        Y = Xdot
    N = X.shape[0]
    d_out = Y.shape[1]

    # Precompute polynomial features (same basis used by sindy_fit_weighted)
    poly = PolynomialFeatures(degree, include_bias=True)
    Z = poly.fit_transform(X)   # (N, P)
    feature_names = poly.get_feature_names_out()
    P = Z.shape[1]

    # initialize responsibilities randomly and normalize rows
    R = rng.random((N, n_clusters))
    R = R / (R.sum(axis=1, keepdims=True) + 1e-12)

    # initial M-step: fit weighted SINDy to get initial coefs
    coefs_list, _ = sindy_fit_weighted(X, Xdot, R, alpha=alpha, degree=degree)
    # coefs_list: list length K of arrays (d_out, P)

    # initialize pis and sigmas
    pis = np.zeros(n_clusters, dtype=float)
    sigmas = np.zeros((n_clusters, d_out), dtype=float)
    eps = 1e-12
    for k in range(n_clusters):
        w = R[:, k].astype(float)
        Nk = w.sum() + eps
        pis[k] = Nk / N
        coef_k = coefs_list[k]  # (d_out, P)
        if Nk < eps:
            sigmas[k, :] = np.var(Y, axis=0) + 1e-6
        else:
            mu_k = Z @ coef_k.T    # (N, d_out)
            resid = Y - mu_k
            sigmas[k, :] = ((w[:, None] * (resid ** 2)).sum(axis=0) / (Nk + eps))
            sigmas[k, :] = np.maximum(sigmas[k, :], 1e-9)

    history = []
    prev_ll = -np.inf

    for it in range(max_iter):
        # E-step: compute log-responsibilities (up to constant) -> then normalize
        log_resp = np.zeros((N, n_clusters))
        for k in range(n_clusters):
            coef_k = coefs_list[k]            # (d_out, P)
            mu = Z @ coef_k.T                 # (N, d_out)
            s2 = sigmas[k, :].astype(float) + 1e-12   # (d_out,)
            # per-sample log-prob (sum over dims)
            exponent = -0.5 * ( ((Y - mu) ** 2 / s2).sum(axis=1) + np.log(2.0 * np.pi * s2).sum() )
            log_resp[:, k] = np.log(pis[k] + 1e-12) + exponent

        m = log_resp.max(axis=1, keepdims=True)
        R = np.exp(log_resp - m)
        R /= (R.sum(axis=1, keepdims=True) + 1e-12)

        # compute log-likelihood
        ll = np.sum(np.log(np.sum(np.exp(log_resp - m), axis=1) + 1e-300) + m.flatten())
        history.append(ll)

        # M-step: weighted SINDy to update coefs for each cluster
        coefs_list_new, _ = sindy_fit_weighted(X, Xdot, R, alpha=alpha, degree=degree)
        coefs_list = coefs_list_new

        # update pis and sigmas
        for k in range(n_clusters):
            w = R[:, k].astype(float)
            Nk = w.sum() + eps
            pis[k] = Nk / N
            coef_k = coefs_list[k]
            if Nk < eps:
                sigmas[k, :] = np.var(Y, axis=0) + 1e-6
            else:
                mu_k = Z @ coef_k.T
                resid = Y - mu_k
                sigma2 = ((w[:, None] * (resid ** 2)).sum(axis=0) / (Nk + eps))
                sigmas[k, :] = np.maximum(sigma2, 1e-9)

        if verbose and (it % 5 == 0 or it == max_iter - 1):
            pis_print = [round(float(p), 4) for p in pis]
            sig_print = [[round(float(np.sqrt(s)),4) for s in sigmas[k]] for k in range(n_clusters)]
            print(f"Iter {it:03d}  loglik={ll:.6f}  pis={pis_print}  sigs={sig_print}")

        # convergence check
        if ll - prev_ll < tol:
            break
        prev_ll = ll

    # final responsibilities and labels
    log_resp = np.zeros((N, n_clusters))
    for k in range(n_clusters):
        coef_k = coefs_list[k]
        mu = Z @ coef_k.T
        s2 = sigmas[k, :] + 1e-12
        exponent = -0.5 * ( ((Y - mu) ** 2 / s2).sum(axis=1) + np.log(2.0 * np.pi * s2).sum() )
        log_resp[:, k] = np.log(pis[k] + 1e-12) + exponent
    m = log_resp.max(axis=1, keepdims=True)
    R = np.exp(log_resp - m)
    R /= (R.sum(axis=1, keepdims=True) + 1e-12)
    labels = R.argmax(axis=1)

    return labels, R, coefs_list, sigmas, pis, history, feature_names


class SINDyEMSoft:
    """
    Wrapper around em_sindy_soft.
    Usage:
        model = SINDyEMSoft(n_clusters=3, degree=2, alpha=1e-6, max_iter=150, tol=1e-5, seed=0, verbose=True)
        model.fit(X, Xdot)
        labels, R = model.predict(X, Xdot)
    After fit the following attributes are available:
        - coefs_ : list length K of arrays (d_out, P)
        - sigmas_: array (K, d_out)
        - pis_   : array (K,)
        - feature_names_
        - history_
        - R_     : final responsibilities (N,K)
        - labels_: final hard labels (N,)
    """
    def __init__(self, n_clusters=3, degree=2, alpha=1e-4, max_iter=1000, tol=1e-5, seed=0, verbose=True):
        self.n_clusters = int(n_clusters)
        self.degree = int(degree)
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.seed = int(seed)
        self.verbose = bool(verbose)

        self.coefs_ = None
        self.sigmas_ = None
        self.pis_ = None
        self.feature_names_ = None
        self.history_ = None
        self.R_ = None
        self.labels_ = None
        self._is_fitted = False

    def fit(self, X, Xdot):
        """
        Run EM soft clustering and store results.
        """
        labels, R, coefs_list, sigmas, pis, history, feature_names = em_sindy_soft(
            X, Xdot,
            n_clusters=self.n_clusters,
            max_iter=self.max_iter,
            tol=self.tol,
            alpha=self.alpha,
            degree=self.degree,
            seed=self.seed,
            verbose=self.verbose
        )
        self.coefs_ = coefs_list
        self.sigmas_ = np.asarray(sigmas)
        self.pis_ = np.asarray(pis)
        self.feature_names_ = feature_names
        self.history_ = history
        self.R_ = R
        self.labels_ = labels
        self._is_fitted = True
        return self

    def fit_restarts(self, X, Xdot, n_runs=5, seeds=None, val_fraction=0.2, random_state=None, **fit_kwargs):
        """
        Run multiple fits with different random seeds and keep the best model according
        to validation log-likelihood on a held-out fraction of samples.

        Parameters
        ----------
        X, Xdot : arrays
            Full dataset of independent observations.
        n_runs : int
            Number of restarts to try.
        seeds : sequence or None
            Optional list of integer seeds of length n_runs. If None seeds are drawn.
        val_fraction : float
            Fraction of samples held out for validation (0 < val_fraction < 1).
        random_state : int or None
            RNG seed used to generate seeds when seeds is None.
        verbose : bool
            Print progress information.
        **fit_kwargs : passed to each fit() call.

        Returns
        -------
        result : dict
            Contains keys 'best_score', 'best_seed', 'scores' (list), 'seeds' (list).
        """
        X = np.asarray(X)
        Xdot = np.asarray(Xdot)
        N = X.shape[0]
        verbose = self.verbose
        if not (0.0 < val_fraction < 1.0):
            raise ValueError("val_fraction must be in (0,1)")

        # prepare seeds
        rng = np.random.default_rng(random_state)
        if seeds is None:
            seeds = list(rng.integers(0, 2**31 - 1, size=n_runs))
        else:
            if len(seeds) < n_runs:
                raise ValueError("len(seeds) must be >= n_runs")
            seeds = list(seeds[:n_runs])

        # create train/val split indices
        idx = np.arange(N)
        rng.shuffle(idx)
        n_val = max(1, int(np.round(val_fraction * N)))
        val_idx = idx[:n_val]
        train_idx = idx[n_val:]

        best_score = -np.inf
        best_seed = None
        best_model_state = None
        scores = []

        params = dict(n_clusters=self.n_clusters, degree=self.degree, alpha=self.alpha,
                      max_iter=self.max_iter, tol=self.tol, verbose=False)

        for i, sd in enumerate(seeds):
            if verbose:
                print(f"Run {i+1}/{n_runs}  seed={sd}")
            # instantiate a fresh model with same hyperparams
            cand = SINDyEMSoft(**params, seed=int(sd))
            # fit on training split
            try:
                cand.fit(X[train_idx], Xdot[train_idx])
            except Exception as e:
                if verbose:
                    print(f"  fit failed for seed={sd}: {e}")
                scores.append(-np.inf)
                continue

            # evaluate on validation
            try:
                val_score, _ = cand.val_loglik(X[val_idx], Xdot[val_idx])
            except Exception as e:
                if verbose:
                    print(f"  val_loglik failed for seed={sd}: {e}")
                val_score = -np.inf

            scores.append(float(val_score))
            if verbose:
                print(f"  val_loglik={val_score:.4f}")

            if val_score > best_score:
                best_score = val_score
                best_seed = sd
                # copy candidate state into best_model_state by storing necessary attributes
                best_model_state = dict(coefs_=cand.coefs_, sigmas_=cand.sigmas_, pis_=cand.pis_,
                                        feature_names_=cand.feature_names_, history_=cand.history_,
                                        R_=cand.R_, labels_=cand.labels_, degree=cand.degree)

        if best_model_state is None:
            raise RuntimeError("All restarts failed")

        # copy best state into self
        self.coefs_ = best_model_state['coefs_']
        self.sigmas_ = np.asarray(best_model_state['sigmas_'])
        self.pis_ = np.asarray(best_model_state['pis_'])
        self.feature_names_ = best_model_state['feature_names_']
        self.history_ = best_model_state['history_']
        self.R_ = best_model_state['R_']
        self.labels_ = best_model_state['labels_']
        self._is_fitted = True

        return dict(best_score=float(best_score), best_seed=best_seed, scores=scores, seeds=seeds)

    def predict_proba(self, X, Xdot):
        """
        Compute responsibilities R for given (X, Xdot) using fitted parameters.
        Requires model already fitted.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit(X, Xdot) first.")

        X = np.asarray(X)
        Xdot = np.asarray(Xdot)
        if Xdot.ndim == 1:
            Y = Xdot.reshape(-1, 1)
        else:
            Y = Xdot

        # Build polynomial features (deterministic given degree)
        poly = PolynomialFeatures(self.degree, include_bias=True)
        Z = poly.fit_transform(X)   # (N, P)
        N = Z.shape[0]

        K = len(self.coefs_)
        d_out = Y.shape[1]
        log_resp = np.zeros((N, K), dtype=float)
        eps = 1e-12

        # Vectorized per-expert evaluation: compute mu_k (N, d_out) and Gaussian log-prob
        for k in range(K):
            coef_k = np.asarray(self.coefs_[k])  # (d_out, P)
            if coef_k.size == 0:
                # fallback: very low prior if no model
                log_resp[:, k] = -1e12
                continue
            # predicted mean for each sample under expert k
            mu = Z @ coef_k.T  # (N, d_out)

            # sigmas_ stores variance per-dimension (sigma^2)
            s2 = np.asarray(self.sigmas_[k], dtype=float) + eps  # (d_out,)

            # compute per-sample terms: sum over output dims
            # term1 = sum((y - mu)^2 / s2)
            term1 = ((Y - mu) ** 2 / s2).sum(axis=1)
            # term2 = sum(log(2*pi*s2))
            term2 = np.log(2.0 * np.pi * s2).sum()

            # log p(y | x, z=k) = -0.5 * (term1 + term2)
            log_lik = -0.5 * (term1 + term2)

            # add log prior pi_k
            log_resp[:, k] = np.log(self.pis_[k] + eps) + log_lik

        # stabilize and normalize to get responsibilities
        m = log_resp.max(axis=1, keepdims=True)
        R = np.exp(log_resp - m)
        R /= (R.sum(axis=1, keepdims=True) + eps)
        return R

    def predict(self, X, Xdot):
        """
        Return hard labels and responsibilities for given (X, Xdot).
        """
        R = self.predict_proba(X, Xdot)
        labels = R.argmax(axis=1)
        return labels, R

    def predict_Xdot_expectation(self, X):
        """
        Predict expected Xdot under the mixture: E[Xdot|X] = sum_k pi_k * (Z @ coef_k.T)
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit(X, Xdot) first.")
        X = np.asarray(X)
        poly = PolynomialFeatures(self.degree, include_bias=True)
        Z = poly.fit_transform(X)
        K = len(self.coefs_)
        preds = []
        for k in range(K):
            preds.append(Z @ self.coefs_[k].T)  # (N, d_out)
        preds = np.stack(preds, axis=2)  # (N, d_out, K)
        pis = np.asarray(self.pis_).reshape(1, 1, -1)
        expected = (preds * pis).sum(axis=2)  # (N, d_out)
        return expected
    def val_loglik(self, X_val, Xdot_val):
        """
        Compute the marginal log-likelihood of validation pairs (X_val, Xdot_val)
        under the fitted SINDy mixture model.

        Returns:
            total_loglik: float (sum of per-sample log-likelihoods)
            per_sample_loglik: array shape (N,) with per-sample log-likelihoods
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit(X, Xdot) first.")

        X_val = np.asarray(X_val)
        Y = np.asarray(Xdot_val)
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)

        poly = PolynomialFeatures(self.degree, include_bias=True)
        Z = poly.fit_transform(X_val)   # (N, P)
        N = Z.shape[0]

        K = len(self.coefs_)
        d = Y.shape[1]
        eps = 1e-12

        log_comp = np.full((N, K), -1e12, dtype=float)
        for k in range(K):
            coef_k = np.asarray(self.coefs_[k])   # (d, P)
            if coef_k.size == 0:
                # improbable expert: very low log-prob
                log_comp[:, k] = -1e12
                continue
            mu = Z @ coef_k.T                       # (N, d)
            s2 = np.asarray(self.sigmas_[k], dtype=float) + eps  # (d,)
            term1 = ((Y - mu) ** 2 / s2).sum(axis=1)             # (N,)
            term2 = np.log(2.0 * np.pi * s2).sum()               # scalar
            log_p_xdot_given_k = -0.5 * (term1 + term2)         # (N,)
            log_comp[:, k] = np.log(self.pis_[k] + eps) + log_p_xdot_given_k

        # per-sample loglik = logsumexp over components
        m = np.max(log_comp, axis=1, keepdims=True)
        logsum = m.flatten() + np.log(np.exp(log_comp - m).sum(axis=1) + 1e-300)
        total_loglik = float(logsum.sum())
        return total_loglik, logsum
    def simulate_stepwise(self, X, Xdot, dt, n_steps=1, random_state=None, return_trajectories=False):
        """
        Simulate stepwise using the fitted mixture.
        Robustified: reuse fitted PolynomialFeatures if available, clamp NaNs/infs
        and responsibilities R before sampling, renormalize.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit(X, Xdot) first.")

        X = np.asarray(X, dtype=float)
        Xdot = np.asarray(Xdot, dtype=float)
        N, d = X.shape

        rng = np.random.default_rng(random_state)

        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")

        if return_trajectories:
            X_traj = np.zeros((n_steps + 1, N, d), dtype=float)
            Xdot_traj = np.zeros((n_steps + 1, N, d), dtype=float)
            X_traj[0] = X.copy()
            Xdot_traj[0] = Xdot.copy()

        current_X = X.copy()
        current_Xdot = Xdot.copy()

        # build a PolynomialFeatures transformer for the input dimension d
        # fit on a dummy row so transform can be used without re-fitting on real data
        poly_to_use = PolynomialFeatures(self.degree, include_bias=True)
        poly_to_use.fit(np.zeros((1, d)))

        for s in range(1, n_steps + 1):
            # 1) integrate
            X_next = current_X + dt * current_Xdot  # (N,d)

            # 2) compute responsibilities R = predict_proba(...) but guard numerics
            R = self.predict_proba(X_next, current_Xdot)  # (N, K) or (K,N) depending impl

            # Normalize shape: accept both (N,K) or (K,N)
            R = np.asarray(R, dtype=float)
            if R.ndim == 2 and R.shape[0] != N and R.shape[1] == N:
                R = R.T
            # guard against nan/inf
            R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
            row_sums = R.sum(axis=1, keepdims=True)
            # rows with zero sum -> replace by uniform
            zero_rows = (row_sums.squeeze() == 0.0)
            if zero_rows.any():
                K = R.shape[1]
                R[zero_rows, :] = 1.0 / float(K)
                row_sums = R.sum(axis=1, keepdims=True)
            R = R / (row_sums + 1e-12)

            # 3) sample cluster per-sample according to R (vectorized stable)
            u = rng.random(N)
            cdf = np.cumsum(R, axis=1)
            # guard numerical issues in cdf
            cdf = np.minimum(cdf, 1.0)
            sampled = (u[:, None] < cdf).argmax(axis=1)  # (N,)

            # 4) compute expert predictions mu_k(X_next)
            # use the PolynomialFeatures transformer (poly_to_use) then apply coefs_
            try:
                Z = poly_to_use.transform(X_next)  # (N, P)
            except Exception:
                X_next_safe = np.nan_to_num(X_next, nan=0.0, posinf=0.0, neginf=0.0)
                Z = poly_to_use.transform(X_next_safe)

            K = len(self.coefs_)
            mus = np.zeros((N, d, K), dtype=float)
            for k in range(K):
                coef_k = np.asarray(self.coefs_[k])
                if coef_k.size == 0:
                    mus[:, :, k] = 0.0
                else:
                    mus[:, :, k] = Z @ coef_k.T
            idx = np.arange(N)
            Xdot_next = mus[idx, :, sampled]  # (N,d)
            # sanitize output
            Xdot_next = np.nan_to_num(Xdot_next, nan=0.0, posinf=0.0, neginf=0.0)

            # advance state
            current_X = X_next
            current_Xdot = Xdot_next

            if return_trajectories:
                X_traj[s] = current_X
                Xdot_traj[s] = current_Xdot

        if return_trajectories:
            return X_traj, Xdot_traj, sampled
        return current_X, current_Xdot, sampled