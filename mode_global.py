import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
try:
    from tqdm.auto import tqdm
except Exception:
    # fallback: simple identity iterator wrapper when tqdm not available
    def tqdm(x, **kwargs):
        return x


def _to_tensor(x, dtype=torch.float32, device=None):
    t = torch.as_tensor(x, dtype=dtype)
    if device is not None:
        t = t.to(device)
    return t


class Gate(nn.Module):
    def __init__(self, in_dim=2, K=3, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, K)
        )
        # running stats for normalization (filled at fit time)
        self.register_buffer("x_mean", torch.zeros((1, in_dim)))
        self.register_buffer("x_std", torch.ones((1, in_dim)))

    def forward(self, x_orig):
        # x_orig: (N, in_dim)
        xn = (x_orig - self.x_mean) / (self.x_std + 1e-12)
        return torch.log_softmax(self.net(xn), dim=-1)


class ExpertsMinimal(nn.Module):
    """Experts that map a constant feature Theta=[1] to a constant vector in R^{d_out}.
    Xi shape: (K, d_out)
    Kept for backward compatibility; forwards to ExpertsPoly with degree=0.
    """
    def __init__(self, K=3, d_out=2, init_vectors=None):
        super().__init__()
        # delegate to polynomial experts of degree 0
        self.impl = ExpertsPoly(K=K, d_out=d_out, degree=0, init_vectors=init_vectors)

    def forward(self, x_orig):
        return self.impl(x_orig)


class ExpertsPoly(nn.Module):
    """Polynomial experts which evaluate a multivariate polynomial basis of X up to `degree`.

    For an input x in R^{d_in}, we build features [1, x1, x2, ..., x1^2, x1*x2, ..., up to degree].
    Each expert k stores a parameter vector over the polynomial basis of size B and outputs
    a d_out-dimensional vector by linear mapping from the basis to R^{d_out}.

    Shapes:
      weights: (K, B, d_out)
      log_sigma: (K,)
    Forward returns v_k of shape (N, K, d_out) and log_sigma (K,)
    """
    def __init__(self, K=3, d_out=2, degree=0, init_vectors=None, in_dim=2):
        super().__init__()
        self.K = int(K)
        self.d_out = int(d_out)
        self.degree = int(degree)
        self.in_dim = int(in_dim)
        # build basis exponents
        self.exponents = self._build_exponents(self.in_dim, self.degree)
        B = len(self.exponents)
        # weights per expert mapping basis->R^{d_out}
        self.weights = nn.Parameter(torch.zeros(self.K, B, self.d_out))
        # per-expert log sigma (scalar per expert, shared across dims)
        self.log_sigma = nn.Parameter(torch.zeros(self.K))

        # optional init_vectors: if degree==0 and provided as (K,d_out), copy into constant term
        if init_vectors is not None and self.degree == 0:
            v = torch.as_tensor(init_vectors, dtype=torch.float32)
            if v.shape[0] == self.K and v.shape[1] == self.d_out:
                with torch.no_grad():
                    # basis index 0 corresponds to constant 1
                    self.weights[:, 0, :].copy_(v)

    def _build_exponents(self, dim, degree):
        # returns list of exponent tuples for monomials up to given degree (including constant)
        exps = []
        # start with degree 0
        exps.append(tuple([0] * dim))
        if degree == 0:
            return exps

        # generate combinations using iterative method
        def gen(current, idx, rem_deg):
            if idx == dim:
                exps.append(tuple(current))
                return
            for e in range(rem_deg + 1):
                current[idx] = e
                gen(current, idx + 1, rem_deg - e)

        # generate for total degree from 1..degree
        for total in range(1, degree + 1):
            gen([0] * dim, 0, total)
        # remove duplicates and sort for deterministic ordering
        uniq = []
        seen = set()
        for t in exps:
            if t not in seen:
                seen.add(t)
                uniq.append(t)
        return uniq

    def _evaluate_basis(self, x):
        # x: (N, in_dim)
        N = x.shape[0]
        B = len(self.exponents)
        # compute basis matrix (N, B)
        x_pow = x.unsqueeze(2)  # (N, in_dim, 1)
        basis = []
        for ex in self.exponents:
            # compute product over dims x[:,i]**ex[i]
            term = torch.ones((N,), dtype=x.dtype, device=x.device)
            for i, e in enumerate(ex):
                if e == 0:
                    continue
                term = term * (x[:, i] ** e)
            basis.append(term)
        return torch.stack(basis, dim=1)  # (N, B)

    def forward(self, x_orig):
        # x_orig: (N, in_dim)
        N = x_orig.shape[0]
        x = x_orig
        # evaluate basis (N, B)
        Phi = self._evaluate_basis(x)
        # weights: (K, B, d_out) -> produce v_k: (N, K, d_out)
        # compute Phi @ weights for each expert
        # first (N, B) -> (N, 1, B) to broadcast
        Phi_exp = Phi.unsqueeze(1)  # (N,1,B)
        # weights permute to (1,K,B,d_out)
        W = self.weights.unsqueeze(0)  # (1,K,B,d_out)
        # multiply and sum over B
        v = (Phi_exp.unsqueeze(-1) * W).sum(2)  # (N,K,d_out)
        return v, self.log_sigma


class MoEModel(nn.Module):
    def __init__(self, in_dim=2, d_out=2, K=3, hidden=64, init_vectors=None, degree=0):
        super().__init__()
        self.gate = Gate(in_dim=in_dim, K=K, hidden=hidden)
        # choose expert implementation based on degree
        if int(degree) == 0:
            self.exp = ExpertsMinimal(K=K, d_out=d_out, init_vectors=init_vectors)
        else:
            self.exp = ExpertsPoly(K=K, d_out=d_out, degree=degree, in_dim=in_dim, init_vectors=init_vectors)

    def forward(self, x_orig):
        logpi = self.gate(x_orig)
        v_k, log_sigma = self.exp(x_orig)
        return logpi, v_k, log_sigma


def _mixture_nll(moe, xb, vb, l1_lambda=1e-4, ent_lambda=1e-3, lb_lambda=5e-4):
    # xb, vb are torch tensors on correct device
    logpi, v_k, log_sigma = moe(xb)
    # log_sigma: (K,), v_k: (B,K,d_out)
    d = vb.shape[-1]
    sigma2 = torch.exp(2 * log_sigma).unsqueeze(0).unsqueeze(-1)  # (1,K,1)
    diff = (vb.unsqueeze(1) - v_k)  # (B,K,d)
    quad = (diff * diff).sum(-1) / (sigma2.squeeze(-1) + 1e-12)  # (B,K)
    log_norm = d * log_sigma.unsqueeze(0) + 0.5 * np.log(2 * np.pi) * d
    comp_loglik = -(0.5 * quad + log_norm)
    logmix = torch.logsumexp(logpi + comp_loglik, dim=1)
    nll = -logmix.mean()
    # regularizers: support both old ExpertsMinimal (Xi) and ExpertsPoly (weights)
    if hasattr(moe.exp, "Xi"):
        l1 = moe.exp.Xi.abs().sum()
    elif hasattr(moe.exp, "weights"):
        l1 = moe.exp.weights.abs().sum()
    else:
        l1 = torch.tensor(0.0, device=vb.device)
    pi = torch.exp(logpi)
    entropy = -(pi * logpi).sum(dim=1).mean()
    mean_pi = pi.mean(dim=0)
    uniform = torch.full_like(mean_pi, 1.0 / mean_pi.shape[0])
    kl = (mean_pi * (mean_pi.clamp_min(1e-12).log() - uniform.log())).sum()
    reg = l1_lambda * l1 + ent_lambda * entropy + lb_lambda * kl
    logs = dict(nll=float(nll.detach().cpu()), l1=float(l1.detach().cpu()),
                entropy=float(entropy.detach().cpu()), kl=float(kl.detach().cpu()),
                total=float((nll + reg).detach().cpu()))
    return nll, logs, reg


def train_moe(X, Xdot, K=3, epochs=100, batch=512, batch_size=None,
              lr=2e-3, weight_decay=1e-5,
              l1_lambda=1e-4, ent_lambda=1e-3, lb_lambda=5e-4, hidden=64,
              init_vectors=None, device=None, verbose=True, degree=0, **kwargs):
    """Train a minimal-library MoE (Theta=[1]) on (X, Xdot).
    Returns trained model and history dict.
    """
    if batch_size is not None:
        batch = int(batch_size)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = np.asarray(X, dtype=np.float32)
    Xdot = np.asarray(Xdot, dtype=np.float32)
    N, in_dim = X.shape
    d_out = Xdot.shape[1]

    # init vectors if provided as numpy
    init_v = None
    if init_vectors is not None:
        init_v = np.asarray(init_vectors, dtype=np.float32)

    moe = MoEModel(in_dim=in_dim, d_out=d_out, K=K, hidden=hidden, init_vectors=init_v, degree=degree).to(device)

    # compute gate normalization stats
    with torch.no_grad():
        xm = torch.from_numpy(X.mean(0, keepdims=True)).to(device)
        xs = torch.from_numpy(X.std(0, keepdims=True) + 1e-6).to(device)
        moe.gate.x_mean.copy_(xm)
        moe.gate.x_std.copy_(xs)

    ds = TensorDataset(_to_tensor(X, device=device), _to_tensor(Xdot, device=device))
    dl = DataLoader(ds, batch_size=batch, shuffle=True)

    opt = torch.optim.Adam(moe.parameters(), lr=lr, weight_decay=weight_decay)
    hist = {'nll': [], 'entropy': [], 'kl': [], 'l1': [], 'total': []}

    # progress control: allow printing every 10% of epochs
    progress = kwargs.pop('progress', True)
    progress_intervals = kwargs.pop('progress_intervals', 10)  # number of chunks to report (10 -> every 10%)
    report_epochs = set()
    if progress and epochs >= progress_intervals:
        for i in range(progress_intervals + 1):
            ep_i = max(1, int(round(i * epochs / progress_intervals)))
            report_epochs.add(ep_i)

    iterator = range(1, epochs + 1)
    if progress:
        iterator = tqdm(iterator, desc='train_moe', unit='ep')

    for ep in iterator:
        moe.train()
        logs = None
        for xb, vb in dl:
            opt.zero_grad()
            nll, logs, reg = _mixture_nll(moe, xb, vb,
                                         l1_lambda=l1_lambda,
                                         ent_lambda=ent_lambda,
                                         lb_lambda=lb_lambda)
            loss = nll + reg
            loss.backward()
            opt.step()
        if logs is None:
            logs = {'nll': 0.0, 'l1': 0.0, 'entropy': 0.0, 'kl': 0.0, 'total': 0.0}
        for k in hist:
            hist[k].append(logs.get(k, 0.0))

        # print detailed logs at start and at the specified intervals (every 10% by default)
        if verbose and (ep == 1 or ep in report_epochs or ep == epochs):
            msg = (f"ep {ep:4d}  total={logs['total']:.4f}  nll={logs['nll']:.4f}  "
                   f"ent={logs['entropy']:.4f}  kl={logs['kl']:.4f}  l1={logs['l1']:.4f}")
            print(msg)

    return moe, hist


class SINDyMoE:
    """User-friendly wrapper around the PyTorch MoE model implementing Theta=[1].
    Methods: fit(X,Xdot), predict_proba(X), predict(X), predict_Xdot_expectation(X).
    """
    def __init__(self, K=3, hidden=64, epochs = 100, device=None, init_vectors=None, degree=0, **train_kwargs):
        self.K = int(K)
        self.hidden = int(hidden)
        self.device = device if device is not None else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.init_vectors = init_vectors
        self.train_kwargs = train_kwargs
        self.degree = int(degree)
        self.epochs = epochs
        self.model = None
        self.history = None

    def fit(self, X, Xdot, **fit_kwargs):
        params = self.train_kwargs.copy()
        params.update(fit_kwargs)
        params.setdefault('K', self.K)
        params.setdefault('hidden', self.hidden)
        params.setdefault('device', self.device)
        params.setdefault('init_vectors', self.init_vectors)
        params.setdefault('epochs', self.epochs)
        params.setdefault('degree', self.degree)
        self.model, self.history = train_moe(X, Xdot,**params)
        return self

    def fit_restarts(self, X, Xdot, n_runs=5, seeds=None, val_fraction=0.2, random_state=None, verbose=True, **fit_kwargs):
        """
        Run multiple trainings with different random seeds and keep the best model
        according to validation marginal log-likelihood.

        Returns a dict with keys: best_score, best_seed, scores, seeds.
        """
        X = np.asarray(X, dtype=np.float32)
        Xdot = np.asarray(Xdot, dtype=np.float32)
        N = X.shape[0]
        if not (0.0 < val_fraction < 1.0):
            raise ValueError("val_fraction must be in (0,1)")

        rng = np.random.default_rng(random_state)
        if seeds is None:
            seeds = list(rng.integers(0, 2**31 - 1, size=n_runs))
        else:
            if len(seeds) < n_runs:
                raise ValueError("len(seeds) must be >= n_runs")
            seeds = list(seeds[:n_runs])

        # split indices
        idx = np.arange(N)
        rng.shuffle(idx)
        n_val = max(1, int(np.round(val_fraction * N)))
        val_idx = idx[:n_val]
        train_idx = idx[n_val:]

        best_score = -np.inf
        best_seed = None
        best_state = None
        scores = []

        # ensure same training kwargs are used across runs
        params = self.train_kwargs.copy()
        params.update(fit_kwargs)
        params.setdefault('K', self.K)
        params.setdefault('hidden', self.hidden)
        params.setdefault('device', self.device)
        params.setdefault('init_vectors', self.init_vectors)
        params.setdefault('epochs', self.epochs)
        params.setdefault('degree', self.degree)

        for i, sd in enumerate(seeds):
            if verbose:
                print(f"MoE run {i+1}/{len(seeds)} seed={sd}")
            # set seed for torch/numpy
            np.random.seed(int(sd))
            try:
                import torch
                torch.manual_seed(int(sd))
            except Exception:
                pass

            cand = SINDyMoE(K=self.K, hidden=self.hidden, epochs=self.epochs, device=self.device,
                            init_vectors=self.init_vectors, degree=self.degree, **self.train_kwargs)
            try:
                cand.fit(X[train_idx], Xdot[train_idx], **params)
            except Exception as e:
                if verbose:
                    print(f"  training failed for seed={sd}: {e}")
                scores.append(-np.inf)
                continue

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
                # save state_dict and history
                best_state = dict(state_dict=cand.state_dict(), history=cand.history)

        if best_state is None:
            raise RuntimeError("All MoE restarts failed")

        # load best state into self (create model if needed)
        self.model = MoEModel(in_dim=X.shape[1], d_out=Xdot.shape[1], K=self.K, hidden=self.hidden, degree=self.degree)
        self.model.load_state_dict({k: v.clone() if hasattr(v, 'clone') else v for k, v in best_state['state_dict'].items()})
        # ensure moved to device
        self.model.to(self.device)
        self.history = best_state.get('history', None)

        return dict(best_score=float(best_score), best_seed=best_seed, scores=scores, seeds=seeds)

    def predict_proba(self, X, Xdot=None):
        """
        If Xdot is None: return gate probabilities pi(X).
        If Xdot provided: compute responsibilities
          R[i,k] ∝ pi_k(X_i) * N(Xdot_i | v_k(X_i), diag(sigma_k))
        Returns R as numpy array shape (N, K).
        """
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit(...) first.")
        self.model.eval()
        with torch.no_grad():
            xb = _to_tensor(np.asarray(X, dtype=np.float32), device=self.device)
            logpi, v_k, log_sigma = self.model(xb)   # logpi: (N,K), v_k: (N,K,d), log_sigma: (K,)
            if Xdot is None:
                pi = torch.exp(logpi).cpu().numpy()
                return pi

            # build tensors
            Y = _to_tensor(np.asarray(Xdot, dtype=np.float32), device=self.device)
            if Y.ndim == 1:
                Y = Y.reshape(-1, 1)
            # shapes: Y (N,d), v_k (N,K,d), log_sigma (K,)
            d = v_k.shape[-1]
            sigma2 = torch.exp(2.0 * log_sigma).unsqueeze(0).unsqueeze(-1)  # (1,K,1)
            diff = (Y.unsqueeze(1) - v_k)  # (N,K,d)
            quad = (diff * diff).sum(-1) / (sigma2.squeeze(-1) + 1e-12)  # (N,K)
            log_norm = d * log_sigma.unsqueeze(0) + 0.5 * np.log(2.0 * np.pi) * float(d)
            comp_loglik = -(0.5 * quad + log_norm)  # (N,K)
            log_resp = logpi + comp_loglik  # (N,K)

            m = log_resp.max(dim=1, keepdim=True)[0]
            R = torch.exp(log_resp - m)
            R = R / (R.sum(dim=1, keepdim=True) + 1e-12)
            return R.cpu().numpy()

    def predict(self, X, Xdot=None):
        R = self.predict_proba(X, Xdot=Xdot)
        labels = R.argmax(axis=1)
        return labels, R

    def predict_Xdot_expectation(self, X):
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit(...) first.")
        self.model.eval()
        with torch.no_grad():
            xb = _to_tensor(np.asarray(X, dtype=np.float32), device=self.device)
            logpi, v_k, log_sigma = self.model(xb)
            pi = torch.exp(logpi).unsqueeze(-1)  # (N,K,1)
            # v_k: (N,K,d)
            exp_v = (pi * v_k).sum(dim=1).cpu().numpy()
        return exp_v

    def val_loglik(self, X_val, Xdot_val):
        """
        Compute marginal log-likelihood of validation pairs (X_val, Xdot_val)
        under the trained MoE model. Returns (total_loglik, per_sample_loglik).
        """
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit(X, Xdot) first.")

        self.model.eval()
        device = self.device
        xb = _to_tensor(np.asarray(X_val, dtype=np.float32), device=device)
        yb = _to_tensor(np.asarray(Xdot_val, dtype=np.float32), device=device)
        with torch.no_grad():
            logpi, v_k, log_sigma = self.model(xb)   # logpi: (N,K), v_k: (N,K,d), log_sigma: (K,)
            if yb.ndim == 1:
                yb = yb.reshape(-1, 1)
            d = yb.shape[1]
            sigma2 = torch.exp(2.0 * log_sigma).unsqueeze(0).unsqueeze(-1)  # (1,K,1)
            diff = (yb.unsqueeze(1) - v_k)   # (N,K,d)
            quad = (diff * diff).sum(-1) / (sigma2.squeeze(-1) + 1e-12)  # (N,K)
            log_norm = d * log_sigma.unsqueeze(0) + 0.5 * np.log(2 * np.pi) * float(d)
            comp_loglik = -(0.5 * quad + log_norm)   # (N,K)
            logmix = logpi + comp_loglik              # (N,K)
            m, _ = logmix.max(dim=1, keepdim=True)
            logsum = (m + torch.log(torch.exp(logmix - m).sum(dim=1, keepdim=True) + 1e-300)).squeeze(1)
            total_loglik = float(logsum.sum().cpu().numpy())
            return total_loglik, logsum.cpu().numpy()

    def state_dict(self):
        if self.model is None:
            return None
        return {k: v.cpu() for k, v in self.model.state_dict().items()}

    def load_state_dict(self, sd):
        if self.model is None:
            # create empty model to load into
            # need dims -- assume 2D in/out default
            self.model = MoEModel(in_dim=2, d_out=2, K=self.K, hidden=self.hidden, degree=self.degree)
        self.model.load_state_dict(sd)
        return self

    def simulate_rk4_with_gate(self, X_init, Xdot_init, T, dt, random_state=None,
                               sample_gate=True, return_trajectories=False):
        """
        Simulate trajectories using RK4 integrator.
        - X_init, Xdot_init: arrays (N, d)
        - T: total time
        - dt: timestep
        - sample_gate: if True sample expert from gate probabilities, else use argmax
        At each time step:
          - compute gate pi(X_current)
          - choose expert k_i per sample (stochastic or argmax)
          - use that expert for all 4 RK4 stage evaluations (evaluate experts at stage positions)
        Returns:
          if return_trajectories True -> (X_traj, Xdot_traj, sampled_indices_traj)
            shapes (n_steps+1, N, d), (n_steps+1, N, d), (n_steps, N) (last is indices per step)
          else -> (X_final, Xdot_final, sampled_indices_last_step)
        """
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit(...) first.")

        X = np.asarray(X_init, dtype=float)
        Xdot = np.asarray(Xdot_init, dtype=float)
        N, d = X.shape
        n_steps = int(np.floor(T / float(dt)))
        rng = np.random.default_rng(random_state)

        if return_trajectories:
            X_traj = np.zeros((n_steps + 1, N, d), dtype=float)
            Xdot_traj = np.zeros((n_steps + 1, N, d), dtype=float)
            X_traj[0] = X.copy()
            Xdot_traj[0] = Xdot.copy()
            sampled_hist = np.full((n_steps, N), -1, dtype=int)

        current_X = X.copy()
        current_Xdot = Xdot.copy()

        self.model.eval()
        for s in range(n_steps):
            # compute gate probabilities pi(X)
            with torch.no_grad():
                xb = _to_tensor(current_X, device=self.device)
                logpi, _, _ = self.model(xb)  # logpi: (N,K)
                pi = torch.exp(logpi).cpu().numpy()  # (N,K)

            # sanitize and normalize
            pi = np.nan_to_num(pi, nan=0.0, posinf=0.0, neginf=0.0)
            row_sums = pi.sum(axis=1, keepdims=True)
            zero_rows = (row_sums.squeeze() == 0.0)
            if zero_rows.any():
                K = pi.shape[1]
                pi[zero_rows, :] = 1.0 / float(K)
                row_sums = pi.sum(axis=1, keepdims=True)
            pi = pi / (row_sums + 1e-12)

            # choose expert per sample
            if sample_gate:
                u = rng.random(N)
                cdf = np.cumsum(pi, axis=1)
                cdf = np.minimum(cdf, 1.0)
                sampled = (u[:, None] < cdf).argmax(axis=1)
            else:
                sampled = pi.argmax(axis=1)

            if return_trajectories:
                sampled_hist[s] = sampled.copy()

            # helper to evaluate chosen-expert vector field for given positions X_eval
            def eval_chosen_expert(X_eval):
                # returns (N,d) array
                with torch.no_grad():
                    xb = _to_tensor(X_eval, device=self.device)
                    _, v_k, _ = self.model(xb)  # v_k: (N,K,d)
                    v_np = v_k.cpu().numpy()  # (N,K,d)
                v_np = np.nan_to_num(v_np, nan=0.0, posinf=0.0, neginf=0.0)
                idx = np.arange(N)
                return v_np[idx, sampled, :]  # (N,d)

            # RK4 stages (use same sampled experts during the whole step)
            k1 = eval_chosen_expert(current_X)
            k2 = eval_chosen_expert(current_X + 0.5 * dt * k1)
            k3 = eval_chosen_expert(current_X + 0.5 * dt * k2)
            k4 = eval_chosen_expert(current_X + dt * k3)

            X_next = current_X + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            # update velocity to expert evaluated at X_next (same experts)
            Xdot_next = eval_chosen_expert(X_next)

            # sanitize
            X_next = np.nan_to_num(X_next, nan=0.0, posinf=0.0, neginf=0.0)
            Xdot_next = np.nan_to_num(Xdot_next, nan=0.0, posinf=0.0, neginf=0.0)

            current_X = X_next
            current_Xdot = Xdot_next

            if return_trajectories:
                X_traj[s + 1] = current_X
                Xdot_traj[s + 1] = current_Xdot

        if return_trajectories:
            return X_traj, Xdot_traj, sampled_hist
        return current_X, current_Xdot, sampled
