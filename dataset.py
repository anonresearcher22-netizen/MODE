import numpy as np
from scipy.integrate import solve_ivp
from typing import Callable, List, Tuple, Dict, Optional

def generate_bistable_data(n_points=1000, noise=0.0, center_distance=1.0, local_spread=1.0):
    def bistable_dynamics(state, t, basin):
        x, y = state
        if basin == 1:
            dxdt = -x + 2*y
            dydt = -0.5*x - y - x*y
        else:
            dxdt = -x - 2*y
            dydt = 0.5*x - y + x*y
        return [dxdt, dydt]
    
   # définir deux centres séparés le long de l'axe x
    centers = [(-center_distance/2, 0.0), (center_distance/2, 0.0)]

    X = []
    X_dot = []
    labels = []

    # Premier attracteur (autour du premier centre)
    for _ in range(n_points//2):
        cx, cy = centers[0]
        x = np.random.normal(cx, local_spread)
        y = np.random.normal(cy, local_spread)
        state = [x, y]
        # appliquer la dynamique sur la coordonnée relative au centre pour que l'attracteur soit centré
        rel_state = [x - cx, y - cy]
        derivative_rel = bistable_dynamics(rel_state, 0, 1)
        # transformer la dérivée relative en dérivée absolue (ici identique car translation)
        X.append(state)
        X_dot.append(derivative_rel)
        labels.append(0)

    # Second attracteur (autour du second centre)
    for _ in range(n_points//2):
        cx, cy = centers[1]
        x = np.random.normal(cx, local_spread)
        y = np.random.normal(cy, local_spread)
        state = [x, y]
        rel_state = [x - cx, y - cy]
        derivative_rel = bistable_dynamics(rel_state, 0, 2)
        X.append(state)
        X_dot.append(derivative_rel)
        labels.append(1)

    X = np.array(X) + np.random.normal(0, noise, (n_points, 2))
    X_dot = np.array(X_dot) + np.random.normal(0, noise, (n_points, 2))
    labels = np.array(labels)

    return X, X_dot, labels

def generate_lorenz_data(n_points=1000, noise=0.0):
    # Fonction pour simuler le système de Lorenz
    def lorenz(state, t, sigma, rho, beta):
        x, y, z = state
        dxdt = sigma * (y - x)
        dydt = x * (rho - z) - y
        dzdt = x * y - beta * z
        return [dxdt, dydt, dzdt]
    
    # Deux ensembles de paramètres
    params1 = (12.0, 28.0, 12/3)  # Paramètres classiques
    params2 = (10.0, 35.65, 8/3) #(10.0, 99.65, 8/3)  # Régime différent
    
    t = np.linspace(0, 10, 5000)
    states1 = []
    states2 = []
    
    # Différentes conditions initiales
    for _ in range(20):
        x0 = np.random.uniform(-15, 15)
        y0 = np.random.uniform(-15, 15)
        z0 = np.random.uniform(0, 40)
        
        sol1 = solve_ivp(lambda t, y: lorenz(y, t, *params1), 
                        [0, 10], [x0, y0, z0], t_eval=t)
        sol2 = solve_ivp(lambda t, y: lorenz(y, t, *params2), 
                        [0, 10], [x0, y0, z0], t_eval=t)
        
        # Éliminer le régime transitoire
        states1.append(np.column_stack([sol1.y[0][1000:], sol1.y[1][1000:], sol1.y[2][1000:]]))
        states2.append(np.column_stack([sol2.y[0][1000:], sol2.y[1][1000:], sol2.y[2][1000:]]))
    
    states1 = np.vstack(states1)
    states2 = np.vstack(states2)
    
    idx1 = np.random.choice(len(states1), n_points//2)
    idx2 = np.random.choice(len(states2), n_points//2)
    
    X = np.vstack([states1[idx1], states2[idx2]])
    X += np.random.normal(0, noise, X.shape)
    
    # Calcul des dérivées
    X_dot = np.zeros_like(X)
    for i, (x, y, z) in enumerate(X):
        if i < n_points//2:  # Première population
            sigma, rho, beta = params1
            X_dot[i, 0] = sigma * (y - x)
            X_dot[i, 1] = x * (rho - z) - y
            X_dot[i, 2] = x * y - beta * z
        else:  # Seconde population
            sigma, rho, beta = params2
            X_dot[i, 0] = sigma * (y - x)
            X_dot[i, 1] = x * (rho - z) - y
            X_dot[i, 2] = x * y - beta * z
    X_dot += np.random.normal(0, noise, X_dot.shape)
    
    true_labels = np.array([0] * (n_points//2) + [1] * (n_points//2))
    
    return X, X_dot, true_labels

class ModeSwitchSimulator:
    """
    Simulateur d'ODEs avec basculement entre plusieurs dynamiques (modes).
    Params (dans un dict ou arguments) :
      - start_time, end_time, dt
      - noise_X, noise_Xdot : std dev bruit additif
      - init_range : (low, high) appliqué à chaque dimension pour IC
      - n_mode_changes : nombre de changements de dynamique sur l'intervalle
      - dynamics : list de fonctions f(t, state) ou f(state) renvoyant dstate/dt
      - dim : facultatif, déduit si None
      - n_traj : nombre de trajectoires
      - same_start_mode : bool, si True toutes les trajectoires débutent avec mode 0,
                          si False start mode choisi aléatoirement pour chaque trajectoire
      - points_per_traj : nombre de points échantillonnés par trajectoire à retourner
      - seed : pour reproductibilité
      - transient_frac : fraction initiale du temps ignorée pour l'échantillonnage (0..1)
      - cycle_modes : si True on parcourt les modes dans l'ordre, sinon on choisit mode suivant aléatoirement
    Méthodes :
      - simulate(...) -> (X, Xdot, meta_opt)
    """
    def __init__(self, params: Dict):
        self.start_time = params.get("start_time", 0.0)
        self.end_time = params.get("end_time", 20.0)
        self.dt = params.get("dt", 0.002)
        self.noise_X = params.get("noise_X", 0.0)
        self.noise_Xdot = params.get("noise_Xdot", 0.0)
        self.init_range = params.get("init_range", (-1.0, 1.0))
        self.n_mode_changes = int(params.get("n_mode_changes", 4))
        self.dynamics: List[Callable] = params.get("dynamics", [])
        if len(self.dynamics) == 0:
            raise ValueError("La liste 'dynamics' ne peut pas être vide.")
        self.dim = params.get("dim", None)
        self.n_traj = int(params.get("n_traj", 10))
        self.same_start_mode = bool(params.get("same_start_mode", True))
        self.points_per_traj = int(params.get("points_per_traj", 100))
        self.seed = params.get("seed", None)
        self.transient_frac = float(params.get("transient_frac", 0.1))
        self.cycle_modes = bool(params.get("cycle_modes", True))

        # random generator for this simulator
        self.rng = np.random.default_rng(self.seed)
        # if a seed is provided, also set the global numpy and python random seeds
        if self.seed is not None:
            np.random.seed(int(self.seed))
            import random
            random.seed(int(self.seed))

        # infer dim if possible by probing first dynamics with a zero vector
        if self.dim is None:
            try:
                probe = np.zeros(1)
                out = self._call_dyn(self.dynamics[0], 0.0, probe)
                self.dim = out.size
            except Exception:
                # fallback default
                self.dim = params.get("dim", 2)

    def _call_dyn(self, f: Callable, t: float, state: np.ndarray) -> np.ndarray:
        """Appelle f(t,state) si signature le permet, sinon f(state)."""
        try:
            return np.asarray(f(t, state))
        except TypeError:
            return np.asarray(f(state))

    def _rk4_step(self, state: np.ndarray, t: float, h: float, f: Callable) -> np.ndarray:
        k1 = self._call_dyn(f, t, state)
        k2 = self._call_dyn(f, t + 0.5*h, state + 0.5*h*k1)
        k3 = self._call_dyn(f, t + 0.5*h, state + 0.5*h*k2)
        k4 = self._call_dyn(f, t + h, state + h*k3)
        return state + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)

    def simulate(self, return_meta: bool=False) -> Tuple[np.ndarray, np.ndarray, Optional[Dict]]:
        """
        Simule n_traj trajectoires en alternant entre les dynamiques.
        Retour:
          X : (n_traj * points_per_traj, dim)
          Xdot : (n_traj * points_per_traj, dim)
          meta (optionnel) : dict avec 'labels', 'traj_id', 'times' (chaque vecteur de longueur N_total)
        """
        t = np.arange(self.start_time, self.end_time + self.dt, self.dt)
        n_steps = t.size
        n_modes = len(self.dynamics)
        # nombre de segments = n_mode_changes + 1
        n_segments = max(1, self.n_mode_changes + 1)
        # segment length in steps (spread remainder to first segments)
        base_seg = n_steps // n_segments
        seg_sizes = np.full(n_segments, base_seg, dtype=int)
        rem = n_steps - base_seg * n_segments
        if rem > 0:
            seg_sizes[:rem] += 1
        # build mode index per step (we will cycle through dynamics list)
        # for each trajectory, start_mode may vary
        samples_X = []
        samples_Xdot = []
        samples_labels = []
        samples_traj = []
        samples_time = []

        transient_steps = int(np.ceil(self.transient_frac * n_steps))
        valid_indices = np.arange(transient_steps, n_steps)

        if self.points_per_traj > valid_indices.size:
            raise ValueError("points_per_traj trop grand pour la grille temporelle + transient.")

        for traj_idx in range(self.n_traj):
            # init condition
            low, high = self.init_range
            state = self.rng.uniform(low, high, size=(self.dim,))
            states = np.zeros((n_steps, self.dim))
            states[0] = state
            # decide start mode
            if self.same_start_mode:
                start_mode = 0
            else:
                start_mode = int(self.rng.integers(0, n_modes))
            # build mode sequence for this trajectory
            mode_seq = np.empty(n_steps, dtype=int)
            step_cursor = 0
            for seg_idx, seg_len in enumerate(seg_sizes):
                # choose mode for this segment
                if self.cycle_modes:
                    mode = (start_mode + seg_idx) % n_modes
                else:
                    mode = int(self.rng.integers(0, n_modes))
                mode_seq[step_cursor:step_cursor+seg_len] = mode
                step_cursor += seg_len
            # integrate forward with RK4, using mode at each step
            for k in range(n_steps - 1):
                mode_k = int(mode_seq[k])
                f = self.dynamics[mode_k]
                states[k+1] = self._rk4_step(states[k], t[k], self.dt, f)
            # sample indices after transient
            chosen_idxs = self.rng.choice(valid_indices, size=self.points_per_traj, replace=False)
            for idx in chosen_idxs:
                x = states[idx].copy()
                mode_here = int(mode_seq[idx])
                f_here = self.dynamics[mode_here]
                xdot = self._call_dyn(f_here, t[idx], x).copy()
                # add noise
                if self.noise_X > 0:
                    x = x + self.rng.normal(0.0, self.noise_X, size=x.shape)
                if self.noise_Xdot > 0:
                    xdot = xdot + self.rng.normal(0.0, self.noise_Xdot, size=xdot.shape)
                samples_X.append(x)
                samples_Xdot.append(xdot)
                samples_labels.append(mode_here)
                samples_traj.append(traj_idx)
                samples_time.append(t[idx])

        X = np.vstack(samples_X)
        Xdot = np.vstack(samples_Xdot)
        labels = np.array(samples_labels)

        if return_meta:
            meta = {
                "labels": labels,
                "traj_id": np.array(samples_traj),
                "time": np.array(samples_time)
            }
            return X, Xdot, meta
        return X, Xdot, labels


# convenience factory function
def simulate_mode_switching(params: Dict) -> Tuple[np.ndarray, np.ndarray, Optional[Dict]]:
    sim = ModeSwitchSimulator(params)
    # forward return_meta flag if provided; default False -> returns labels array as third output
    return sim.simulate(return_meta=params.get("return_meta", False))

def damped_switch(n_points = 1000, noise=0.0):
    # Exemples de dynamiques (2D)
    def damped1(t, s):
        x, v = s
        omega = 2*np.pi
        zeta = 0.15
        return np.array([v, -omega**2 * x - 2*zeta*omega*v])

    def anti_damped(t, s):
        x, v = s
        omega = 2*np.pi
        zeta = -0.08
        return np.array([v, -omega**2 * x - 2*zeta*omega*v])
    
    n_traj = 10
    pts_per_traj = n_points / 10

    params = {
        "start_time": 0.0, "end_time": 20.0, "dt": 0.002,
        "noise_X": noise, "noise_Xdot": noise,
        "init_range": (-1.0, 1.0),
        "n_mode_changes": 10, "dynamics": [damped1, anti_damped],
        "n_traj": n_traj, "same_start_mode": False, "points_per_traj": pts_per_traj, "seed": 123,
        "transient_frac": 0.05, "cycle_modes": True, "return_meta": False
    }
    X, Xdot, labels = simulate_mode_switching(params)
    return X, Xdot, labels

def generate_predator_prey_data(n_points=1000, noise=0.0):
    # Functions follow solve_ivp signature fun(t, y)
    def lotka_volterra_1(t, state):
        x, y = state
        dxdt = 0.5*x - 0.02*x*y
        dydt = -0.5*y + 0.01*x*y
        return [dxdt, dydt]

    def lotka_volterra_2(t, state):
        x, y = state
        dxdt = 0.5*x - 0.04*x*y
        dydt = -0.6*y + 0.01*x*y
        return [dxdt, dydt]

    """def lotka_volterra_2(t, state):
        x, y = state
        dxdt = 0.5*x - 0.02*x*y - 0.01*x**2
        dydt = -0.5*y + 0.01*x*y - 0.01*y**2
        return [dxdt, dydt]"""

    # Simuler les deux types d'interactions
    t = np.linspace(0, 100, 10000)
    X = []
    X_dot = []
    labels = []

    for _ in range(20):
        x0 = np.random.uniform(10, 50)
        y0 = np.random.uniform(10, 50)

        # Modèle 1
        sol1 = solve_ivp(lotka_volterra_1, [0, 100], [x0, y0], t_eval=t)
        for i in range(n_points//40):
            idx = np.random.randint(0, len(t))
            x_val = sol1.y[0][idx]
            y_val = sol1.y[1][idx]
            X.append([x_val, y_val])
            X_dot.append(lotka_volterra_1(0, [x_val, y_val]))
            labels.append(0)

        # Modèle 2
        sol2 = solve_ivp(lotka_volterra_2, [0, 100], [x0, y0], t_eval=t)
        for i in range(n_points//40):
            idx = np.random.randint(0, len(t))
            x_val = sol2.y[0][idx]
            y_val = sol2.y[1][idx]
            X.append([x_val, y_val])
            X_dot.append(lotka_volterra_2(0, [x_val, y_val]))
            labels.append(1)

    X = np.array(X) + np.random.normal(0, noise, (n_points, 2))
    X_dot = np.array(X_dot) + np.random.normal(0, noise, (n_points, 2))
    labels = np.array(labels)

    return X, X_dot, labels


def prepare_dataset(X_full, Xdot_full, labels):
    """Return X_plot (2-col for plotting), X_full, Xdot_full, labels"""
    X_plot = np.column_stack([X_full[:, 0], Xdot_full[:, 0]])
    return X_plot, X_full, Xdot_full, labels