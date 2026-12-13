import numpy as np
from scipy.stats import norm, dirichlet, beta, invgamma, truncnorm, multivariate_normal
from scipy.special import logit, expit
from src.models.base import StateSpaceModel, StateSpaceModelParams, StateSpaceModelState, StateSpaceModelPrior, StateSpaceModelProposal
from typing import List, Tuple
from dataclasses import dataclass

EPS = 1e-10

# =========================
# PARAMETER CONTAINER
# =========================
@dataclass(frozen=True)
class MSSVParams(StateSpaceModelParams):
    """
    Parameters for the MSSV model. The parameters are:
    - mu1: First regime mean
    - delta: Log differences between consecutive regime means (log(mu_{k+1} - mu_k))
    - phi: AR(1) coefficient for the log-volatility process
    - eta2: Variance of the log-volatility innovations
    - P: Transition matrix for the Markov chain governing the regimes
    """
    mu1: float
    delta: np.ndarray
    phi: float
    eta2: float
    P: np.ndarray

    def __post_init__(self):
        self._validate()

    @classmethod
    def from_mu(
        cls,
        mu: np.ndarray,
        phi: float,
        eta2: float,
        P: np.ndarray,
    ) -> "MSSVParams":
        """
        Alternative constructor that takes vector of regime means mu (must be strictly increasing) instead of mu1 and delta. 
        """
        mu = np.asarray(mu, dtype=float)
        P = np.asarray(P, dtype=float)

        if mu.ndim != 1:
            raise ValueError("mu must be a 1D array-like")
        if len(mu) < 1:
            raise ValueError("mu must have at least one element")

        mu1 = mu[0]

        if len(mu) == 1:
            delta = np.array([])
        else:
            diff = np.diff(mu)
            if np.any(diff <= 0):
                raise ValueError("mu must be strictly increasing")

            delta = np.log(diff)

        return cls(mu1, delta, phi, eta2, P)

    @property
    def mu(self) -> np.ndarray:
        """
        Vector of regime means mu, reconstructed from mu1 and delta. 
        """
        increments = np.exp(self.delta)
        return np.concatenate(([self.mu1], self.mu1 + np.cumsum(increments)))

    @property
    def K(self) -> int:
        """
        Number of regimes, inferred from the length of delta.
        """
        return len(self.delta) + 1

    def _validate(self):
        if self.eta2 <= 0:
            raise ValueError("eta2 must be > 0")

        if not (-1 < self.phi < 1):
            raise ValueError("phi must be in (-1,1)")

        if self.P.shape[0] != self.P.shape[1]:
            raise ValueError("P must be square")

        if self.P.shape[0] != self.K:
            raise ValueError("P dimension must match number of regimes")

        if np.any(self.P < 0):
            raise ValueError("P must be non-negative")

        row_sums = self.P.sum(axis=1)
        if not np.allclose(row_sums, 1.0):
            raise ValueError("Rows of P must sum to 1")

    def copy(self) -> "MSSVParams":
        """
        Create a copy of the MSSVParams instance. 

        Returns
        -------
            new_params: MSSVParams
                A new MSSVParams instance with the same values as this one.
        """
        return MSSVParams(
            mu1=self.mu1,
            delta=np.array(self.delta, copy=True),
            phi=self.phi,
            eta2=self.eta2,
            P=np.array(self.P, copy=True)
        )

    def to_unconstrained(self) -> np.ndarray:
        """
        Convert the constrained parameters to an unconstrained vector representation for MCMC proposals.

        The transformation is as follows:
            - mu1: already unconstrained
            - delta: already unconstrained
            - phi: arctanh transform
            - eta2: log transform
            - P: logits for each row

        Returns
        -------
            z: np.ndarray
                Unconstrained parameter vector
        """
        z = []
        for i in range(self.K):
            row = np.clip(self.P[i], EPS, 1.0)
            row = row / row.sum()

            logits = np.log(row[:-1]) - np.log(row[-1])

            z.extend(logits)

        return np.array([
            self.mu1,
            *self.delta,
            np.arctanh(self.phi),
            np.log(self.eta2),
            *z
        ])

    @classmethod
    def from_unconstrained(cls, z: np.ndarray) -> "MSSVParams":
        """
        Convert an unconstrained parameter vector back to a MSSVParams instance.

        Inverse transformations:
            - mu1: already unconstrained
            - delta: already unconstrained
            - phi: tanh transform
            - eta2: exp transform
            - P: softmax for each row

        Parameters
        ----------
            z: np.ndarray
                Unconstrained parameter vector
        Returns
        -------
            params: MSSVParams
        """
        K = int(round(np.sqrt(len(z) - 2)))
        if K < 1:
            raise ValueError("Invalid parameter vector length; cannot determine K")

        mu1 = z[0]
        delta = z[1:K]
        phi = np.tanh(z[K])
        eta2 = np.exp(z[K + 1])
        P_logits = z[K + 2:]

        # Reconstruct P from logits
        P = np.zeros((K, K))

        for i in range(K):
            row_logits = P_logits[i * (K - 1):(i + 1) * (K - 1)]

            exp_logits = np.exp(row_logits)
            denom = 1.0 + exp_logits.sum()

            P[i, :-1] = exp_logits / denom
            P[i, -1] = 1.0 / denom

        return cls(mu1, delta, phi, eta2, P)

    def to_vector(self) -> np.ndarray:
        """
        Convert parameters to a vector representation. Used for storing samples in a consistent format. 

        Returns
        -------
            vector: np.ndarray
                Parameter vector of shape (K + 2 + K*K,)
        """
        return np.concatenate((
            [self.mu1],
            self.delta,
            [self.phi],
            [self.eta2],
            self.P.flatten()
        ))

# =========================
# STATE
# =========================
class MSSVState(StateSpaceModelState):
    """
    Container for MSSV model state: (h_t, s_t)
        h_t: continuous latent log-volatility vector
        s_t: discrete latent regime vector
    """
    def __init__(self, h_t: np.ndarray, s_t: np.ndarray):
        self.h_t = np.atleast_1d(np.asarray(h_t))
        self.s_t = np.atleast_1d(np.asarray(s_t))

        if self.h_t.shape != self.s_t.shape:
            raise ValueError(f"Shape mismatch: h_t has shape {self.h_t.shape}, s_t has shape {self.s_t.shape}")

    def __len__(self):
        return self.h_t.shape[0]

    def __getitem__(self, idx):
        return MSSVState(
            h_t=self.h_t[idx],
            s_t=self.s_t[idx]
        )
    
    def __setitem__(self, idx, value: "MSSVState"):
        if not isinstance(value, MSSVState):
            raise TypeError(f"Value must be an instance of MSSVState, got {type(value)}")
        
        if np.isscalar(idx):
            if len(value) != 1:
                raise ValueError("Expected a single state.")
            self.h_t[idx] = value.h_t[0]
            self.s_t[idx] = value.s_t[0]
        else:
            self.h_t[idx] = value.h_t
            self.s_t[idx] = value.s_t
    
    def __repr__(self):
        return f"MSSVState(h_t={self.h_t}, s_t={self.s_t})"
    
    def add(self, other: "MSSVState") -> "MSSVState":
        """
        Add another MSSVState to this one. This is a simple concatenation of the h_t and s_t components.

        Parameters
        ----------
            other: MSSVState
                Another state to add to this one.

        Returns
        -------
            new_state: MSSVState
                A new MSSVState where h_t and s_t are the concatenation of the corresponding components of self and other.
        """
        if not isinstance(other, MSSVState):
            raise TypeError(f"Other must be an instance of MSSVState, got {type(other)}")
        
        new_h_t = np.concatenate((self.h_t, other.h_t), axis=0)
        new_s_t = np.concatenate((self.s_t, other.s_t), axis=0)

        return MSSVState(h_t=new_h_t, s_t=new_s_t)

    def copy(self) -> "MSSVState":
        """
        Create a copy of this MSSVState instance.

        Returns
        -------
            new_state: MSSVState
                A new MSSVState with the same h_t and s_t values as this one.
        """
        return MSSVState(
            h_t=np.array(self.h_t, copy=True),
            s_t=np.array(self.s_t, copy=True)
        )
    
    def to_numpy(self) -> np.ndarray:
        """
        Convert the MSSVState to a single numpy array for easier storage or processing. 
        It forms a matrix of shape (N, 2) where the first column is h_t and second is s_t.
        """
        return np.hstack((self.h_t.reshape(-1, 1), self.s_t.reshape(-1, 1)))

# =========================
# PRIOR
# =========================
class MSSVPrior(StateSpaceModelPrior):
    """
    Prior distribution for the MSSV model parameters. The prior is defined as follows:
    - mu1 ~ Normal(mu_mean, mu_sd)
    - mu_k - mu_{k-1} ~ TruncatedNormal(diff_mean, diff_sd) for k=1,...,K-1, truncated to (0, inf)
    - (phi - 1) / 2 ~ Beta(phi_a, phi_b)
    - eta2 ~ InverseGamma(eta2_a, eta2_b)
    - P ~ Dirichlet(P_base, P_diag)
    """
    def __init__(
        self,
        K: int,
        mu_mean=0.0,
        mu_sd=10.0,
        diff_mean=0.0,
        diff_sd=10.0,
        phi_a=6.0,
        phi_b=2.0,
        eta2_a=2.001,
        eta2_b=1.0,
        P_diag=2.5,
        P_base=1.5,
    ):
        self.K = K
        self.mu_mean = mu_mean
        self.mu_sd = mu_sd
        self.diff_mean = diff_mean
        self.diff_sigma = diff_sd
        self.phi_a = phi_a
        self.phi_b = phi_b
        self.eta2_a = eta2_a
        self.eta2_b = eta2_b
        self.P_diag = P_diag
        self.P_base = P_base

    def sample(self, rng: np.random.Generator) -> MSSVParams:
        mu1 = rng.normal(self.mu_mean, self.mu_sd)
        lo = (0 - self.diff_mean) / self.diff_sigma
        hi = np.inf     # no need to transform as it is inf
        diff = truncnorm.rvs(lo, hi, loc=self.diff_mean, scale=self.diff_sigma, random_state=rng, size=self.K - 1)
        mu = np.concatenate(([mu1], mu1 + np.cumsum(diff)))

        u = rng.beta(self.phi_a, self.phi_b)
        phi = 2 * u - 1

        temp = rng.gamma(shape=self.eta2_a, scale=1.0 / self.eta2_b)
        eta2 = 1.0 / temp   # Inverse-gamma distribution

        P = []
        for i in range(self.K):
            alpha = self.P_base * np.ones(self.K)
            alpha[i] += self.P_diag
            P.append(rng.dirichlet(alpha))
        P = np.array(P)

        return MSSVParams.from_mu(mu, phi, eta2, P)

    def logpdf(self, params: MSSVParams) -> float:
        logp = 0.0

        logp += norm.logpdf(params.mu1, self.mu_mean, self.mu_sd)

        delta = params.delta
        diff = np.exp(delta)

        a = (0 - self.diff_mean) / self.diff_sigma
        b = np.inf

        logp += np.sum(
            truncnorm.logpdf(diff, a, b, loc=self.diff_mean, scale=self.diff_sigma)
            + delta   # Jacobian term
        )

        u = (params.phi + 1) / 2
        logp += beta.logpdf(u, self.phi_a, self.phi_b) - np.log(2)

        logp += invgamma.logpdf(
            params.eta2,
            a=self.eta2_a,
            scale=self.eta2_b,
        )

        for i, row in enumerate(params.P):
            alpha = self.P_base * np.ones(params.K)
            alpha[i] += self.P_diag
            row_safe = np.clip(row, EPS, 1.0)
            row_safe = row_safe / row_safe.sum()
            logp += dirichlet.logpdf(row_safe, alpha)

        return logp

# =========================
# PROPOSAL
# =========================
class MSSVProposal(StateSpaceModelProposal):
    """
    Proposal distribution for MCMC sampling of MSSV model parameters.
    
    The proposal can operate in following modes:
        - "rw": Random walk proposal. Parameters:
            - "covariance": Covariance matrix for the multivariate normal proposal in the unconstrained space.
        
        - "conditional": Conditional proposal based on the current trajectory. Parameters:
            - "prior": An instance of MSSVPrior.

        - "independent": Independent proposal from a fixed distribution. Parameters:
            - "mean": Mean vector for the multivariate normal proposal in the unconstrained space.
            - "covariance": Covariance matrix for the multivariate normal proposal in the unconstrained space.
    """
    def __init__(self, params: dict):
        self.mode = params["mode"]  # "rw", "conditional" or "independent"
        if self.mode not in ["rw", "conditional", "independent"]:
            raise ValueError(f"Unknown proposal mode: {self.mode}")
        
        default_params = {
            "rw": {
                "covariance": None
            },
            "conditional": {
                "prior": None
            },
            "independent": {
                "mean": None,
                "covariance": None
            }
        }

        for k in params:
            if k in default_params[self.mode]:
                default_params[self.mode][k] = params[k]

        self.params = default_params

    def update_params(self, new_params: dict):
        """
        Update the proposal parameters. Only updates the parameters relevant to the current mode.
        """
        for k in new_params:
            if k in self.params[self.mode]:
                self.params[self.mode][k] = new_params[k]

    def _sample_rw(self, rng: np.random.Generator, p: MSSVParams) -> MSSVParams:
        cfg = self.params["rw"]

        cov = cfg["covariance"]
        mean = np.zeros(cov.shape[0])

        z = rng.multivariate_normal(mean=mean, cov=cov)

        p_unconstrained = p.to_unconstrained()
        p_new_unconstrained = p_unconstrained + z
        p_new = MSSVParams.from_unconstrained(p_new_unconstrained)
        return p_new

    def _logpdf_rw(self, from_p: MSSVParams, to_p: MSSVParams) -> float:
        cfg = self.params["rw"]

        cov = cfg["covariance"]

        z_from = from_p.to_unconstrained()
        z_to = to_p.to_unconstrained()

        diff = z_to - z_from

        log_q_z = multivariate_normal.logpdf(
            diff,
            mean=np.zeros_like(diff),
            cov=cov,
            allow_singular=False,
        )

        log_jacobian = 0.0

        phi = np.clip(to_p.phi, -1 + EPS, 1 - EPS)
        log_jacobian += np.log(1.0 - phi**2)

        eta2 = max(to_p.eta2, EPS)
        log_jacobian += np.log(eta2)

        for i in range(to_p.K):
            row = np.clip(to_p.P[i], EPS, 1.0)
            row = row / row.sum()
            log_jacobian += np.sum(np.log(row))

        return log_q_z - log_jacobian
       
    def _sample_conditional(self, rng: np.random.Generator, p: MSSVParams, traj: List[MSSVState], n_phi_steps: int = 10) -> MSSVParams:
        """
        One Gibbs sweep over the parameters given a trajectory x_{0:T} (thesis Section 3.9.4, Appendix A).

        The parameters are updated in the order P, eta2, mu1, Delta_2..Delta_K, phi, and every update
        conditions on the most recent values of all other parameters. All updates except phi are exact
        draws from the conditional distributions; phi is updated by n_phi_steps Metropolis-Hastings steps
        with a truncated normal independent proposal.
        """
        cfg = self.params["conditional"]
        prior: MSSVPrior = cfg["prior"]  # Prior distribution for the parameters

        K = p.K
        h = np.array([state.h_t[0] for state in traj], dtype=float)    # h_0, ..., h_T
        s = np.array([state.s_t[0] for state in traj], dtype=int)      # s_0, ..., s_T (0-based regimes)
        T = len(h) - 1
        h_prev, h_curr = h[:-1], h[1:]     # h_{t-1}, h_t for t = 1..T
        s0, s_curr = s[0], s[1:]            # s_0 and s_t for t = 1..T

        def regime_means(mu1, diff):
            return np.concatenate(([mu1], mu1 + np.cumsum(diff)))

        mu1 = float(p.mu1)
        diff = np.exp(np.asarray(p.delta, dtype=float))     # Delta_2, ..., Delta_K
        phi = float(p.phi)

        # -----------------------
        # Transition matrix: P_i | x ~ Dirichlet(alpha_i + n_i)
        # -----------------------
        counts = np.zeros((K, K))
        np.add.at(counts, (s[:-1], s[1:]), 1)
        P = np.empty((K, K))
        for i in range(K):
            alpha = prior.P_base * np.ones(K)
            alpha[i] += prior.P_diag
            P[i] = rng.dirichlet(alpha + counts[i])

        # -----------------------
        # eta2 | mu, phi, x ~ IG(a + (T+1)/2, b + Q/2)
        # -----------------------
        mu = regime_means(mu1, diff)
        r0 = h[0] - mu[s0]
        r = h_curr - mu[s_curr] - phi * (h_prev - mu[s_curr])
        Q = (1 - phi**2) * r0**2 + np.sum(r**2)
        eta2 = 1.0 / rng.gamma(shape=prior.eta2_a + (T + 1) / 2, scale=1.0 / (prior.eta2_b + Q / 2))

        # -----------------------
        # mu1 | Delta, phi, eta2, x ~ N(m, V)
        # mu1 shifts every regime mean, so all time steps contribute.
        # -----------------------
        c = np.concatenate(([0.0], np.cumsum(diff)))        # offsets c_s = mu_s - mu_1
        z = h_curr - phi * h_prev - (1 - phi) * c[s_curr]
        w0 = h[0] - c[s0]
        prec = 1 / prior.mu_sd**2 + ((1 - phi**2) + T * (1 - phi)**2) / eta2
        b = prior.mu_mean / prior.mu_sd**2 + ((1 - phi**2) * w0 + (1 - phi) * np.sum(z)) / eta2
        mu1 = rng.normal(b / prec, np.sqrt(1 / prec))

        # -----------------------
        # Delta_k | mu1, Delta_{-k}, phi, eta2, x ~ TN_(0, inf)(m_k, V_k)
        # Delta_k shifts the regimes k..K, so all time steps with s_t >= k contribute.
        # -----------------------
        for j in range(K - 1):          # diff[j] = Delta_{j+2}; affects 0-based regimes >= j + 1
            k0 = j + 1
            mu = regime_means(mu1, diff)
            mu_minus = mu - diff[j] * (np.arange(K) >= k0)  # regime means without Delta_k
            mask = s_curr >= k0
            zk = h_curr[mask] - phi * h_prev[mask] - (1 - phi) * mu_minus[s_curr[mask]]
            ind0 = float(s0 >= k0)
            prec = 1 / prior.diff_sigma**2 + ((1 - phi**2) * ind0 + mask.sum() * (1 - phi)**2) / eta2
            b = prior.diff_mean / prior.diff_sigma**2 + ((1 - phi**2) * ind0 * (h[0] - mu_minus[s0]) + (1 - phi) * np.sum(zk)) / eta2
            m_k, sd_k = b / prec, np.sqrt(1 / prec)
            diff[j] = truncnorm.rvs((0 - m_k) / sd_k, np.inf, loc=m_k, scale=sd_k, random_state=rng)

        # -----------------------
        # phi | mu, eta2, x  (closed form does not exist, Metropolis-Hastings step)
        # p(phi | .) ∝ N(phi; B/A, eta2/A) 1{|phi|<1} (1+phi)^(a-1/2) (1-phi)^(b-1/2)
        # -----------------------
        mu = regime_means(mu1, diff)
        d = h - mu[s]                       # d_t = h_t - mu_{s_t}, t = 0..T
        e = h_prev - mu[s_curr]             # e_t = h_{t-1} - mu_{s_t}, t = 1..T
        A = np.sum(e**2) - d[0]**2
        B = np.sum(d[1:] * e)
        if A > 0:
            m_phi, sd_phi = B / A, np.sqrt(eta2 / A)
            lo, hi = (-1 - m_phi) / sd_phi, (1 - m_phi) / sd_phi
            for _ in range(n_phi_steps):
                phi_star = truncnorm.rvs(lo, hi, loc=m_phi, scale=sd_phi, random_state=rng)
                if not (-1 < phi_star < 1):
                    continue
                log_alpha = (prior.phi_a - 0.5) * (np.log1p(phi_star) - np.log1p(phi)) \
                          + (prior.phi_b - 0.5) * (np.log1p(-phi_star) - np.log1p(-phi))
                if np.log(rng.uniform()) < min(0.0, log_alpha):
                    phi = phi_star
        # If A <= 0 (degenerate trajectory), phi is kept unchanged, which also leaves the conditional invariant.

        return MSSVParams.from_mu(regime_means(mu1, diff), phi, eta2, P)

    def _logpdf_conditional(self, p: MSSVParams, traj: List[MSSVState]) -> float:
        cfg = self.params["conditional"]

        raise NotImplementedError("Conditional proposal logpdf is not implemented yet.")

    def _sample_independent(self, rng: np.random.Generator) -> MSSVParams:
        cfg = self.params["independent"]

        mean = cfg["mean"]
        cov = cfg["covariance"]

        z = rng.multivariate_normal(mean=mean, cov=cov)

        idx = 0
        D = len(z)
        K_float = np.sqrt(D - 2)
        if not np.isclose(K_float, round(K_float)):
            raise ValueError(
                f"Invalid parameter vector dimension D={D}; "
                f"expected D = K^2 + 2"
            )
        K = int(round(K_float))

        mu1 = z[idx]
        idx += 1

        delta = z[idx: idx + (K - 1)]
        idx += (K - 1)

        phi_unconstrained = z[idx]
        phi = np.tanh(phi_unconstrained)
        idx += 1

        log_eta2 = z[idx]
        eta2 = np.exp(log_eta2)
        idx += 1

        P = np.zeros((K, K))
        for i in range(K):
            logits = z[idx: idx + (K - 1)]
            idx += (K - 1)

            exp_logits = np.exp(logits)

            denom = 1.0 + np.sum(exp_logits)

            row = np.empty(K)
            row[:-1] = exp_logits / denom
            row[-1] = 1.0 / denom

            P[i] = row

        return MSSVParams(
            mu1=mu1,
            delta=np.asarray(delta),
            phi=phi,
            eta2=eta2,
            P=P,
        )

    def _logpdf_independent(self, p: MSSVParams) -> float:
        cfg = self.params["independent"]

        mean = cfg["mean"]
        cov = cfg["covariance"]

        K = p.K
        z_parts = []

        z_parts.append(np.array([p.mu1]))   # mu1

        z_parts.append(np.asarray(p.delta)) # delta

        # -------------------------------------------------
        # phi in (-1,1)
        # x = atanh(phi)
        #
        # Jacobian:
        #   dphi/dx = 1 - phi^2
        # Therefore:
        #   log |dphi/dx|
        # -------------------------------------------------
        phi = np.clip(p.phi, -1 + EPS, 1 - EPS)
        phi_unconstrained = np.arctanh(phi)
        z_parts.append(np.array([phi_unconstrained]))
        log_jacobian = np.log(1.0 - phi**2)

        # -------------------------------------------------
        # eta2 > 0
        # x = log(eta2)
        #
        # Jacobian:
        #   deta2/dx = eta2
        # -------------------------------------------------
        eta2 = max(p.eta2, EPS)
        log_eta2 = np.log(eta2)
        z_parts.append(np.array([log_eta2]))
        log_jacobian += np.log(eta2)

        # -------------------------------------------------
        # Transition matrix
        #
        # Row transform:
        #   a_j = log(p_j / p_K)
        #
        # Jacobian determinant for inverse softmax:
        #   |J| = prod_j p_j
        #
        # Therefore:
        #   log|J| = sum log(p_j)
        # -------------------------------------------------
        for i in range(K):
            row = np.clip(p.P[i], EPS, 1.0)
            row = row / row.sum()

            logits = np.log(row[:-1]) - np.log(row[-1])

            z_parts.append(logits)

            log_jacobian += np.sum(np.log(row))

        # -------------------------------------------------
        # Build unconstrained vector
        # -------------------------------------------------
        z = np.concatenate(z_parts)

        # -------------------------------------------------
        # Gaussian log-density
        # -------------------------------------------------
        log_q_z = multivariate_normal.logpdf(
            z,
            mean=mean,
            cov=cov,
            allow_singular=False,
        )

        # -------------------------------------------------
        # Density on constrained space
        # -------------------------------------------------
        return log_q_z - log_jacobian

    def sample(self, rng: np.random.Generator, from_p: MSSVParams = None, traj: List[MSSVState] = None) -> MSSVParams:
        """
        Sample a new MSSVParams parameter set based on the proposal mode.

        Parameters
        ----------
            rng: np.random.Generator
                Random number generator for sampling.
            from_p: MSSVParams, optional
                Current parameter set to propose from (required for "rw" and "conditional" modes).
            traj: List[MSSVState], optional
                Trajectory of states to condition on (required for "conditional" mode).

        Returns
        -------
            new_params: MSSVParams
                Proposed new parameter set.
        """

        if self.mode == "rw":
            if from_p is None:
                raise ValueError("from_p must be provided for random walk proposal")
            return self._sample_rw(rng, from_p)
        elif self.mode == "conditional":
            if traj is None:
                raise ValueError("traj must be provided for conditional proposal")
            return self._sample_conditional(rng, from_p, traj)
        else: # "independent"
            return self._sample_independent(rng)
    
    def logpdf(self, to_p: MSSVParams, from_p: MSSVParams = None, traj: List[MSSVState] = None) -> float:
        """
        Compute the log-probability density of proposing to_p from from_p according to the proposal sampling mode.

        Parameters
        ----------
            to_p: MSSVParams
                Proposed parameter set.
            from_p: MSSVParams, optional
                Current parameter set (required for "rw" and "conditional" modes).
            traj: List[MSSVState], optional
                Trajectory of states to condition on (required for "conditional" mode).

        Returns
        -------
            log_prob: float
                Log-probability density of proposing to_p from from_p.
        """

        if self.mode == "rw":
            if from_p is None:
                raise ValueError("from_p must be provided for random walk proposal")
            return self._logpdf_rw(from_p, to_p)
        elif self.mode == "conditional":
            if traj is None:
                raise ValueError("traj must be provided for conditional proposal")
            return self._logpdf_conditional(to_p, traj)
        else: # "independent"
            return self._logpdf_independent(to_p)
    
    
# =========================
# MODEL
# =========================
class MSSVModel(StateSpaceModel):
    """
    Markov-Switching Stochastic Volatility Model

    A model used for capturing regime-switching behavior in financial time series, by modeling
    the log-volatility as a latent variable that switches between different regimes.

    Model definition:
        h_t -- log-volatility (continuous latent state)
        s_t -- regime (categorical latent state vector)
        y_t -- observation (observable returns)

        s_0 ~ Uniform{1, ..., K}
        h_0 | s_0 ~ N(mu_{s_0}, sigma_eta_{s_0}^2)
        s_t | s_{t-1} ~ Categorical(P_{s_{t-1}, :))
        h_t | h_{t-1}, s_t ~ N(mu_{s_t} + phi * (h_{t-1} - mu_{s_t}), sigma_eta^2)
        y_t | h_t ~ N(0, exp(h_t))
    """
    params_type = MSSVParams
    state_type = MSSVState
    prior_type = MSSVPrior
    proposal_type = MSSVProposal

    def __init__(self, rng=None):
        super().__init__(rng)

    def sample_observation(self, theta : MSSVParams, state: MSSVState) -> np.ndarray:
        """
        Sample an observation y_t given state x_t = (h_t, s_t) and parameters theta.

        y_t ~ p(y_t | x_t, theta)

        Parameters
        ----------
            theta: MSSVParams
                Model parameters.
            state: MSSVState
                Current state of size N. 
        Returns
        -------
            y_t: np.ndarray
                Sampled observation with shape (N,).
        """
        h_t = state.h_t
        return self.rng.normal(0.0, np.exp(0.5 * h_t))

    def sample_initial_state(self, theta : MSSVParams, size: int = 1) -> MSSVState:
        """
        Sample the initial state x_0 = (h_0, s_0) given initial parameters theta.

        x_0 ~ p(x_0 | theta)

        Parameters
        ----------
            theta: MSSVParams
                Model parameters.
            size: int
                Number of initial states to sample. This influences the shape of returned arrays in MSSVModelState. (default = 1)
        Returns
        -------
            state: MSSVModelState
                Sampled initial state with the shapes:
                    h_0: (size,)
                    s_0: (size, K)
        """
        K = len(theta.mu)

        # Uniformly sample initial regimes
        s0 = self.rng.integers(0, K, size=size)

        # Sample initial log-volatilities based on regimes
        var = theta.eta2 / (1 - theta.phi ** 2)  # Stationary variance of AR(1) process
        h0 = self.rng.normal(theta.mu[s0], np.sqrt(var))   # np.random.normal uses stddev as second parameter

        return MSSVState(h0, s0)

    def sample_next_state(self, theta : MSSVParams, state: MSSVState) -> MSSVState:
        """
        Sample the next state x_t = (h_t, s_t) given previous state x_t-1 and new parameters theta.

        x_t ~ p(x_t | x_{t-1}, theta)

        Parameters
        ----------
            theta: MSSVParams
                Model parameters.
            state: MSSVState
                Previous state of size N.
        Returns
        -------
            state: MSSVState
                Sampled next state of size N.
        """
        h_prev, s_prev = state.h_t, state.s_t
        N = len(state)

        # Regime transition
        # Cumulative transition probabilities are computed once on the (K, K) matrix instead of on the
        # gathered (N, K) rows; the last column (= 1) is never exceeded by u, so it is dropped.
        cum_P = np.cumsum(theta.P, axis=1)[:, :-1]
        u = self.rng.random(N)                  # (N,): random uniform values [0,1)
        s_t = np.sum(cum_P[s_prev] < u[:, None], axis=1)     # (N,): new regime indices

        # Volatility transition
        mu = theta.mu[s_t]

        h_t = mu + theta.phi * (h_prev - mu) + self.rng.normal(size=N, scale=np.sqrt(theta.eta2))
    
        return MSSVState(h_t, s_t)
    
    def expected_next_state(self, theta : MSSVParams, state: MSSVState) -> MSSVState:
        """
        Compute the expected next state given current state and parameters theta.

        E[x_t | x_{t-1}, theta]

        Parameters
        ----------
            theta: MSSVParams
                Model parameters.
            state: MSSVState
                Current state of size N.
        Returns
        -------
            state: MSSVState
                Expected next state of size N.
        """
        h_prev, s_prev = state.h_t, state.s_t

        # Expected regime distribution
        probs = theta.P[s_prev]

        # Expected log-volatility
        h_exp = np.sum(
            probs * (theta.mu + theta.phi * (h_prev[:, None] - theta.mu)),
            axis=1
        )                                            # (N,)
        s_exp = probs.argmax(axis=1)                            # (N,)

        return MSSVState(h_exp, s_exp)
    
    def likelihood(self, y_t: float, theta : MSSVParams, state: MSSVState) -> np.ndarray:
        """
        Compute the likelihoods of observation y_t given current states with shape (N,).

        p(y_t | x_t, theta) ~ N(0, exp(h_t))

        Parameters
        ----------
            y_t: float
                Observation at time t.
            theta: MSSVParams
                Model parameters.
            state: MSSVState
                Current state of size N.
        Returns
        -------
            likelihood: np.ndarray
                Likelihood values with shape (N,).
        """
        h_t = state.h_t
        return np.exp(self.log_likelihood(y_t, theta, state))

    def log_likelihood(self, y_t: float, theta : MSSVParams, state: MSSVState) -> np.ndarray:
        """
        Compute the log-likelihood of observation y_t given current state.

        Parameters
        ----------
            y_t: float
                Observation at time t.
            theta: MSSVParams
                Model parameters.
            state: MSSVState
                Current state of size N.
        Returns
        -------
            log_likelihood: np.ndarray
                Log-likelihood values with shape (N,).
        """
        h_t = state.h_t
        return -0.5 * (
            np.log(2*np.pi)
            + h_t
            + y_t*y_t*np.exp(-h_t)
        )
    
    def transition_density(self, theta : MSSVParams, state_prev: MSSVState, state_next: MSSVState) -> np.ndarray:
        """
        Compute the state transition density p(x_t | x_{t-1}, theta).

        p(x_t | x_{t-1}, theta) = p(s_t | s_{t-1}, theta) * p(h_t | h_{t-1}, s_t, theta)

        Parameters
        ----------
            theta: MSSVParams
                Model parameters.
            state_prev: MSSVState
                Previous state of size N.
            state_next: MSSVState
                Next state of size N.
        Returns
        -------
            transition_prob: np.ndarray
                Transition probabilities with shape (N,).
        """
        return np.exp(self.log_transition_density(theta, state_prev, state_next))
    
    def log_transition_density(self, theta : MSSVParams, state_prev: MSSVState, state_next: MSSVState) -> np.ndarray:
        """
        Compute the log of the state transition density log p(x_t | x_{t-1}, theta).

        log p(x_t | x_{t-1}, theta) = log p(s_t | s_{t-1}, theta) + log p(h_t | h_{t-1}, s_t, theta)

        Parameters
        ----------
            theta: MSSVParams
                Model parameters.
            state_prev: MSSVState
                Previous state of size N.
            state_next: MSSVState
                Next state of size N.
        Returns
        -------
            log_transition_prob: np.ndarray
                Log transition probabilities with shape (N,).
        """
        h_prev, s_prev = state_prev.h_t, state_prev.s_t
        h_next, s_next = state_next.h_t, state_next.s_t

        # Regime transition log-probability
        log_p_s = np.log(theta.P[s_prev, s_next])

        # Volatility transition log-probability
        mu = theta.mu[s_next]

        mean_h = mu + theta.phi * (h_prev - mu)
        diff = h_next - mean_h
        eta2 = theta.eta2

        log_p_h = -0.5 * (
            np.log(2 * np.pi * eta2)
            + diff * diff / eta2
        )

        return log_p_s + log_p_h

    def initial_state_density(self, theta : MSSVParams, state: MSSVState) -> np.ndarray:
        """
        Compute the density of the initial state p(x_0 | theta).

        p(x_0 | theta) = p(s_0 | theta) * p(h_0 | s_0, theta)

        Parameters
        ----------
            theta: MSSVParams
                Model parameters.
            state: MSSVState
                Initial state of size N.
        Returns
        -------
            initial_density: np.ndarray
                Initial state densities with shape (N,).
        """
        return np.exp(self.log_initial_state_density(theta, state))

    def log_initial_state_density(self, theta : MSSVParams, state: MSSVState) -> np.ndarray:
        """
        Compute the log of the density of the initial state log p(x_0 | theta).

        log p(x_0 | theta) = log p(s_0 | theta) + log p(h_0 | s_0, theta)

        Parameters
        ----------
            theta: MSSVParams
                Model parameters.
            state: MSSVState
                Initial state of size N.
        Returns
        -------
            log_initial_density: np.ndarray
                Log initial state densities with shape (N,).
        """
        h_0, s_0 = state.h_t, state.s_t

        # Regime probabilities (uniform)
        log_p_s = -np.log(theta.K)

        # Volatility distribution
        var = theta.eta2 / (1 - theta.phi ** 2)
        mu = theta.mu[s_0]
        diff = h_0 - mu

        log_p_h = -0.5 * (
            np.log(2 * np.pi * var)
            + diff * diff / var
        )

        return log_p_s + log_p_h