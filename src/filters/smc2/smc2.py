import os
import copy
import numpy as np
import arviz as az
import h5py
from concurrent.futures import ProcessPoolExecutor
import tempfile
from pathlib import Path

from src.filters.smc.base_pf import ParticleFilter
from src.models.base import StateSpaceModel, StateSpaceModelParams, StateSpaceModelState, StateSpaceModelPrior, StateSpaceModelProposal
from src.filters.smc.resampling import systematic_resampling

from typing import List


class ThetaParticle:
    "Container for parameter particles in SMC2."
    def __init__(self, theta: StateSpaceModelParams, x_particles: StateSpaceModelState, theta_logweight: float, loglik: float = 0.0):
        self.theta = theta                      # Model parameters in this particle
        self.x_particles = x_particles          # Resampled state particles at the current time step of the particle filter attached to theta.
        self.theta_logweight = theta_logweight  # Log weight of this parameter particle (reset to 0 after resampling)
        self.loglik = loglik                    # Log of the particle filter likelihood estimate log Z_t(theta, U_t) of the attached filter.
                                                # Accumulated over all time steps and never reset, as it is needed in the PMMH acceptance ratio.

    def copy(self):
        return ThetaParticle(
            theta=self.theta.copy(),
            x_particles=self.x_particles.copy(),
            theta_logweight=self.theta_logweight,
            loglik=self.loglik,
        )


def _model_with_rng(model: StateSpaceModel, seed: int) -> StateSpaceModel:
    """
    Rebuild a model with its own random number generator. Objects sent to worker processes are pickled together
    with the state of their generator, so without this every worker would draw the same random numbers.
    """
    return model.__class__(rng=np.random.default_rng(seed))


def _pf_with_rng(pf: ParticleFilter, seed: int) -> ParticleFilter:
    "Rebuild a particle filter around a model with its own random number generator (see _model_with_rng)."
    model = _model_with_rng(pf.model, seed)
    return pf.__class__(model=model, n_particles=pf.N, resampler=pf.resampler)


class SMC2:
    def __init__(
        self,
        pf: ParticleFilter,
        N_theta: int,
        gamma: float = 1.0,
        R: int = 1,
        proposal_params=None,
        kwargs_prior=None,
    ):
        """
        The SMC^2 algorithm for joint state and parameter estimation in state-space models.

        Parameters
        ----------
        pf : ParticleFilter
            An instance of a particle filter.
        N_theta : int
            Number of parameter particles.
        gamma : float, optional
            Fraction of effective sample size (ESS) below which resampling is triggered. Default is 1.0 (resample when ESS < gamma * N_theta).
        R : int, optional
            Number of times to resample each parameter particle in rejuvenation step. Default is 1.
        proposal_params : dict, optional
            Keyword arguments for the proposal distribution.
        kwargs_prior : dict, optional
            Keyword arguments for the prior distribution.
        """
        self.pf = pf
        self.model = pf.model
        self.rng = pf.model.rng

        self.N_theta = N_theta
        self.N_x = pf.N
        self.gamma = gamma
        self.R = R

        self.proposal_params = proposal_params if proposal_params is not None else {}
        self.kwargs_prior = kwargs_prior if kwargs_prior is not None else {}

        prior_cls = self.model.prior_type
        self.prior = prior_cls(**self.kwargs_prior)

        proposal_cls = self.model.proposal_type
        self.proposal = proposal_cls(self.proposal_params)

        # Set number of workers for parallel processing. If running on SLURM, use the number of CPUs allocated to the job. Otherwise, use number of available CPUs.
        self.n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))

    def _seed(self) -> int:
        return int(self.rng.integers(1e9))

    def _initialize_theta_particles(self) -> List[ThetaParticle]:
        theta_particles = []

        for _ in range(self.N_theta):
            theta = self.prior.sample(self.rng)
            x_particles = self.model.sample_initial_state(theta, size=self.N_x)
            theta_particles.append(ThetaParticle(theta, x_particles, theta_logweight=0.0, loglik=0.0))

        return theta_particles

    def _normalize_weights(self, theta_particles: List[ThetaParticle]):
        logweights = np.array([
            p.theta_logweight
            for p in theta_particles
        ])

        max_logw = np.max(logweights)
        w = np.exp(logweights - max_logw)
        w /= np.sum(w)

        return w

    def _resample_theta_particles(self, theta_particles: List[ThetaParticle]) -> List[ThetaParticle]:

        w = self._normalize_weights(theta_particles)

        idx = systematic_resampling(w, self.rng)

        new_particles = []

        for i in idx:
            p: ThetaParticle = theta_particles[i]
            p = p.copy()            # Copies theta, the state particles and the likelihood estimate together.
            p.theta_logweight = 0.0
            new_particles.append(p)

        return new_particles, idx

    def _rejuvenate(self, theta_particles: List[ThetaParticle], y_history: List, executor: ProcessPoolExecutor) -> List[ThetaParticle]:
        args = [
            (
                particle,
                y_history,
                self.pf,
                self.prior,
                self.proposal,
                self._seed()
            )
            for particle in theta_particles
        ]

        results = list(
            executor.map(_rejuvenate_particle, args)
        )
        theta_particles = [res[0] for res in results]
        diagnostics = [res[1] for res in results]

        return theta_particles, diagnostics

    def _compute_proposal_moments(self,theta_particles: List[ThetaParticle]):
        """
        Compute weighted empirical mean/covariance in unconstrained parameter space. Used for updating proposal distribution.
        """
        w = self._normalize_weights(theta_particles)

        Z = np.array([
            p.theta.to_unconstrained()
            for p in theta_particles
        ])

        mu = np.sum(w[:, None] * Z, axis=0)     # Weighted mean

        centered = Z - mu
        Sigma = centered.T @ (w[:, None] * centered)    # Weighted covariance

        Sigma += 1e-8 * np.eye(Sigma.shape[0])  # Add a small diagonal term for numerical stability

        return mu, Sigma

    def _init_theta_hdf5_history(self, output_dir, theta_particles: List[ThetaParticle], T):
        h5_path = output_dir / "theta_history.h5"
        theta_dim = len(theta_particles[0].theta.to_vector())

        h5f = h5py.File(h5_path, "w")
        h5f.create_dataset(
            "theta",
            shape=(T + 1, self.N_theta, theta_dim),
            dtype="f8",
            chunks=(1, self.N_theta, theta_dim),
            compression="gzip",
            compression_opts=4,
        )

        h5f.create_dataset(
            "logweights",
            shape=(T + 1, self.N_theta),
            dtype="f8",
            chunks=(1, self.N_theta),
            compression="gzip",
            compression_opts=4,
        )

        h5f.create_dataset(
            "ess",
            shape=(T + 1,),
            dtype="f8",
            compression="gzip",
            compression_opts=4,
        )
        h5f.create_dataset(
            "resampled_times",
            shape=(0,),
            maxshape=(None,),
            dtype="i8",
            compression="gzip",
            compression_opts=4,
        )
        h5f.create_dataset(
            "acceptance_rate",
            shape=(0,),
            maxshape=(None,),
            dtype="f8",
            compression="gzip",
            compression_opts=4,
        )
        return h5f

    def _write_theta_step(self, h5f, t, theta_particles: List[ThetaParticle], ess):
        theta_vecs = np.stack([p.theta.to_vector() for p in theta_particles], axis=0)
        logweights = np.array([p.theta_logweight for p in theta_particles], dtype=np.float64)

        # Save normalized logweights
        max_logw = np.max(logweights)
        w = np.exp(logweights - max_logw)
        w /= np.sum(w)
        logweights = np.log(w)

        h5f["theta"][t] = theta_vecs
        h5f["logweights"][t] = logweights
        h5f["ess"][t] = ess

    def _init_state_hdf5_history(self, output_dir, theta_particles: List[ThetaParticle], T, save_factor):
        h5_path = output_dir / "state_history.h5"
        state_dim = theta_particles[0].x_particles.to_numpy().shape[1]  # The shape is (N, state_dim)

        h5f = h5py.File(h5_path, "w")
        # Filtering: state particles x_t | y_{1:t} at each time step t = 0, ..., T for all theta particles.
        h5f.create_dataset(
            "x_particles",
            shape=(T+1, self.N_x * save_factor, state_dim),  # Store save_factor times the number of x_particles across all theta particles for better diversity visualization
            dtype="f8",
            chunks=(1, self.N_x * save_factor, state_dim),
            compression="gzip",
            compression_opts=4,
        )
        # Dataset for final trajectories for each theta particle. This will be used for smoothing.
        h5f.create_dataset(
            "trajectories",
            shape=(self.N_theta, T+1, save_factor, state_dim),  # shape (N_theta, T+1, save_factor, state_dim)
            dtype="f8",
            chunks=(1, T+1, save_factor, state_dim),
            compression="gzip",
            compression_opts=4,
        )
        # Normalized log weights of the trajectories of each theta particle.
        # These are the final theta weights corrected by the ratio of the likelihood estimates of the new and the stored particle filter runs.
        h5f.create_dataset(
            "trajectory_logweights",
            shape=(self.N_theta,),
            dtype="f8",
        )
        # One-step-ahead prediction: at index t, state particles x_{t+1} | y_{1:t} for t = 0, ..., T.
        h5f.create_dataset(
            "x_particles_pred",
            shape=(T+1, self.N_x * save_factor, state_dim),  # Store save_factor times the number of x_particles across all theta particles for better diversity visualization
            dtype="f8",
            chunks=(1, self.N_x * save_factor, state_dim),
            compression="gzip",
            compression_opts=4,
        )
        return h5f

    def _thin_state_particles(self, theta_logweights: np.ndarray, x_particles: List[StateSpaceModelState], save_factor: int) -> np.ndarray:
        """
        Represent the mixture sum_m Omega^(m) (1/N_x) sum_i delta(X^(m,i)) by N_x * save_factor equally weighted particles,
        obtained by systematic resampling. The state particles of every theta particle must be equally weighted.
        """
        x_particles = np.array([x.to_numpy() for x in x_particles])     # shape (N_theta, N_x, state_dim)
        x_particles = x_particles.reshape(-1, x_particles.shape[-1])

        w = np.exp(theta_logweights - np.max(theta_logweights))
        w /= np.sum(w)
        w_expanded = np.repeat(w, self.N_x)  # shape (N_theta * N_x,)
        w_expanded /= np.sum(w_expanded)  # Normalize the expanded weights

        idx = systematic_resampling(w_expanded, self.rng, N_out=self.N_x * save_factor)
        return x_particles[idx]

    def _write_filter_step(self, h5f, t, theta_particles: List[ThetaParticle], save_factor: int):
        """
        Filtering distribution p(x_t | y_{1:t}) at the end of iteration t: resampled state particles of every theta particle, weighted by the current theta weights.
        """
        theta_logweights = np.array([p.theta_logweight for p in theta_particles], dtype=np.float64)
        h5f["x_particles"][t] = self._thin_state_particles(theta_logweights, [p.x_particles for p in theta_particles], save_factor)

    def _write_pred_step(self, h5f, t, theta_logweights: np.ndarray, x_particles_pred: List[StateSpaceModelState], save_factor: int):
        """
        Predictive distribution p(x_{t+1} | y_{1:t}): state particles propagated to time t+1, weighted by the theta weights at the end of iteration t,
        i.e. before the reweighting with y_{t+1}. The order of x_particles_pred must match theta_logweights.
        """
        h5f["x_particles_pred"][t] = self._thin_state_particles(theta_logweights, x_particles_pred, save_factor)

    def _write_trajectories_step(self, h5f, theta_id, trajectories: np.ndarray):
        # trajectories shape: (T+1, save_factor, state_dim)
        h5f["trajectories"][theta_id] = trajectories

    def _append_resampled_time(self, h5f, time_index):
        ds = h5f["resampled_times"]
        ds.resize((ds.shape[0] + 1,))
        ds[-1] = time_index

    def _append_acceptance_rate(self, h5f, rate):
        ds = h5f["acceptance_rate"]
        ds.resize((ds.shape[0] + 1,))
        ds[-1] = rate

    def run(self, y, output_dir, logger=None, save_factor=1):
        """
        Run the SMC2 algorithm on the given data.

        Parameters
        ----------
        y: list or array-like, shape (T,)
            Observations over time.
        logger: logging.Logger, optional
            Logger for debug/info messages. If None, no logging is done.
        save_factor: int, optional, default=1
            Factor to determine the number of state particles to save in the history at each time step. The number of state particles saved will be N_x * save_factor.
        output_dir: pathlib.Path
            Directory to save all the history.

        Returns
        -------
        None. The history of particles, weights, ESS, and resampled times are saved in an HDF5 file in the output directory.
        """
        output_dir = Path(output_dir)
        if logger is not None:
            logger.info("Initializing theta particles...")
            logger.info(f"Number of cores for parallel processing: {self.n_workers}")
        theta_particles = self._initialize_theta_particles()

        T = len(y)
        if logger is not None:
            logger.info("Opening HDF5 history file...")
        h5f_theta = self._init_theta_hdf5_history(output_dir, theta_particles, T)
        h5f_state = self._init_state_hdf5_history(output_dir, theta_particles, T, save_factor)
        self._write_theta_step(h5f_theta, 0, theta_particles, np.nan)
        self._write_filter_step(h5f_state, 0, theta_particles, save_factor)

        with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
            for t in range(T):
                if logger is not None:
                    logger.info(f"Time step {t+1}/{T}")

                y_t = y[t]

                # Theta weights at the end of the previous iteration, needed for the predictive distribution of x_{t+1} | y_{1:t}.
                theta_logweights_prev = np.array([p.theta_logweight for p in theta_particles], dtype=np.float64)

                args = [
                    (
                        particle,
                        y_t,
                        self.model,
                        self.N_x,
                        self._seed()
                    )
                    for particle in theta_particles]

                results = list(executor.map(_update_theta_particle, args))

                theta_particles = [particle for particle, _ in results]
                x_particles_pred = [x_particles for _, x_particles in results]

                # The propagated particles (before reweighting with y_{t+1}) and the previous theta weights give x_{t+1} | y_{1:t}.
                # This must be written before the theta particles are resampled, so that the two lists are aligned.
                self._write_pred_step(h5f_state, t, theta_logweights_prev, x_particles_pred, save_factor)
                del x_particles_pred

                # ESS
                w = self._normalize_weights(theta_particles)
                ess = 1.0 / np.sum(w**2)
                if logger is not None:
                    logger.info(f"- ESS: {ess:.2f} / {self.N_theta}")

                if ess < self.gamma * self.N_theta:
                    if logger is not None:
                        logger.info(f"- ESS below threshold. Resampling and rejuvenating...")
                    # Resample theta particles
                    theta_particles, idx = self._resample_theta_particles(theta_particles)

                    # Update proposal moments
                    mu, Sigma = self._compute_proposal_moments(theta_particles)
                    new_params = {
                        "mean": mu,
                        "covariance": Sigma
                    }
                    self.proposal.update_params(new_params)

                    self._append_resampled_time(h5f_theta, t+1)

                    for r in range(self.R):
                        # PMMH rejuvenation
                        theta_particles, diagnostics = self._rejuvenate(theta_particles, y[:t+1], executor)

                        acceptance_rate = float(np.mean([d[-1] for d in diagnostics]))
                        self._append_acceptance_rate(h5f_theta, acceptance_rate)
                        if logger is not None:
                            logger.info(f"Rejuvenation step {r+1}/{self.R}: acceptance rate {acceptance_rate:.3f}")

                self._write_theta_step(h5f_theta, t + 1, theta_particles, ess)
                self._write_filter_step(h5f_state, t + 1, theta_particles, save_factor)

            # Predictive distribution x_{T+1} | y_{1:T}: propagate the final state particles once more.
            theta_logweights_final = np.array([p.theta_logweight for p in theta_particles], dtype=np.float64)
            args = [(particle, self.model, self._seed()) for particle in theta_particles]
            x_particles_pred = list(executor.map(_predict_theta_particle, args))
            self._write_pred_step(h5f_state, T, theta_logweights_final, x_particles_pred, save_factor)
            del x_particles_pred

        h5f_theta.attrs["T"] = T
        h5f_theta.attrs["N_theta"] = self.N_theta
        h5f_theta.attrs["N_x"] = self.N_x
        h5f_theta.attrs["gamma"] = self.gamma
        h5f_theta.close()

        if logger is not None:
            logger.info(f"SMC2 completed. Moving to smoothing problem")

        # Smoothing. The genealogies of the particle filters are not stored during the run, so every theta particle
        # runs a new particle filter on y_{1:T} and draws its trajectories from it. To keep the result exact, the weight of every theta particle
        # is multiplied by the ratio of the likelihood estimate of the new run and the stored estimate (exchange step).
        trajectory_logweights = np.empty(self.N_theta, dtype=np.float64)

        # Create new exceutor for smoothing trajectories with fewer workers to avoid memory issues, as smoothing is much more memory intensive.
        with ProcessPoolExecutor(max_workers=max(1, self.n_workers // 8)) as executor:
            args = [
                (
                    i,
                    particle,
                    y,
                    self.pf,
                    save_factor,
                    output_dir,
                    self._seed(),
                )
                for i, particle in enumerate(theta_particles)
            ]

            for i, tmp_file, loglik_new in executor.map(_compute_smoothing_trajectories, args):
                if logger is not None:
                    logger.info(f"Writing smoothing trajectories for theta particle {i+1}/{self.N_theta}")

                trajectories = np.load(tmp_file)
                self._write_trajectories_step(h5f_state, i, trajectories)
                os.remove(tmp_file)

                particle = theta_particles[i]
                trajectory_logweights[i] = particle.theta_logweight + loglik_new - particle.loglik

            # Save normalized log weights of the trajectories
            max_logw = np.max(trajectory_logweights)
            w = np.exp(trajectory_logweights - max_logw)
            w /= np.sum(w)
            h5f_state["trajectory_logweights"][:] = np.log(w)
            if logger is not None:
                logger.info(f"ESS of trajectory weights after exchange correction: {1.0 / np.sum(w**2):.2f} / {self.N_theta}")

            h5f_state.attrs["T"] = T
            h5f_state.attrs["N_theta"] = self.N_theta
            h5f_state.attrs["N_x"] = self.N_x
            h5f_state.attrs["save_factor"] = save_factor
            h5f_state.close()

def _compute_smoothing_trajectories(args: tuple[int, ThetaParticle, np.ndarray, ParticleFilter, int, str, int]) -> tuple[int, str, float]:
    i, particle, y, pf, save_factor, output_dir, seed = args
    pf = _pf_with_rng(pf, seed)

    theta = particle.theta

    history = pf.run(y, theta)
    loglik_new = history[-1][3]
    trajectories, _ = pf.smoothing_trajectories(
        history,
        n_traj=save_factor,
    )

    trajectories = np.array(
        [traj.to_numpy() for traj in trajectories]
    )

    tmp_file = Path(output_dir) / f"traj_{i}.npy"
    np.save(tmp_file, trajectories)

    return i, str(tmp_file), loglik_new

def _update_theta_particle(args: tuple[ThetaParticle, float, StateSpaceModel, int, int]) -> tuple[ThetaParticle, StateSpaceModelState]:
    particle, y_t, model, N_x, seed = args
    model = _model_with_rng(model, seed)
    rng = model.rng

    # Propagation
    x_particles = model.sample_next_state(particle.theta, particle.x_particles)

    # Weighting
    log_weights = model.log_likelihood(y_t, particle.theta, x_particles)

    max_log_w = np.max(log_weights)
    weights = np.exp(log_weights - max_log_w)
    weights_sum = np.sum(weights)
    weights /= weights_sum

    # Incremental likelihood
    loglik_increment = max_log_w + np.log(weights_sum / N_x)

    # Resampling
    indices = systematic_resampling(weights, rng)
    x_particles_new = x_particles[indices]      # All particles are now equally weighted (1/N_x), so we dont have to carry on weights.

    particle.x_particles = x_particles_new
    particle.theta_logweight += loglik_increment
    particle.loglik += loglik_increment

    return particle, x_particles

def _predict_theta_particle(args: tuple[ThetaParticle, StateSpaceModel, int]) -> StateSpaceModelState:
    particle, model, seed = args
    model = _model_with_rng(model, seed)
    return model.sample_next_state(particle.theta, particle.x_particles)

def _rejuvenate_particle(args: tuple[ThetaParticle, np.ndarray, ParticleFilter, StateSpaceModelPrior, StateSpaceModelProposal, int]):
    """
    One PMMH move with target bar{pi}_t. The likelihood estimate of the current
    state is the stored estimate particle.loglik of the attached particle filter; it must not be recomputed.
    """
    particle, y_history, pf, prior, proposal, seed = args
    rng = np.random.default_rng(seed)
    pf = _pf_with_rng(pf, rng.integers(1e9))

    theta_current = particle.theta
    loglik_current = particle.loglik

    theta_prop = proposal.sample(rng, theta_current)

    prior_prop = prior.logpdf(theta_prop)
    prior_current = prior.logpdf(theta_current)
    proposal_forward = proposal.logpdf(theta_prop, theta_current)
    proposal_backward = proposal.logpdf(theta_current, theta_prop)

    if not np.isfinite(prior_prop):
        # Proposal outside the support of the prior: reject without running the particle filter.
        return particle, (-np.inf, -np.inf, loglik_current, prior_prop, prior_current, proposal_backward, proposal_forward, False)

    proposed_history = pf.run(y_history, theta_prop, only_last_step=True)
    x_particles = proposed_history[-1][0]       # Resampled state particles at the last time step
    loglik_prop = proposed_history[-1][3]

    log_alpha = (
        loglik_prop
        + prior_prop
        + proposal_backward
        - loglik_current
        - prior_current
        - proposal_forward
    )

    diagnostics = (log_alpha, loglik_prop, loglik_current, prior_prop, prior_current, proposal_backward, proposal_forward)

    if np.log(rng.uniform()) < log_alpha:
        return ThetaParticle(theta_prop, x_particles, particle.theta_logweight, loglik_prop), diagnostics + (True,)

    return particle, diagnostics + (False,)
