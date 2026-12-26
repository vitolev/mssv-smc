import numpy as np
import pytest
import os
import h5py
from pathlib import Path

from src.models.mssv import MSSVModel, MSSVParams
from src.models.lgm import LGModel, LGModelParams
from src.filters.smc.bootstrap_pf import BootstrapParticleFilter
from src.filters.smc2.smc2 import SMC2
from src.filters.smc.resampling import systematic_resampling

def test_smc2_mssv():
    rng = np.random.default_rng(42)

    # Define model parameters
    theta = MSSVParams.from_mu(
        mu=[0.0, 1.0],
        phi=0.9,
        eta2=0.1,
        P=[[0.9, 0.1], [0.2, 0.8]]
    )
    model = MSSVModel(rng)

    # Generate synthetic data
    T = 10
    state_true = model.sample_initial_state(theta, size=1)
    y = []
    for t in range(T):
        state_true = model.sample_next_state(theta, state_true)
        y_t = model.sample_observation(theta, state_true)
        y.append(y_t)
    y = np.array(y).flatten()

    # Initialize Particle Filter and PIMH
    N_x = 100
    bpf = BootstrapParticleFilter(model, N_x, systematic_resampling)

    proposal_params = {
        "mode": "independent"
    }

    kwargs_prior = {
        "K": theta.K,
    }

    N_theta = 100
    smc2 = SMC2(bpf, N_theta, kwargs_prior=kwargs_prior, proposal_params=proposal_params)

    # Make test directory to store HDF5 output
    smc2_test_dir = Path(__file__).parent / "smc2_test_output"
    smc2_test_dir.mkdir(exist_ok=True)

    smc2.run(y, output_dir=smc2_test_dir)

    assert os.path.exists(os.path.join(smc2_test_dir, "state_history.h5"))
    assert os.path.exists(os.path.join(smc2_test_dir, "theta_history.h5"))

    with h5py.File(os.path.join(smc2_test_dir, "state_history.h5"), "r") as h5f:
        assert "x_particles" in h5f
        assert "trajectories" in h5f
        assert "x_particles_pred" in h5f

    with h5py.File(os.path.join(smc2_test_dir, "theta_history.h5"), "r") as h5f:
        assert "theta" in h5f
        assert "logweights" in h5f
        assert "ess" in h5f
        assert "resampled_times" in h5f

    # Clean up test directory
    for file in smc2_test_dir.iterdir():
        file.unlink()
    smc2_test_dir.rmdir()

def test_smc2_lgm():
    rng = np.random.default_rng(42)

    # Define model parameters
    theta = LGModelParams(a=0.9, b=1.0, sigma_x=0.5, sigma_y=0.2)
    model = LGModel(rng)

    # Generate synthetic data
    T = 10
    state_true = model.sample_initial_state(theta, size=1)
    y = []
    for t in range(T):
        state_true = model.sample_next_state(theta, state_true)
        y_t = model.sample_observation(theta, state_true)
        y.append(y_t)
    y = np.array(y).flatten()

    # Initialize Particle Filter and PIMH
    N_x = 100
    bpf = BootstrapParticleFilter(model, N_x, systematic_resampling)

    proposal_params = {
        "mode": "independent"
    }

    N_theta = 100
    smc2 = SMC2(bpf, N_theta, proposal_params=proposal_params)

    # Make test directory to store HDF5 output
    smc2_test_dir = Path(__file__).parent / "smc2_test_output"
    smc2_test_dir.mkdir(exist_ok=True)

    smc2.run(y, output_dir=smc2_test_dir)

    assert os.path.exists(os.path.join(smc2_test_dir, "state_history.h5"))
    assert os.path.exists(os.path.join(smc2_test_dir, "theta_history.h5"))

    with h5py.File(os.path.join(smc2_test_dir, "state_history.h5"), "r") as h5f:
        assert "x_particles" in h5f
        assert "trajectories" in h5f
        assert "x_particles_pred" in h5f

    with h5py.File(os.path.join(smc2_test_dir, "theta_history.h5"), "r") as h5f:
        assert "theta" in h5f
        assert "logweights" in h5f
        assert "ess" in h5f
        assert "resampled_times" in h5f

    # Clean up test directory
    for file in smc2_test_dir.iterdir():
        file.unlink()
    smc2_test_dir.rmdir()

def _lgm_setup(N_x=50):
    from src.filters.smc2.smc2 import ThetaParticle
    rng = np.random.default_rng(0)
    model = LGModel(rng)
    theta = LGModelParams(a=0.9, b=1.0, sigma_x=0.5, sigma_y=0.2)
    x0 = model.sample_initial_state(theta, size=N_x)
    particle = ThetaParticle(theta, x0, theta_logweight=0.0, loglik=0.0)
    return model, theta, particle


def test_update_theta_particle_uses_independent_rng_streams():
    """Worker processes receive pickled models with identical RNG states; every update must use its own stream."""
    from src.filters.smc2.smc2 import _update_theta_particle
    model, _, particle = _lgm_setup()

    _, x_a = _update_theta_particle((particle.copy(), 0.3, model, 50, 1))
    _, x_b = _update_theta_particle((particle.copy(), 0.3, model, 50, 2))
    _, x_c = _update_theta_particle((particle.copy(), 0.3, model, 50, 1))

    assert not np.allclose(x_a.to_numpy(), x_b.to_numpy())    # different seeds -> different propagation noise
    assert np.allclose(x_a.to_numpy(), x_c.to_numpy())        # same seed -> reproducible


def test_update_theta_particle_accumulates_loglik():
    """The stored likelihood estimate accumulates the increments and is not reset together with the theta weight."""
    from src.filters.smc2.smc2 import _update_theta_particle
    model, _, particle = _lgm_setup()
    particle.theta_logweight = 0.0
    particle.loglik = -5.0

    updated, _ = _update_theta_particle((particle, 0.3, model, 50, 1))
    increment = updated.theta_logweight
    assert np.isfinite(increment)
    assert np.isclose(updated.loglik, -5.0 + increment)


def test_rejuvenate_uses_stored_loglik():
    """The PMMH move must use the stored estimate of the current state. With a huge stored estimate, no proposal is accepted."""
    from src.filters.smc2.smc2 import _rejuvenate_particle
    model, theta, particle = _lgm_setup()
    bpf = BootstrapParticleFilter(model, 50, systematic_resampling)

    prior = model.prior_type()
    proposal = model.proposal_type({"mode": "independent"})
    z = theta.to_unconstrained()
    proposal.update_params({"mean": z, "covariance": 0.01 * np.eye(len(z))})

    y_history = np.array([0.3, -0.1, 0.5])
    particle.loglik = 1e10
    for seed in range(10):
        new_particle, diagnostics = _rejuvenate_particle((particle, y_history, bpf, prior, proposal, seed))
        assert new_particle is particle
        assert diagnostics[-1] is False
        assert diagnostics[2] == 1e10      # loglik_current is the stored value


def test_smc2_trajectory_logweights():
    rng = np.random.default_rng(1)
    theta = LGModelParams(a=0.9, b=1.0, sigma_x=0.5, sigma_y=0.2)
    model = LGModel(rng)
    state = model.sample_initial_state(theta, size=1)
    y = []
    for _ in range(10):
        state = model.sample_next_state(theta, state)
        y.append(model.sample_observation(theta, state))
    y = np.array(y).flatten()

    bpf = BootstrapParticleFilter(model, 50, systematic_resampling)
    smc2 = SMC2(bpf, 40, gamma=0.5, R=2, proposal_params={"mode": "independent"})

    out = Path(__file__).parent / "smc2_test_output_weights"
    out.mkdir(exist_ok=True)
    try:
        smc2.run(y, output_dir=out, save_factor=2)
        with h5py.File(out / "state_history.h5", "r") as h5f:
            logw = h5f["trajectory_logweights"][:]
            assert logw.shape == (40,)
            assert np.all(np.isfinite(logw))
            assert np.isclose(np.sum(np.exp(logw)), 1.0)
            assert h5f["x_particles_pred"].shape == (11, 100, 1)
            assert h5f["trajectories"].shape == (40, 11, 2, 1)
        with h5py.File(out / "theta_history.h5", "r") as h5f:
            n_resampled = len(h5f["resampled_times"][:])
            rates = h5f["acceptance_rate"][:]
            assert len(rates) == 2 * n_resampled
            assert np.all((rates >= 0) & (rates <= 1))
    finally:
        for file in out.iterdir():
            file.unlink()
        out.rmdir()
