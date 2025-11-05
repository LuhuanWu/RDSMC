"""
New run script using RDSMCSampler with callback-based architecture.
Replaces sampling_rdsmc.py with a cleaner callback-based approach.
"""
import torch
import numpy as np
import random
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from rdsmc.rdsmc_sampler import RDSMCSampler

from callbacks import (
    WandbCallback,
    PlottingCallback,
    MetricsCallback,
    PrintCallback,
    SaveSamplesCallback,
)


@hydra.main(
    version_base="1.3", config_path="configs", config_name="sampling_rdsmc.yaml"
)
def main(cfg: DictConfig):
    # Set all random seeds FIRST, before any object instantiation
    # This ensures reproducibility across all random number generators
    torch.manual_seed(cfg.exp_seed)
    np.random.seed(cfg.exp_seed)
    random.seed(cfg.exp_seed)  # Python's random module (used in resample.py)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.exp_seed)
        # Set deterministic CUDA operations (may be slower but more reproducible)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device: ", device)

    # Get terminal-specified parameters (or use defaults)
    batch_size = cfg.sampling.batch_size

    noiser = instantiate(cfg.noiser)
    target = instantiate(cfg.target)
    dim = target.dimensionality

    true_samples = getattr(target, "val_data", None)

    if true_samples is not None:
        true_samples = true_samples.to(device)

    # Generate time steps
    if cfg.sampling.schedule == "uniform":
        time_steps = torch.linspace(
            cfg.sampling.tmax,
            cfg.sampling.tmin,
            steps=cfg.sampling.n_timesteps,
            dtype=torch.float32,
        ).to(device)
    else:
        raise ValueError(f"Unknown sampling schedule: {cfg.sampling.schedule}")

    # Generate experiment name
    target_name_str = target.name
    if target.name == "gmm":
        target_name_str += f"d{dim}"
    
    exp_name = f"{target_name_str}_{cfg.score_approx.score_estimator}_n{cfg.score_approx.ais.n_is}_m{cfg.score_approx.ais.n_annealing_steps}_l{cfg.score_approx.ais.n_mcmc_steps_per_transition}_ess{cfg.sampling.smc.ess_threshold}_twisting{cfg.sampling.smc.start_twisting_t}_seed{cfg.exp_seed}"

    print("Experiment name: ", exp_name)

    # Create callbacks
    callbacks = []
    
    if cfg.wandb.use:
        callbacks.append(WandbCallback(cfg, exp_name))
    
    # Plotting callback - only add if plotting is explicitly requested
    callbacks.append(
        PlottingCallback(cfg, target, noiser, true_samples, device)
    )
    
    # Metrics callback - add if we need metrics (log_every is set)
    callbacks.append(
        MetricsCallback(cfg, target, noiser, true_samples, device)
    )
    
    callbacks.append(PrintCallback(cfg, len(time_steps)))
    
    if cfg.save_samples:
        callbacks.append(SaveSamplesCallback(cfg, target, exp_name))

    # Create sampler
    sampler = RDSMCSampler(
        noiser=noiser,
        target=target,
        device=device,
        batch_size=batch_size,
        time_steps=time_steps,
        cfg=cfg,
        callbacks=callbacks,
    )

    # Run sampling
    results = sampler.sample()

    return results


if __name__ == "__main__":
    main()

