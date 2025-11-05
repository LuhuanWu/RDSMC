"""
AIS run script - simplified version without callbacks.
Replaces sampling_ais.py with a cleaner structure.
"""
import torch
from torch.distributions import Normal
import numpy as np
import random
import matplotlib.pyplot as plt
import wandb
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
import time
import os

from posterior_sampler.smc import smc_algorithm
from posterior_sampler.continual_ais import get_log_prob_and_grad_fn
from rdsmc.resample import resampling_function
from callbacks import log_metrics


@hydra.main(
    version_base="1.3", config_path="configs", config_name="sampling_ais.yaml"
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

    target = instantiate(cfg.target)
    dim = target.dimensionality

    true_samples = getattr(target, "val_data", None)

    if true_samples is not None:
        true_samples = true_samples.to(device)
        print("true_samples shape: ", true_samples.shape)

    # Generate experiment name
    target_name_str = target.name
    if target.name == "gmm":
        target_name_str += f"d{dim}"
    
    if cfg.ais.use_target_scale:
        initscale = "TARGET"
    else:
        initscale = cfg.ais.proposal_scale
    
    exp_name = f"{target_name_str}_ais_initscale{initscale}_T{cfg.ais.n_annealing_steps}_m{cfg.ais.n_mcmc_steps_per_transition}_ess{cfg.ais.ess_threshold}_seed{cfg.exp_seed}"

    print("Experiment name: ", exp_name)

    # Initialize wandb if enabled
    if cfg.wandb.use:
        wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            config=OmegaConf.to_container(cfg),
            name=exp_name,
            reinit=True,
        )

    # Start timing
    start_time = time.time()
    
    # Set up proposal distribution
    proposal_mean = torch.zeros((batch_size, dim), device=device)
    
    if cfg.ais.use_target_scale:
        if target.name == 'gmm':
            print(f"Using target scale for {target.name}")
            mean_dist_norm = torch.linalg.norm(target.mean[0] - target.mean[1])
            R = 0.9 * mean_dist_norm.item()
            tau = target.var[0, 0].sqrt().item()
            sigma = torch.sqrt(target.target_dist.variance.mean())
            print(f"R: {R:.4f}, tau: {tau:.4f}, sigma: {sigma:.4f}")
            proposal_scale = sigma * torch.ones_like(proposal_mean)
        else:
            raise NotImplementedError(f"Not implemented for {target.name}")
    else:
        proposal_scale = cfg.ais.proposal_scale * torch.ones_like(proposal_mean)
    
    proposal_samples = (
        proposal_mean
        + proposal_scale * torch.randn((batch_size, dim), device=device)
    )
    
    def proposal_log_prob(x0):
        # x0.shape (bsz, dim)
        _logprobs = Normal(proposal_mean, proposal_scale).log_prob(x0).sum(-1)  # (bsz, )
        return _logprobs
    
    # Set up target and proposal log prob functions
    target_log_prob = target.log_prob
    target_log_prob_and_grad = get_log_prob_and_grad_fn(target_log_prob)
    proposal_log_prob_and_grad = get_log_prob_and_grad_fn(proposal_log_prob)
    
    # Set up annealing schedule
    step_size = torch.tensor(cfg.ais.step_size, dtype=torch.float32).to(proposal_samples.device)
    betas = torch.linspace(0.0, 1.0, cfg.ais.n_annealing_steps + 1).to(proposal_samples.device)
    
    # Run SMC algorithm
    x, log_weights, log_Z_estimate, step_size = smc_algorithm(
        proposal_samples,
        target_log_prob,
        target_log_prob_and_grad,
        proposal_log_prob_and_grad,
        betas,
        cfg.ais.n_mcmc_steps_per_transition,
        init_step_size=step_size,
        adaptive_step_size=cfg.ais.adaptive_step_size,
        log_weights_init=None,
        ess_threshold=cfg.ais.ess_threshold,
        verbose=False,
        wandb_use=cfg.wandb.use,
    )
    
    end_time = time.time()
    run_time = end_time - start_time
    
    print(f"Total time taken: {run_time:.2f} seconds")
    print("log_Z_estimate: ", log_Z_estimate.item())
    
    # Normalize weights
    log_weights_max = torch.max(log_weights, dim=0, keepdim=True).values
    log_weights_normalized = log_weights - log_weights_max
    weights = torch.exp(log_weights_normalized)
    
    # Compute normalized ESS
    normalized_ess = 1.0 / torch.sum(weights**2) / weights.shape[0]
    
    # Prepare log_dict for metrics and plots
    wandb_log_dict = {}
    
    # Add basic metrics
    wandb_log_dict.update({
        "final_metrics/log_Z_estimate": log_Z_estimate.item(),
        "final_metrics/run_time": run_time,
        "final_metrics/normalized_ess": normalized_ess.item(),
    })
    
    # Add log_Z_bias if target has log_Z
    if hasattr(target, "log_Z"):
        true_log_Z = target.log_Z
        log_Z_bias = abs(log_Z_estimate.item() - true_log_Z)
        wandb_log_dict.update({
            "final_metrics/log_Z_bias": log_Z_bias,
        })
    
    # Compute metrics using log_metrics function
    log_metrics(
        target,
        x,
        log_Z_estimate=log_Z_estimate.item(),
        weights=weights,
        final_iter=True,
        metric_dict=wandb_log_dict,
    )
    
    # Generate plots if wandb is enabled
    if cfg.wandb.use:
        x_t = x
        weight_t = weights
        
        if true_samples is not None:
            xt_true_np = true_samples.cpu().numpy()
        else:
            xt_true_np = None
        
        # Plot histograms
        max_dim_to_plot = min(3, dim)
        for _dim in range(max_dim_to_plot):
            fig = plt.figure()
            
            if xt_true_np is not None:
                plt.hist(
                    xt_true_np[:, _dim],
                    bins=100,
                    density=True,
                    histtype="step",
                    linewidth=2,
                    alpha=0.5,
                    label="True",
                )
            
            plt.hist(
                x_t.cpu().numpy()[:, _dim],
                bins=100,
                density=True,
                histtype="step",
                linewidth=2,
                alpha=0.5,
                label="AIS unweighted",
            )
            plt.hist(
                x_t.cpu().numpy()[:, _dim],
                bins=100,
                density=True,
                histtype="step",
                linewidth=2,
                alpha=0.5,
                label="AIS",
                weights=weight_t.cpu().numpy(),
            )
            plt.legend()
            plt.title(f"Marginal Histogram of xt (dim {_dim})")
            wandb_log_dict[f"trace/xt_histogram_dim{_dim}"] = wandb.Image(fig)
            plt.close()
        
        # Plot scatter plots (first two dimensions)
        if dim >= 2:
            fig = plt.figure()
            
            if xt_true_np is not None:
                plt.scatter(xt_true_np[:, 0], xt_true_np[:, 1], label="True", alpha=0.5)
            
            plt.scatter(
                x_t.cpu().numpy()[:, 0],
                x_t.cpu().numpy()[:, 1],
                label="AIS unweighted",
                alpha=0.5,
            )
            plt.legend()
            plt.title(f"True vs AIS unweighted (first 2 dim)")
            wandb_log_dict["trace/xt_scatter"] = wandb.Image(fig)
            plt.close()
            
            # Resampled scatter
            resample_fn_dummy = resampling_function(
                resample_strategy='systematic', ess_threshold=None, verbose=False
            )
            _resample_indices, _is_resampled = resample_fn_dummy(log_weights_normalized)
            if _is_resampled:
                x_t_resampled = x_t[_resample_indices]
                fig = plt.figure()
                
                if xt_true_np is not None:
                    plt.scatter(xt_true_np[:, 0], xt_true_np[:, 1], label="True", alpha=0.5)
                
                plt.scatter(
                    x_t_resampled.cpu().numpy()[:, 0],
                    x_t_resampled.cpu().numpy()[:, 1],
                    label="AIS",
                    alpha=0.5,
                )
                plt.legend()
                plt.title(f"True vs AIS (first 2 dim)")
                wandb_log_dict["trace/xt_scatter_resampled"] = wandb.Image(fig)
                plt.close()
        
        # Plot weight histogram
        fig = plt.figure()
        plt.hist(
            weight_t.cpu().numpy(),
            bins=100,
            density=True,
            histtype="step",
            linewidth=2,
        )
        plt.title(f"Histogram of Importance Weights")
        wandb_log_dict["trace/weight_histogram"] = wandb.Image(fig)
        plt.close()
    
    # Log to wandb if enabled
    if cfg.wandb.use and wandb_log_dict:
        wandb.log(wandb_log_dict, step=0)
    
    # Print final metrics
    print("\nFinal Metrics:")
    for key, value in sorted(wandb_log_dict.items()):
        if key.startswith("final_metrics/"):
            key_short = key[len("final_metrics/"):]
            print(f"  {key_short:<40} {value:.4f}")
    
    # Save samples if requested
    if cfg.save_samples:
        from datetime import datetime
        timestring = datetime.now().strftime("%Y%m%d_%H%M")
        output_dir = f"./outputs/{exp_name}_{timestring}"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        test_data = target.sample(x.shape[:-1])
        save_dict = {
            "test_data": test_data.detach().cpu(),
            "samples": x.detach().cpu(),
            "weights": weights.detach().cpu(),
        }
        torch.save(save_dict, os.path.join(output_dir, f"samples.pt"))
        OmegaConf.save(cfg, os.path.join(output_dir, f"config.yaml"))
    
    # Finalize wandb
    if cfg.wandb.use:
        wandb.finish()

    return {
        'samples': x,
        'log_Z_estimate': log_Z_estimate.item(),
        'weights': weights,
        'run_time': run_time,
        'log_weights': log_weights,
    }


if __name__ == "__main__":
    main()
