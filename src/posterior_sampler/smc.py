import torch
import math
import wandb


from posterior_sampler.mcmc import mala_mcmc_for_ais
from rdsmc.resample import resampling_function



def stable_log_weights(lp1, lp0, *, both_invalid_as=-torch.inf):
    """
    Compute log w = lp1 - lp0 robustly
    both_invalid_as: value to use when both log-probs are non-finite (default: -inf kills the particle).
    """

    # Ensure same dtype/device
    lp0 = lp0.to(dtype=lp1.dtype, device=lp1.device)

    # Finite masks
    f1 = torch.isfinite(lp1)
    f0 = torch.isfinite(lp0)

    # Replace non-finite with -inf (zero density) BEFORE subtraction
    ninf = torch.full_like(lp1, -torch.inf)
    lp1_safe = torch.where(f1, lp1, ninf)
    lp0_safe = torch.where(f0, lp0, ninf)

    # Subtract in log-space
    lw = lp1_safe - lp0_safe

    # Handle undefined forms: both non-finite (typically -inf - -inf)
    both_bad = (~f1) & (~f0)
    if torch.any(both_bad):
        lw = torch.where(both_bad, torch.full_like(lw, both_invalid_as), lw)

    # Also handle inf - inf (rare but possible if either +inf occurs)
    #bad = torch.isnan(lw) | torch.isposinf(lw) | torch.isneginf(lw)
    # Keep -inf and finite; only fix NaNs (inf - inf). Convert NaN to both_invalid_as.
    lw = torch.where(torch.isnan(lw), torch.full_like(lw, both_invalid_as), lw)

    return lw



# adapted from SLIPS codebase
def smc_algorithm(proposal_samples,
                  target_log_prob, 
                  target_log_prob_and_grad, 
                  init_log_prob_and_grad,
                  betas, 
                  n_mcmc_steps,
                  init_step_size=torch.tensor(1e-2), 
                  adaptive_step_size=True,
                  log_weights_init=None,
                  ess_threshold=None, verbose=False,
                  wandb_use=False):
    """
    Sequential Monte Carlo algorithm for sampling from a target distribution.

    Perform SMC along the n_particles direction
    Args:
        proposal_samples: Initial samples to start the SMC algorithm. 
            Shape should be (batch_size, n_particles, data_dim).
        target_log_prob: Function to compute the log probability of the target distribution.
        target_log_prob_and_grad: Function to compute the log probability and its gradient for the target distribution.
        init_log_prob_and_grad: Function to compute the log probability and its gradient for the initial distribution.
        betas: A tensor of betas for the annealing schedule.
        n_mcmc_steps: Number of MCMC steps to perform at each temperature.
        init_step_size: Initial step size for MCMC.
        log_weights_init: Initial log weights, if any.
        ess_threshold: Threshold for effective sample size (ESS) resampling.
        verbose: If True, print additional information during execution.
        
    Returns:
        x: Final samples after SMC.
        log_weights: Log weights of the samples.
        log_Z_estimate: Estimate"""
    
    init_step_size = init_step_size.to(proposal_samples.device)

    if ess_threshold is None:
        ess_threshold = 1
    else:
        assert ess_threshold >= 0 and ess_threshold <= 1, f"SMC ESS threshold should be between 0 and 1, but got {ess_threshold}"

    if len(proposal_samples.shape) == 3:
        batch_size, n_particles, data_dim = proposal_samples.shape
    elif len(proposal_samples.shape) == 2:
        n_particles, data_dim = proposal_samples.shape
        batch_size = None
        resample_fn = resampling_function(resample_strategy='systematic', ess_threshold=ess_threshold, verbose=False)
    else:
        raise ValueError(f"Invalid proposal_samples shape: {proposal_samples.shape}")
    log_n_particles = math.log(n_particles)
    
    assert betas[0] == 0 and betas[-1] == 1, "The first beta should be 0 and the last one should be 1"
    assert len(betas) > 1, "The betas should be a vector of length > 1"

    # Sample the initial distirbution
    x = proposal_samples
    # Make the initial step size
    step_size = init_step_size
    # Browse all the temperatures

    k=0
    target_log_prob_x, target_grad_x = target_log_prob_and_grad(x)
    init_log_prob_x, init_grad_x = init_log_prob_and_grad(x)
    log_weights = (betas[k+1] - betas[k]) * stable_log_weights(target_log_prob_x, init_log_prob_x)

    # check if x has any nan
    if torch.isnan(x).any():
        print(f"SMC step {0}, x has {torch.isnan(x).sum().item()} nan values")
        raise ValueError(f"SMC step {0}, x has nan")
    if torch.isnan(log_weights).any():
        print(f"SMC step {0}, log_weights has {torch.isnan(log_weights).sum().item()} nan values")

        if torch.isnan(init_log_prob_x).any():
            print(f"SMC step {0}, f0 has {torch.isnan(init_log_prob_x).sum().item()} nan values")

        if torch.isnan(target_log_prob_x).any():
            print(f"SMC step {0}, f1 has {torch.isnan(target_log_prob_x).sum().item()} nan values")

        raise ValueError(f"SMC step {0}, log_weights has nan")

    assert not log_weights.requires_grad, f"AIS inner step 0, log_weights should not require grad"

    if log_weights_init is not None:
        assert log_weights_init.shape == log_weights.shape, \
        f"Log weights init shape mismatch: {log_weights_init.shape} != {log_weights_normalized.shape}"
        log_weights = log_weights + log_weights_init
    
    _logsumexp = torch.logsumexp(log_weights, dim=-1)

    log_Z_estimate = _logsumexp - log_n_particles
    
    log_weights_normalized = log_weights - _logsumexp.unsqueeze(dim=-1)
    weights_normalized = torch.exp(log_weights_normalized)
    ess = 1. / torch.sum(weights_normalized ** 2, dim=-1)
    ess_normalized = ess / n_particles

    K = betas.shape[0]
    if K == 2:
        return x, log_weights_normalized, log_Z_estimate, step_size

    r = range(1, K-1)
    for k in r:
        # vk -> vk+1
        # vk ranges from v1 to v_{K-2}
        # vk+1 ranges from v2 to v_{K-1}

        # resmaple ancestors if necessary
        if ess_threshold == 0:
            is_resampled = False
        else:
            if batch_size is None:
                resample_indices, is_resampled = resample_fn(log_weights)
                x = x[resample_indices]
                init_log_prob_x = init_log_prob_x[resample_indices]
                init_grad_x = init_grad_x[resample_indices]
                target_log_prob_x = target_log_prob_x[resample_indices]
                target_grad_x = target_grad_x[resample_indices]
            else:
                raise NotImplementedError("Batch SMC resampling not implemented yet")        
        
        x, step_size, init_log_prob_x, init_grad_x, target_log_prob_x, target_grad_x \
            = mala_mcmc_for_ais(x, step_size, 
                                init_log_prob_and_grad, target_log_prob_and_grad,
                                init_log_prob_x, init_grad_x,
                                target_log_prob_x, target_grad_x,
                                betas[k], 
                                n_mcmc_steps, adaptive_step_size=adaptive_step_size, target_acceptance=0.75)

        log_weights = (betas[k+1] - betas[k]) * stable_log_weights(target_log_prob_x, init_log_prob_x)

        if torch.isnan(x).any():
            print(f"SMC step {k}, x has {torch.isnan(x).sum().item()} nan values")
            raise ValueError(f"SMC step {k}, x has nan")
        if torch.isnan(log_weights).any():
            print(f"SMC step {k}, log_weights has {torch.isnan(log_weights).sum().item()} nan values")

            if torch.isnan(init_log_prob_x).any():
                print(f"SMC step {k}, init_log_prob_x has {torch.isnan(init_log_prob_x).sum().item()} nan values")
            if torch.isnan(target_log_prob_x).any():
                print(f"SMC step {k}, target_log_prob_x has {torch.isnan(target_log_prob_x).sum().item()} nan values")

            raise ValueError(f"SMC step {k}, log_weights has nan")  
        
        if not is_resampled:
            log_weights = log_weights + log_weights_normalized + log_n_particles
            
        _logsumexp = torch.logsumexp(log_weights, dim=-1)
        log_Z_estimate = log_Z_estimate + _logsumexp - math.log(n_particles)

        log_weights_normalized = log_weights - _logsumexp.unsqueeze(dim=-1)
        weights_normalized = torch.exp(log_weights_normalized)
        ess = 1. / torch.sum(weights_normalized ** 2, dim=-1) # (bsz,) or None
        ess_normalized = ess / n_particles

        if wandb_use:
            wandb_log_dict = {
                f"ais/step_size": step_size.mean().item(),
                f"ais/log_Z_estimate": log_Z_estimate.mean().item(),
                f"ais/ess_normalized": ess_normalized.mean().item(),
            }
            wandb.log(wandb_log_dict)
        if verbose:
            print(f"SMC step {k}, log_Z_estimate: {log_Z_estimate.mean().item():.4f}, "
                  f"ess_normalized: {ess_normalized.mean().item():.4f}, step_size: {step_size.mean().item():.4f}")

    return x, log_weights, log_Z_estimate, step_size

