# copy from SLIPS codebase
# Markov Chain Monte Carlo algorithms

import torch
from torch.distributions import Normal
import math


def heuristics_step_size(stepsize, mean_acceptance, target_acceptance=0.75, factor=1.03, tol=0.01):
    """Heuristic for adaptative step size"""
    if mean_acceptance - target_acceptance > tol:
        return stepsize * factor
    if target_acceptance - mean_acceptance > tol:
        return stepsize / factor
    return stepsize.clamp(max=1.0)


def log_prob_normal_diag(x, mean, std, sum_dims=-1):
    """
    Compute log probability of x under Normal(mean, std) manually.

    Args:
        x: Tensor of shape (..., D)
        mean: same shape as x
        std: same shape as x or broadcastable
        sum_dims: dimension(s) to sum over; default -1 (last dim)

    Returns:
        log_prob: Tensor of shape (...) with dimensions in sum_dims reduced
    """
    var = std ** 2
    log_scale = torch.log(std)
    log_prob = -0.5 * ((x - mean) ** 2 / var + 2 * log_scale + math.log(2 * math.pi))
    return log_prob.sum(dim=sum_dims)


def mala_mcmc(
        x0,
        step_size,
        log_prob_and_grad,
        n_steps,
        adaptive_step_size=True,
        target_acceptance=0.75,
        verbose=False):
    """Perform multiple steps of the MALA algorithm

        X_{k+1} = X_k + steps_size * score(X_k) + sqrt(2 * step_size) * Z_k

    Args:
        x0 (torch.Tensor of shape (batch_size, *data_shape)): Initial sample
        step_size (float): Step size for Langevin
        score (function): Gradient of the log-likelihood of the target distribution
        n_steps (int): Number of steps of the algorithm
        target_acceptance (float): Default is 0.75

    Returns:
        x torch.Tensor

    """
    
    x = x0
    log_prob_x, grad_x = log_prob_and_grad(x)

    proposal_variance = 2.0 * step_size
    proposal_std = torch.sqrt(proposal_variance)

    acc_mean = 0

    for i in range(n_steps):
        # Sample the proposal
        proposal_mean = x + step_size * grad_x
        x_prop = proposal_mean + proposal_std * torch.randn_like(x)
        # Compute log-densities at the proposal
        log_prob_x_prop, grad_x_prop = log_prob_and_grad(x_prop)
        
        # Compute the MH ratio
        with torch.no_grad():
            joint_prop = log_prob_x_prop - log_prob_normal_diag(x_prop, proposal_mean, proposal_std, sum_dims=-1)
            joint_orig = log_prob_x - log_prob_normal_diag(x, x_prop+step_size*grad_x_prop, proposal_std, sum_dims=-1)
            
        # Acceptance step
        log_acc = joint_prop - joint_orig
        mask = torch.log(torch.rand_like(log_prob_x_prop, device=x.device)) < log_acc
        with torch.no_grad():
            x[mask] = x_prop[mask]
            log_prob_x[mask] = log_prob_x_prop[mask]
            grad_x[mask] = grad_x_prop[mask]
        # Update the step size
        acc_mean += mask.float().mean().item() / n_steps
        if adaptive_step_size:
            step_size = heuristics_step_size(step_size,
                                            torch.minimum(torch.ones_like(log_acc), torch.exp(log_acc)).mean(), target_acceptance=target_acceptance)
    if verbose:
        print(f"MALA acceptance rate: {acc_mean:.4f}, step size: {step_size:.4f}")
    return x, step_size



def mala_mcmc_for_ais(
        x,
        step_size,
        init_log_prob_and_grad,
        target_log_prob_and_grad,
        init_log_prob_x,
        init_grad_x,
        target_log_prob_x,
        target_grad_x,
        beta_k,
        n_steps,
        adaptive_step_size=True,
        target_acceptance=0.75,
        verbose=False):
    """Perform multiple steps of the MALA algorithm

        X_{k+1} = X_k + steps_size * score(X_k) + sqrt(2 * step_size) * Z_k

    Args:
        x (torch.Tensor of shape (batch_size, *data_shape)): Initial sample
        step_size (float): Step size for Langevin
        score (function): Gradient of the log-likelihood of the target distribution
        n_steps (int): Number of steps of the algorithm
        target_acceptance (float): Default is 0.75

    Returns:
        x torch.Tensor

    """
    
    if init_log_prob_x is None or init_grad_x is None:
        init_log_prob_x, init_grad_x = init_log_prob_and_grad(x)
    if target_log_prob_x is None or target_grad_x is None:
        target_log_prob_x, target_grad_x = target_log_prob_and_grad(x)
    log_prob_x = (1. - beta_k) * init_log_prob_x + beta_k * target_log_prob_x
    grad_x = (1. - beta_k) * init_grad_x + beta_k * target_grad_x

    proposal_variance = 2.0 * step_size
    proposal_std = torch.sqrt(proposal_variance)

    acc_mean = 0

    for i in range(n_steps):
        # Sample the proposal
        proposal_mean = x + step_size * grad_x
        x_prop = proposal_mean + proposal_std * torch.randn_like(x)
        # Compute log-densities at the proposal
        init_log_prob_prop, init_grad_prop = init_log_prob_and_grad(x_prop)
        target_log_prob_prop, target_grad_prop = target_log_prob_and_grad(x_prop)
        log_prob_x_prop = (1. - beta_k) * init_log_prob_prop + beta_k * target_log_prob_prop
        grad_x_prop = (1. - beta_k) * init_grad_prop + beta_k * target_grad_prop

        # Compute the MH ratio
        with torch.no_grad():
            joint_prop = log_prob_x_prop - log_prob_normal_diag(x_prop, proposal_mean, proposal_std, sum_dims=-1)
            joint_orig = log_prob_x - log_prob_normal_diag(x, x_prop+step_size*grad_x_prop, proposal_std, sum_dims=-1)
            
        # Acceptance step
        log_acc = joint_prop - joint_orig
        mask = torch.log(torch.rand_like(log_prob_x_prop, device=x.device)) < log_acc
        with torch.no_grad():
            x[mask] = x_prop[mask]
            log_prob_x[mask] = log_prob_x_prop[mask]
            grad_x[mask] = grad_x_prop[mask]

            init_log_prob_x[mask] = init_log_prob_prop[mask]
            init_grad_x[mask] = init_grad_prop[mask]
            target_log_prob_x[mask] = target_log_prob_prop[mask]
            target_grad_x[mask] = target_grad_prop[mask]
        # Update the step size
        acc_mean += mask.float().mean().item() / n_steps
        if adaptive_step_size:
            step_size = heuristics_step_size(step_size,
                                            torch.minimum(torch.ones_like(log_acc), torch.exp(log_acc)).mean(), target_acceptance=target_acceptance)
    
    if verbose:
        print(f"MALA acceptance rate: {acc_mean:.4f}, step size: {step_size:.4f}")
    return x, step_size, init_log_prob_x, init_grad_x, target_log_prob_x, target_grad_x



def ula_mcmc(x, step_size, score, n_steps):
    for i in range(n_steps):
        grad_x = score(x)
        x += step_size * grad_x + torch.sqrt(2. * step_size) * torch.randn_like(x)
    return x



# TODO: run tsmc with continual AIS; but re-start at every iteration -- so it should the same with our previous result