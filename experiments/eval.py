# codes for compute_random_proj_cdf and compute_sliced_ks are borrowed from SLIPS codebase
# https://github.com/h2o64/slips/blob/master/slips/metrics/ks.py


import torch
import math
import ot as pot
from functools import partial
import numpy as np


def compute_random_proj_cdf(samples, random_projs, n_bins, min_x=None, max_x=None, weights=None, return_min_max=False):
    """Compute the CDF of randomly 1D-projected samples

    Args:
            samples (torch.Tensor of shape (batch_size, dim)): Samples to project
            random_projs (torch.Tensor of shape (n_random_projections, dim)): Random 1D projections
            n_bins (int): Number of bins for histogram computations
            min_x, max_x (float): Ranges for histogram computation (default is None)
            weights (torch.Tensor of shape (batch_size,)): Weights for histogram computation (default is None)
            return_min_max (bool): Whether to return the ranges of histogram computations

    Returns
            random_proj_cdf (torch.Tensor of shape (n_random_projections, n_bins)): CDF of the projected samples
    """

    samples_random_proj = torch.matmul(samples, random_projs[..., None])[..., 0]
    if min_x is None and max_x is None:
        min_x, max_x = samples_random_proj.min(dim=-1).values, samples_random_proj.max(dim=-1).values
    random_proj_hist = torch.zeros((random_projs.shape[0], n_bins))
    for i in range(random_projs.shape[0]):
        random_proj_hist[i] = torch.histogram(samples_random_proj[i], bins=n_bins,
                                              range=(float(min_x[i]), float(max_x[i])), weight=weights).hist
    random_proj_hist /= random_proj_hist.sum(dim=-1)[..., None]
    random_proj_cdf = random_proj_hist.cumsum(dim=-1)
    if return_min_max:
        return random_proj_cdf, min_x, max_x
    else:
        return random_proj_cdf


def compute_sliced_ks(samples1, samples2, weights=None, n_random_projections=128, n_bins=256):
    """Compute the sliced Kolmogorov-Smirnov distance

    Args:
            samples1 (torch.Tensor (batch_size, dim)): Samples from the first distribution
            samples2 (torch.Tensor (batch_size, dim)): Samples from the second distribution
            weights (torch.Tensor of shape (batch_size,)): Reweithing of the samples from the second distribution
                    (default is None)
            n_random_projections (int): Number of random projections (default is 128)
            n_bins (int): Number of bins in the histogram computation (default is 256)

    Returns:
            ks (float): Approximation of the sliced KS distance
    """

    # Move to CPU
    samples1, samples2 = samples1.cpu(), samples2.cpu()
    if weights is not None:
        weights = weights.cpu()
    # Define the random projections
    random_projs = torch.randn((n_random_projections, samples1.shape[-1]))
    random_projs /= torch.linalg.norm(random_projs, axis=-1)[..., None]
    # Compute the CDFs
    samples1_random_proj_cdf, min_x, max_x = compute_random_proj_cdf(samples1, random_projs,
                                                                     n_bins=n_bins, return_min_max=True)
    samples2_random_proj_cdf = compute_random_proj_cdf(samples2, random_projs,
                                                       min_x=min_x, max_x=max_x, weights=weights, n_bins=n_bins)
    # Approximate the KS distance
    return torch.max(torch.abs(samples1_random_proj_cdf - samples2_random_proj_cdf), dim=-1).values.mean()



def compute_sliced_wasserstein_fast(samples1, samples2, centering=True, weights=None):
    """Compute the sliced Wasserstein distance with Gaussian approximation
    See [1] Kimia Nadjahi, Alain Durmus, Pierre Jacob, Roland Badeau, & Umut Simsekli (2021).
    Fast Approximation of the Sliced-Wasserstein Distance Using Concentration of Random Projections.
    In Advances in Neural Information Processing Systems.

    Args:
        samples1 (torch.Tensor of shape (batch_size, dim)): Samples from the first distribution
        samples2 (torch.Tensor of shape (batch_size, dim)): Samples from the second distribution
        n_random_projections (int): Number of random projections to use (default is 4096)
        centering (bool): Whether to center the distributions
        weights (torch.Tensor of shape (batch_size,)): Optional reweighting of samples2

    Return:
        dist (float): The approximated sliced Wasserstein distance
    """

    dim = samples1.shape[-1]
    if centering:
        samples1 = samples1 - samples1.mean(dim=0)
        if weights is not None:
            samples2 = samples2 - (weights.unsqueeze(-1) * samples2).mean(dim=0)
        else:
            samples2 = samples2- samples2.mean(dim=0)
    # Approximate SW
    m2_Xc = torch.mean(torch.linalg.norm(samples1, dim=1) ** 2) / dim
    if weights is not None:
        m2_Yc = torch.mean(weights * torch.linalg.norm(samples2, dim=1) ** 2) / dim
    else:
        m2_Yc = torch.mean(torch.linalg.norm(samples2, dim=1) ** 2) / dim
    sw = torch.abs(torch.sqrt(m2_Xc) - torch.sqrt(m2_Yc))
    return sw.detach().cpu().item()


def compute_wasserstein(samples0, samples1, method=None, reg=0.05, power=2, weights=None):
    """Compute the Wasserstein (1 or 2) distance (wrt Euclidean cost) between a source and a target
    distributions.

    Stolen from https://github.com/atong01/conditional-flow-matching/blob/main/torchcfm/optimal_transport.py#L214

    Args:
        samples0 (torch.Tensor of shape (bs, *dim): Represents the source minibatch
        samples1 (torch.Tensor of shape (bs, *dim): Represents the source minibatch
        method (str): Use exact Wasserstein or an entropic regularization (default is None)
        reg (float): Entropic regularization coefficients (default is 0.05)
        power (int): Power of the Wasserstein distance (1 or 2) (default is 2)
        weights (torch.Tensor of shape (batch_size,)): Optional reweighting of samples1

    Returns
        ret (float): Wasserstein distance
    """

    assert power == 1 or power == 2
    # ot_fn should take (a, b, M) as arguments where a, b are marginals and
    # M is a cost matrix
    if method == "exact" or method is None:
        ot_fn = pot.emd2
    elif method == "sinkhorn":
        ot_fn = partial(pot.sinkhorn2, reg=reg)
    else:
        raise ValueError(f"Unknown method: {method}")

    a = pot.unif(samples0.shape[0])
    if weights is not None:
        b = weights.cpu().numpy()
    else:
        b = pot.unif(samples1.shape[0])
    if samples0.dim() > 2:
        samples0 = samples0.reshape(samples0.shape[0], -1)
    if samples1.dim() > 2:
        samples1 = samples1.reshape(samples1.shape[0], -1)
    M = torch.cdist(samples0, samples1)
    if power == 2:
        M = M**2
    ret = ot_fn(a, b, M.detach().cpu().numpy(), numItermax=int(1e7))
    if power == 2:
        ret = math.sqrt(ret)
    return ret


def compute_tvd_and_ksd(samples, true_samples, bins=256, min_=None, max_=None, weights=None):
    """
    Compute the total variation distance between model samples and validation samples
    """
    assert len(samples.shape) == 1, f"Samples should be 1D tensors, but got {samples.shape}"
    assert len(true_samples.shape) == 1, f"True samples should be 1D tensors, but got {true_samples.shape}"
    
    # Ensure tensors are on the CPU and convert to NumPy
    samples = samples.cpu().numpy() if isinstance(samples, torch.Tensor) else samples
    true_samples = true_samples.cpu().numpy() if isinstance(true_samples, torch.Tensor) else true_samples

    if min_ is None:
        min_ = min(samples.min(), true_samples.min())
    if max_ is None:
        max_ = max(samples.max(), true_samples.max())
    
    hist1, bins = np.histogram(samples, bins=bins, range=(min_, max_), weights=weights.cpu().numpy() if weights is not None else None)
    hist2, _ = np.histogram(true_samples, bins=bins, range=(min_, max_))

    # Normalize histograms to get probability distributions
    hist1 = hist1 / np.sum(hist1)
    hist2 = hist2 / np.sum(hist2)
    
    # Calculate the Total Variation distance
    tv_distance = 0.5 * np.sum(np.abs(hist1 - hist2))
    
    cdf1 = np.cumsum(hist1)
    cdf2 = np.cumsum(hist2)
    ks_distance = np.max(np.abs(cdf1 - cdf2))
    
    return tv_distance, ks_distance


def assign_cluster(gmm, samples):
    
    log_probs = gmm.component_distribution.log_prob(samples.unsqueeze(1))  # shape (N, K)

    # Add log mixture weights (broadcasted)
    log_weights = torch.log(gmm.mixture_distribution.probs)  # shape (K,)
    log_weighted_probs = log_probs + log_weights  # shape (N, K)

    # Take the argmax across components
    assignments = torch.argmax(log_weighted_probs, dim=1)  # shape (N,)
    return assignments


def compute_mode_weight_errors_gmm(gmm, samples, weights=None):
    assignments = assign_cluster(gmm, samples)
    mask = (assignments == 0)
    if weights is not None:
        mode_weight = float(((weights * mask.float()).sum() / weights.sum()).cpu())
    else:
        mode_weight = float(mask.float().mean().cpu())

    target_ratio = gmm.weights[0] / (gmm.weights.sum())
    mode_weight_error = abs(mode_weight - target_ratio).detach().cpu().item()
    return mode_weight_error, mode_weight
