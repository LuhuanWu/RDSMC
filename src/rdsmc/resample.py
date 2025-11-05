# utilities for resampling, borrowed from https://github.com/blt2114/twisted_diffusion_sampler/blob/main/smc_utils/smc_utils.py

import torch

def compute_ess(w, dim=0):
    ess = (w.sum(dim=dim))**2 / torch.sum(w**2, dim=dim)
    return ess

def compute_ess_from_log_w(log_w, dim=0):
    return compute_ess(normalize_weights(log_w, dim=dim), dim=dim)

def normalize_weights(log_weights, dim=0):
    return torch.exp(normalize_log_weights(log_weights, dim=dim))

def normalize_log_weights(log_weights, dim):
    log_weights = log_weights - log_weights.max(dim=dim, keepdims=True)[0]
    log_weights = log_weights - torch.logsumexp(log_weights, dim=dim, keepdims=True)
    return log_weights


import numpy as np
from numba import jit
from numpy import random


@jit(nopython=True) 
def inverse_cdf(su, W):
    """Inverse CDF algorithm for a finite distribution.
        Parameters
        ----------
        su: (M,) ndarray
            M sorted uniform variates (i.e. M ordered points in [0,1]).
        W: (N,) ndarray
            a vector of N normalized weights (>=0 and sum to one)
        Returns
        -------
        A: (M,) ndarray
            a vector of M indices in range 0, ..., N-1
    """
    j = 0
    s = W[0]
    M = su.shape[0]
    A = np.empty(M, dtype=np.int64)
    for n in range(M):
        while su[n] > s:
            if j == M-1:
                break  # avoiding numerical issue 
            j += 1
            s += W[j]
        A[n] = j
    return A

def uniform_spacings(N):
    """Generate ordered uniform variates in O(N) time.
    Parameters
    ----------
    N: int (>0)
        the expected number of uniform variates
    Returns
    -------
    (N,) float ndarray
        the N ordered variates (ascending order)
    Note
    ----
    This is equivalent to::
        from numpy import random
        u = sort(random.rand(N))
    but the line above has complexity O(N*log(N)), whereas the algorithm
    used here has complexity O(N).
    """
    z = np.cumsum(-np.log(random.rand(N + 1)))
    return z[:-1] / z[-1]


def multinomial(W, M):
    """Multinomial resampling.
    Popular resampling scheme, which amounts to sample N independently from
    the multinomial distribution that generates n with probability W^n.
    This resampling scheme is *not* recommended for various reasons; basically
    schemes like stratified / systematic / SSP tends to introduce less noise,
    and may be faster too (in particular systematic).
    """
    return inverse_cdf(uniform_spacings(M), W)


def stratified(W, M):
    """Stratified resampling.
    """
    su = (random.rand(M) + np.arange(M)) / M
    return inverse_cdf(su, W)


def systematic(W, M):
    """Systematic resampling.
    """
    su = (random.rand(1) + np.arange(M)) / M
    return inverse_cdf(su, W)


def residual(W, M):
    """Residual resampling.
    """
    N = W.shape[0]
    A = np.empty(M, dtype=np.int64)
    MW = M * W
    intpart = np.floor(MW).astype(np.int64)
    sip = np.sum(intpart)
    res = MW - intpart
    sres = M - sip
    A[:sip] = np.arange(N).repeat(intpart)
    # each particle n is repeated intpart[n] times
    if sres > 0:
        A[sip:] = multinomial(res / sres, M=sres)
    return A



Resample_dict = dict(systematic=systematic,
                     stratified=stratified,
                     residual=residual,
                     multinomial=multinomial)


def resample(weights, strategy='systematic'):
    P, B = weights.shape
    resample_indices = torch.empty(P, B, dtype=torch.int64)

    resample_fn = Resample_dict[strategy]
    for b in range(B):
        resample_indices_b = resample_fn(weights[:,b].cpu().numpy(), P)
        resample_indices[:,b] = torch.from_numpy(resample_indices_b) #.to(normalize_weights.device)
    return resample_indices


def resample_b(weights_b, strategy='systematic'):
    P, = weights_b.shape

    resample_fn = Resample_dict[strategy]
    resample_indices_b = torch.from_numpy(resample_fn(weights_b.cpu().numpy(), P))
    return resample_indices_b

def resampling_function(resample_strategy="systematic", ess_threshold=None, verbose=False):
    """resampling_function returns a resampling function that may be used in
    smc_FK
    """
    resample_fn = Resample_dict[resample_strategy]

    def resample(log_w):
        normalized_weights = normalize_weights(log_w, dim=-1)
        P = log_w.shape[0]
        ess = compute_ess(normalized_weights, dim=0)
        if  ess_threshold is None or ess < P*ess_threshold:
            if verbose: print("resample")
            resample_indices = torch.from_numpy(resample_fn(W=np.array(normalized_weights.cpu()), M=P))
            #log_w = 0*log_w
            is_resampled = True 
        else:
            resample_indices = torch.arange(P)
            is_resampled = False 
        return resample_indices, is_resampled

    return resample


def safe_importance_sampler(log_weights):
    # log_weights: (n_is, batch_size)
    assert len(log_weights.shape) == 2, log_weights.shape
    
    # check if there is positive infs in log_wegiths
    has_pos_inf = torch.isinf(log_weights) & (log_weights > 0)
    if has_pos_inf.any():
        raise ValueError("log_weights contains positive infs.")
    
    # Mask out NaNs
    valid_mask = ~torch.isnan(log_weights)  # shape (n_is, batch_size) 
    # Mask out -inf   
    has_neg_inf = torch.isinf(log_weights) & (log_weights < 0)
    valid_mask = valid_mask & ~has_neg_inf  # shape (n_is, batch_size)
        
    valid_mask_sum = valid_mask.sum(dim=0)  # shape (batch_size,)
    if (valid_mask_sum == 0).any():
        raise ValueError("All log_weights are NaN or -infs for some batch elements.")


    # Set NaNs to -inf to safely use logsumexp (won't contribute)
    safe_log_weights = log_weights.clone()
    safe_log_weights[~valid_mask] = float('-inf')

    logZ = torch.logsumexp(safe_log_weights, dim=0)  # (batch_size,)
    normalized_weights = torch.exp(safe_log_weights - logZ)  # shape (n_is, batch_size)
    logZ -= torch.log(valid_mask.sum(dim=0).clamp(min=1))  # (batch_size,)
    normalized_weights[~valid_mask] = 0.0
    
    assert not torch.any(torch.isnan(normalized_weights)), "normalized_weights contains NaNs."
    assert not torch.any(torch.isnan(logZ)), "logZ contains NaNs."
    return normalized_weights, logZ



def systematic_resample_batch_first(x, log_w, ess_threshold=1):
    """
    Systematic resampling over the n_is (particle) dimension.
    
    Args:
        x: Tensor of shape (bsz, n_is, dim)
        log_w: Tensor of shape (bsz, n_is) — unnormalized or normalized log-weights
        ess_threshold: float in [0, 1]. Only resample if ESS < ess_threshold * n_is. If 0, resample, if 1, never resample.

    Returns:
        x_resampled: Tensor of shape (bsz, n_is, dim)
    """
    
    bsz, n_is, dim = x.shape
    device = x.device
    assert log_w.shape == (bsz, n_is), f"log_w shape mismatch: {log_w.shape} != {(bsz, n_is)}"

    # Normalize weights (log domain)
    log_w = log_w - torch.logsumexp(log_w, dim=1, keepdim=True)
    w = log_w.exp()  # shape: (bsz, n_is)

    ess = 1.0 / torch.sum(w**2, dim=1)  # (bsz,)
    resample_mask = ess < (ess_threshold * n_is)  # (bsz,)

    if resample_mask.any():
        # Compute CDF
        cdf = torch.cumsum(w, dim=1)  # shape: (bsz, n_is)
        cdf[:, -1] = 1.0 # NOTE: ensure sum to 1.0

        # Generate systematic positions
        u0 = torch.rand(bsz, device=device) / n_is  # shape: (bsz,)
        positions = u0.unsqueeze(1) + torch.arange(n_is, device=device).unsqueeze(0) / n_is  # shape: (bsz, n_is)

        # Find indices using searchsorted
        indices = torch.searchsorted(cdf, positions, right=True).clamp(max=n_is-1)  # shape: (bsz, n_is)

        # Expand indices for gather
        idx = indices.unsqueeze(-1).expand(-1, -1, dim)  # shape: (bsz, n_is, dim)

        # Resample
        x_resampled = torch.gather(x, dim=1, index=idx)

        if not resample_mask.all():
            resample_mask_exp = resample_mask.view(bsz, 1, 1)  # (bsz,1,1)
            x_resampled = torch.where(resample_mask_exp, x_resampled, x)
    else:
        x_resampled = x
    return x_resampled, resample_mask


def is_resample_one(_is_proposal_samples, _is_log_weights):
    """
    _is_proposal_samples: (n_is, bsz, dim)
    _is_log_weights:     (n_is, bsz)   -- unnormalized log-weights OK
    returns:             (bsz, dim)    -- 1 resampled draw per batch
    """
    n_is, bsz, dim = _is_proposal_samples.shape
    assert _is_log_weights.shape == (n_is, bsz)

    # Gumbel(0,1)
    u = torch.rand_like(_is_log_weights).clamp_min(1e-12)
    g = -torch.log(-torch.log(u))

    # Argmax over n_is for each batch element
    idx = (_is_log_weights + g).argmax(dim=0)         # (bsz,)

    # Advanced indexing: pick [idx[b], b, :]
    out = _is_proposal_samples[idx, torch.arange(bsz)]  # (bsz, dim)
    return out



if __name__ == "__main__":

    if False:
        #bsz, n_is, dim = 1024, 100, 16
        #x = torch.randn(bsz, n_is, dim).cuda()
        #log_w = torch.randn(bsz, n_is).cuda()

        #x_resampled = systematic_resample_batch_first(x, log_w)

        x_vals = [1, 2, 3, 4, 5]
        weights = [0.1, 0.3, 0.2, 0.3, 0.1]  # Must sum to 1
        n_is = len(weights)

        bsz = 1024
        dim = 1

        x = torch.tensor(x_vals).unsqueeze(-1).unsqueeze(0).expand(bsz, n_is, dim).float().cuda()
        w = torch.tensor(weights)
        log_w = torch.log(w)
        
        #print("log_w", log_w.squeeze().cpu().numpy())
        log_w = log_w.unsqueeze(0).expand(bsz, n_is).float().cuda()

        x_resampled = systematic_resample_batch_first(x, log_w)
        

        import numpy as np
        np.set_printoptions(precision=4, suppress=True)
        print("Simulation mean", x_resampled.mean(dim=0).squeeze().cpu().numpy())


        def expected_sys_resample_means_analytic(x_vals, weights, n_is):
            """
            Compute expected value per slot in systematic resampling analytically.

            Args:
                x_vals: array of shape (K,) -- values of particles (e.g. [1,2,3])
                weights: array of shape (K,) -- normalized weights (e.g. [0.1,0.3,0.6])
                n_is: number of systematic resample slots (e.g. 3)

            Returns:
                mean_per_slot: array of shape (n_is,)
            """
            K = len(x_vals)
            x_vals = np.asarray(x_vals)
            weights = np.asarray(weights)
            cdf = np.cumsum(weights)
            cdf = np.concatenate([[0.], cdf])  # C_0 = 0, C_1...C_K

            means = np.zeros(n_is)

            for i in range(n_is):
                slot_start = i / n_is
                slot_end = (i + 1) / n_is
                denom = slot_end - slot_start  # should be 1/n_is

                expected = 0.
                for k in range(K):
                    bin_start = cdf[k]
                    bin_end = cdf[k+1]

                    # overlap of [slot_start, slot_end] and [bin_start, bin_end]
                    a = max(slot_start, bin_start)
                    b = min(slot_end, bin_end)
                    if b > a:
                        overlap = b - a
                        expected += (overlap / denom) * x_vals[k]

                means[i] = expected

            return means


        means = expected_sys_resample_means_analytic(x_vals, weights, n_is)
        print("Expected resampled means per slot:", means)


    # Test is_resample_one
    n_is, bsz, dim = 1024, 16, 4
    x = torch.randn(n_is, bsz, dim).cuda()
    log_w = torch.randn(n_is, bsz).cuda()

    x_resampled = is_resample_one(x, log_w)
    print("x_resampled", x_resampled.shape)  # (bsz, dim)