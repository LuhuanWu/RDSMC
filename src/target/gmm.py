import torch
from torch.distributions import MixtureSameFamily, Categorical, Normal, Independent
from torch.nn import functional as F
import numpy as np
from omegaconf import ListConfig


def get_local_seed(seed, device=None):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


class GMM:
    def __init__(
        self,
        dimensionality=None,
        n_mixes=None,
        mean=None,
        var=None,
        weights=None,
        loc_scaling=1.0,
        log_var_scaling=1.0,
        seed=0,
        device=None,
        is_molecule=False,
        val_seed=None,
        val_data_size=4096,
    ):
        """
        Initialize a Gaussian Mixture Model (GMM).
        
        Args:
            dimensionality (int): Dimensionality of the GMM. If mean is given, it will be inferred from the mean.
            n_mixes (int): Number of mixture components. If mean is given, it will be inferred from the mean.
            mean (torch.Tensor, optional): Mean of the GMM components of shape (*batch_shape, K, D). If None, will be generated.
            var (torch.Tensor, optional): Variance of the GMM components of shape (*batch_shape, K, D). If None, will be generated.
            weights (torch.Tensor, optional): Weights for the mixture components of shape (*batch_shape, K). If None, uniform weights will be used.
            loc_scaling (float): Scaling factor for the location of the means, used if mean is not provided.
            log_var_scaling (float): Scaling factor for the log variance, used if var is not provided.
            seed (int, optional): Used for generating mean if mean is not provided. Defaults to 0.
            device (torch.device, optional): Device to run the model on. Defaults to 'cuda' if available, otherwise 'cpu'.
            is_molecule (bool): Whether the GMM is for molecular data. Not supported in this implementation.
        """
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        assert not is_molecule, "is_molecule is not supported in this GMM implementation"
        self.is_molecule = is_molecule
        
        # Initialize the mixture component means and variances
        if mean is None:
            assert dimensionality is not None, "dimensionality must be specified if mean is not provided"
            assert n_mixes is not None, "n_mixes must be specified if mean is not provided"

            _g = get_local_seed(seed, device='cpu')
            _u = torch.rand(n_mixes, dimensionality, generator=_g, dtype=torch.float32)
            mean = (_u - 0.5) * 2 * loc_scaling

            self.dimensionality = dimensionality
            self.n_mixes = n_mixes
            self.batch_shape = torch.Size()
        else:
            self.dimensionality = mean.shape[-1]
            self.n_mixes = mean.shape[-2]
            self.batch_shape = mean.shape[:-2]

        if var is None:
            log_var = torch.ones((self.n_mixes, self.dimensionality)) * log_var_scaling
            std = F.softplus(log_var)
        else:
            assert var.shape == mean.shape, f"Variance shape must match mean shape, \
                but got variance.shape = {var.shape} and mean.shape = {mean.shape}"
            std = torch.sqrt(var)
        
        if weights is None:
            weights = torch.ones(*self.batch_shape, self.n_mixes) / n_mixes
        else:
            if isinstance(weights, ListConfig):
                weights = torch.tensor(list(weights))
            elif isinstance(weights, (list, np.ndarray)):
                weights = torch.tensor(weights)
            else:
                assert isinstance(weights, torch.Tensor), "weights must be a tensor or convertible to a tensor"
            assert weights.shape == (*self.batch_shape, self.n_mixes), \
                f"weights.shape: {weights.shape}, expected shape: {(*self.batch_shape, self.n_mixes)}"

        self.mixture_distribution = Categorical(probs=weights)  # shape (..., K)
        self.component_distribution = Independent(Normal(mean, std), 1)  # event_shape = (D,)

        self.target_dist = MixtureSameFamily(
            mixture_distribution=self.mixture_distribution,
            component_distribution=self.component_distribution
        )
        
        self.name = 'gmm'

        # setup val data
        if val_seed is not None:
            torch.manual_seed(val_seed)
            self.val_data = self.sample((val_data_size, )).to(self.device)
            self.test_data = self.sample((val_data_size, )).to(self.device)

        #set approximate target scale
        if self.n_mixes == 2:
            # currently implemented only for 2 components
            mean_dist_norm = torch.linalg.norm(self.mean[0]-self.mean[1])
            w_max = self.weights.max()
            R = w_max * mean_dist_norm
            tau = self.var[0,0].sqrt()
            self.scale_approx = torch.sqrt(R**2 + tau**2)

        self.to(self.device)

    @property
    def log_Z(self):
        return 0.0

    def sample(self, sample_shape=torch.Size(), **kwargs):
        """Sample from the GMM."""
        return self.target_dist.sample(sample_shape, **kwargs).to(self.device)

    def log_prob(self, value, **kwargs):
        """Compute the log probability of a value under the GMM."""
        return self.target_dist.log_prob(value.to(self.device))
    
    def sample_and_log_prob(self, sample_shape=torch.Size(), **kwargs):
        samples = self.sample(sample_shape, **kwargs)
        log_prob = self.log_prob(samples, **kwargs)
        return samples, log_prob
    
    def to(self, device):
        """Move the model and all internal distributions to the specified device."""
        self.device = device
        
        # Move weights
        weights = self.mixture_distribution.probs.to(device)
        self.mixture_distribution = Categorical(probs=weights)

        # Move means and stds
        means = self.component_distribution.base_dist.loc.to(device)
        stds = self.component_distribution.base_dist.scale.to(device)

        # Rebuild component distribution
        component_dist = Independent(Normal(means, stds), 1)
        self.component_distribution = component_dist

        # Rebuild GMM
        self.target_dist = MixtureSameFamily(
            mixture_distribution=self.mixture_distribution,
            component_distribution=self.component_distribution
        )
        
        return self 

    @property
    def mean(self):
        """Per-dimensional mean of the GMM components: shape (*batch_shape, K, D)."""
        return self.component_distribution.base_dist.loc.to(self.device)

    @property
    def var(self):
        """Per-dimensional variance of the GMM components: shape (*batch_shape, K, D)."""
        scale = self.component_distribution.base_dist.scale
        return scale.pow(2).to(self.device)

    @property
    def std(self):
        """Per-dimensional standard deviation of the GMM components: shape (*batch_shape, K, D)."""
        return self.component_distribution.base_dist.scale.to(self.device)

    @property
    def weights(self):
        """Mixture weights of shape (*batch_shape, K)."""
        return self.mixture_distribution.probs.to(self.device)

    def score(self, x):        
        # Note that in this class the covariance matrix in each component is factorized across dimensions
        # score_x = 1./p(x) * \sum_c w_c p_c(x) \nabla_x log p_c(x)
        
        component_score = - (x.unsqueeze(-2) - self.mean) / self.var # (*batch_shape, C, D)
        log_prob_component = torch.sum(-0.5 * (x.unsqueeze(-2) - self.mean)**2 / self.var - 0.5 * torch.log(2*np.pi*self.var), dim=-1) # (*batch_shape, C)
        
        log_weighted = torch.log(self.weights) + log_prob_component # (*batch_shape, C)
        log_Z = torch.logsumexp(log_weighted, dim=-1, keepdim=True) # (*batch_shape, 1)
        log_responsibilities = log_weighted - log_Z # (*batch_shape, C)
        responsibilities = torch.exp(log_responsibilities) # (*batch_shape, C)

        score = torch.sum(responsibilities.unsqueeze(-1) * component_score, dim=-2)  # (*batch_shape, D)
        
        return score
    
    def pxt(self, alpha_t, sigma_t):
        """
        Return the GMM object for distribution p(xt) = \int p(xt \mid x0) p(x0) dx0
        where p(xt | x0) = N(alpha_t * x0, sigma_t^2 * I) and p(x0) is the current GMM.
        p(xt) = \sum_k w_k N(xt| alpha_t * mu_k, sigma_t^2 + alpha_t^2 * var_k)
        """

        # compute mean, var, weights of p(xt)
        mean_xt = alpha_t.unsqueeze(-1) * self.mean  # (*batch_shape, K, D)
        var_xt = alpha_t.unsqueeze(-1).pow(2) * self.var + sigma_t.unsqueeze(-1).pow(2)  # (*batch_shape, K, D)
        weights_xt = self.weights  # (*batch_shape, K)

        # Create a new GMM for p(xt)
        gmm_xt = GMM(mean=mean_xt, var=var_xt, weights=weights_xt, device=self.device)
        
        return gmm_xt
    

    def px0_given_xt(self, alpha_t, sigma_t, xt):
        """
        Compute posterior p(x0|xt) analytically under:
            p(x0) = mixture of Gaussians with K components
            p(xt | x0) = N(alpha_t * x0, sigma_t^2 * I)

        Args:
            xt: (B, D)        - observed noisy samples
            alpha_t: (B,)    - signal scaling
            sigma_t: (B,)    - noise scaling

        Returns:
            posterior weights: (B, K)
            posterior_mean: (B, K, D)
            posterior_var: (B, K, D)
        """
        posterior_weights, posterior_mean, posterior_var = get_posterior_x0_given_xt(xt, self.mean, self.std, self.weights, alpha_t, sigma_t)
        posterior_gmm = GMM(mean=posterior_mean, var=posterior_var, weights=posterior_weights, device=self.device)
        return posterior_gmm

    

def gmm_log_prob(x, weights, mean, var):
    """
    Evaluate log-probability of x under a diagonal-covariance GMM.

    Args:
        x: Tensor of shape (*batch_shape, D)
        weights: Tensor of shape (*batch_shape, K)
        mean: Tensor of shape (*batch_shape, K, D)
        var: Tensor of shape (*batch_shape, K, D)

    Returns:
        log_prob: Tensor of shape (*batch_shape,)
    """
    D = x.shape[-1]
    K = weights.shape[-1]

    # Expand x to match component shape
    x = x.unsqueeze(-2)  # shape (*batch_shape, 1, D)

    # Compute per-component log N(x | mean, var)
    log_norm = -0.5 * (
        ((x - mean) ** 2) / var + var.log() + torch.log(torch.tensor(2 * torch.pi))
    )  # shape (*batch_shape, K, D)

    log_component_prob = log_norm.sum(dim=-1)  # shape (*batch_shape, K)

    # Add log-weights
    log_weights = weights.log()  # (*batch_shape, K)
    weighted_log_prob = log_weights + log_component_prob  # (*batch_shape, K)

    # Log-sum-exp over components
    log_prob = torch.logsumexp(weighted_log_prob, dim=-1)  # (*batch_shape,)

    return log_prob


def sample_gmm(weights, mean, var, sampling_batch_shape=torch.Size()):
    """
    Sample from a diagonal Gaussian Mixture Model (GMM).

    Args:
        weights: Tensor of shape (*batch_shape, K)
        mean: Tensor of shape (*batch_shape, K, D)
        var: Tensor of shape (*batch_shape, K, D)
        sampling_batch_shape: tuple of ints, e.g. (N,) or (N, M)

    Returns:
        samples: Tensor of shape (*sampling_batch_shape, *batch_shape, D)
    """
    *batch_shape, K, D = mean.shape

    # 1. Sample component indices from Categorical over components
    cat = torch.distributions.Categorical(probs=weights)
    comp_idx = cat.sample(sampling_batch_shape)  # shape: (*sampling_batch_shape, *batch_shape)

    # 2. Prepare mean and var for gathering: insert sampling dims
    # mean_exp shape: (1,...,1, *batch_shape, K, D)
    expand_ndim = len(sampling_batch_shape)
    mean_exp = mean[(None,) * expand_ndim]
    var_exp = var[(None,) * expand_ndim]

    # 3. Gather component means and variances using comp_idx
    idx = comp_idx.unsqueeze(-1).unsqueeze(-2).expand(*sampling_batch_shape, *batch_shape, 1, D)
    mean_sel = torch.gather(mean_exp, dim=-2, index=idx).squeeze(-2)
    var_sel = torch.gather(var_exp, dim=-2, index=idx).squeeze(-2)

    # 4. Sample from selected Normal(mean_sel, var_sel)
    eps = torch.randn_like(mean_sel)
    samples = mean_sel + eps * torch.sqrt(var_sel)

    return samples  # shape: (*sampling_batch_shape, *batch_shape, D)



def get_posterior_x0_given_xt(xt, mus, sigmas, pi, alpha_t, sigma_t, return_log_weights=False):
    """
    Compute posterior p(x0|xt) analytically under:
        p(x0) = mixture of Gaussians with K components
        p(xt | x0) = N(alpha_t * x0, sigma_t^2 * I)

    Args:
        xt: (B, D)        - observed noisy samples
        mus: (K, D)       - GMM component means
        sigmas: (K, D)    - GMM component std (diagonal cov)
        pi: (K,)          - GMM mixture weights (must sum to 1)
        alpha_t: (B,) or ()   - signal scaling
        sigma_t: (B,) or ()   - noise scaling

    Returns:
        posterior weights: (B, K)
        posterior_mean: (B, K, D)
        posterior_var: (B, K, D)
    """
    B, D = xt.shape
    K = mus.shape[0]
    assert mus.shape == (K, D), f"mus must have shape ({K, D}), but got {mus.shape}"
    assert sigmas.shape == (K, D), f"sigmas must have shape ({K, D}), but got {sigmas.shape}"
    assert pi.shape == (K,), f"pi must have shape ({K},), but got {pi.shape}"

    xt = xt.unsqueeze(1)  # (B, 1, D)
    mus = mus.unsqueeze(0)  # (1, K, D)
    sigmas = sigmas.unsqueeze(0)  # (1, K, D)

    # Compute component-wise posterior covariance
    if sigma_t.shape == (B,):
        sigma_t = sigma_t.unsqueeze(1).unsqueeze(1)  # (B, 1, 1)
    else:
        assert sigma_t.ndim == 0, f"sigma_t must be a scalar or have shape ({B},), but got {sigma_t.shape}"
        sigma_t = sigma_t.view(1, 1, 1).expand(B, 1, 1)  # (B, 1, 1)

    if alpha_t.shape == (B,):
        alpha_t = alpha_t.unsqueeze(1).unsqueeze(-1)  # (B, 1, 1)
    else:
        assert alpha_t.ndim == 0, f"alpha_t must be a scalar or have shape ({B},), but got {alpha_t.shape}"
        alpha_t = alpha_t.view(1, 1, 1).expand(B, 1, 1)  # (B, 1, 1)

    posterior_var = 1. / (alpha_t**2 / sigma_t**2 + 1. / sigmas**2)  # (B, K, D)

    posterior_mean = posterior_var * (alpha_t * xt / sigma_t**2 + mus / sigmas**2)  # (B, K, D)

    # Compute unnormalized log probs for each component
    log_probs = Normal(loc=mus, scale=torch.sqrt(sigmas**2 + sigma_t**2/alpha_t**2)).log_prob(xt/alpha_t).sum(-1)  # (B, K)
    log_probs -= torch.log(alpha_t.squeeze(-1) + 1e-10)
    log_probs += torch.log(pi + 1e-10)  # mixture weights

    if return_log_weights:
        log_weights = log_probs - torch.logsumexp(log_probs, dim=-1, keepdim=True)  # (B, K)
        return log_weights, posterior_mean, posterior_var
    
    # Normalize to get posterior responsibilities
    weights = torch.softmax(log_probs, dim=-1)  # (B, K)
    return weights, posterior_mean, posterior_var


def posterior_mean_x0_given_xt(xt, mus, sigmas, pi, alpha_t, sigma_t):
    """
    Compute E[x0 | xt] analytically under:
        p(x0) = mixture of Gaussians with K components
        p(xt | x0) = N(alpha_t * x0, sigma_t^2 * I)

    Args:
        xt: (B, D)        - observed noisy samples
        mus: (K, D)       - GMM component means
        sigmas: (K, D)    - GMM component std (diagonal cov)
        pi: (K,)          - GMM mixture weights (must sum to 1)
        alpha_t: (B,)    - signal scaling
        sigma_t: (B,)    - noise scaling

    Returns:
        E[x0 | xt]: (B, D)
    """
    weights, posterior_mean, _ = get_posterior_x0_given_xt(xt, mus, sigmas, pi, alpha_t, sigma_t)

    # Weighted average of posterior means
    x0_posterior_mean = (weights.unsqueeze(-1) * posterior_mean).sum(dim=1)  # (B, D)
    return x0_posterior_mean





if __name__ == "__main__":
    # Example usage

    #  Construct a batch of 3 Gaussian Mixture Models in 2D each 
    #  consisting of 5 random weighted bivariate normal distributions
    
    torch.manual_seed(0)  # For reproducibility
    probs = torch.rand(3,5)
    # normalize the probabilities
    probs = probs / probs.sum(dim=-1, keepdim=True)

    mean = torch.randn(3,5,2)  # 3 GMMs, each with 5 components in 2D
    std = torch.rand(3,5,2)  # Standard deviation for each component

    mix = Categorical(probs)
    comp = Independent(Normal(mean, std), 1)
    gmm = MixtureSameFamily(mix, comp)

    samples = gmm.sample((10,))  # Sample 10 points from each GMM

    gmm_logprobs = gmm.log_prob(samples)
    gmm_logprobs2 = gmm_log_prob(samples, weights=probs, mean=mean, var=std**2)

    mygmm = GMM(mean=mean, var=std**2, weights=probs, device='cpu')
    gmm_logprobs3 = mygmm.log_prob(samples)

    assert torch.allclose(gmm_logprobs, gmm_logprobs2), "Log probabilities do not match!"

    assert torch.allclose(gmm_logprobs, gmm_logprobs3), "Log probabilities do not match with GMM class!"