import torch
import numpy as np

from posterior_sampler.smc import smc_algorithm
from rdsmc.resample import systematic_resample_batch_first


def make_truncated_logprob(target_logprob, lower_bound, upper_bound, *, inclusive=True, event_ndims=1):
    """
    Returns target_logprob(x) - truncated_energy(x), where truncated_energy is 0 inside the box
    and +inf outside. Works for vector events (last `event_ndims` dims form the event).
    """
    def f(x):
        lb = torch.as_tensor(lower_bound, device=x.device, dtype=x.dtype)
        ub = torch.as_tensor(upper_bound, device=x.device, dtype=x.dtype)

        # Choose inclusive or strict bounds
        if inclusive:
            oob = (x < lb) | (x > ub)
        else:
            oob = (x <= lb) | (x >= ub)

        # Reduce over event dims to get a per-sample truncated energy
        if event_ndims > 0:
            reduce_dims = tuple(range(x.ndim - event_ndims, x.ndim))
            oob_any = oob.any(dim=reduce_dims)        # shape: batch shape
        else:
            oob_any = oob                              # scalar event

        truncated_energy = torch.where(oob_any, torch.tensor(torch.inf, device=x.device, dtype=x.dtype),
                                                 torch.tensor(0.0,     device=x.device, dtype=x.dtype))
        return target_logprob(x) - truncated_energy
    return f




def get_log_prob_and_grad_fn(log_prob_fn):
    def log_prob_and_grad(_x):
        if _x.grad is not None:
            raise ValueError("Input tensor should not have gradients.")
        if not _x.is_leaf:
            raise ValueError("Input tensor should be a leaf tensor.")
        
        with torch.enable_grad():
            _x.requires_grad = True
            log_prob = log_prob_fn(_x)
            grad = torch.autograd.grad(log_prob.sum(), _x)[0]
        _x.requires_grad = False
        return log_prob.detach(), grad
    
    return log_prob_and_grad


class ContinualAIS:
    def __init__(self, batch_size, n_is, dim, adaptive_step_size, step_size, cont_ess_threshold=0.3, 
                 upper_bound=None, lower_bound=None):
        self.batch_size = batch_size
        self.n_is = n_is
        self.dim = dim

        self.is_initialized = False

        self.adaptive_step_size = adaptive_step_size
        self.step_size = torch.tensor(step_size, dtype=torch.float32)

        self.cont_ess_threshold = cont_ess_threshold

        if upper_bound is not None and lower_bound is not None:
            assert upper_bound > lower_bound, f"upper_bound {upper_bound} should be greater than lower_bound {lower_bound}"
            self.upper_bound = torch.tensor(upper_bound, dtype=torch.float32)
            self.lower_bound = torch.tensor(lower_bound, dtype=torch.float32)
        else:
            self.upper_bound = None
            self.lower_bound = None

    def run_initial_ais(
        self,
        target_log_prob,
        proposal_samples,
        proposal_log_prob,
        n_annealing_steps,
        n_mcmc_steps_per_transition,
        ess_threshold=0,
        verbose=False,
    ):
        """
        Run AIS targeting target t (should be the last one, e.g., T)

        # ESS threshold = 0 corresponds to AIS, no resampling
        # ESS threshold > 0 corresponds to SMC, resampling is performed if ESS < ess_threshold * n_particles
        # ESS threshold = 1 means always resampling in SMC
        """

        assert proposal_samples.shape == (self.batch_size, self.n_is, self.dim), \
            f"Proposal samples shape mismatch: {proposal_samples.shape} != ({self.batch_size}, {self.n_is}, {self.dim})"

        if self.upper_bound is not None and self.lower_bound is not None:
            target_log_prob = make_truncated_logprob(target_log_prob, self.lower_bound, self.upper_bound)
        target_log_prob_and_grad = get_log_prob_and_grad_fn(target_log_prob)
        proposal_log_prob_and_grad = get_log_prob_and_grad_fn(proposal_log_prob)

        betas = torch.linspace(0.0, 1.0, n_annealing_steps+1).to(proposal_samples.device)

        assert not proposal_samples.requires_grad, "AIS step 0, before SMC, proposal_samples requires_grad!"
        x, log_weights, log_Z_estimate, step_size = smc_algorithm(
            proposal_samples,
            target_log_prob,
            target_log_prob_and_grad,
            proposal_log_prob_and_grad,
            betas,
            n_mcmc_steps_per_transition,
            init_step_size=self.step_size.to(proposal_samples.device),
            adaptive_step_size=self.adaptive_step_size,
            log_weights_init=None,
            ess_threshold=ess_threshold,
            verbose=verbose,
        )
        self.is_initialized = True

        assert not x.requires_grad, "AIS step 0, after SMC, x requires_grad!"

        assert (
            x.shape == proposal_samples.shape
        ), f"Particles shape mismatch: {x.shape} != {proposal_samples.shape}"

        self.step_size = step_size

        self.prev_particles = x
        self.prev_log_weights = log_weights
        self.prev_log_weights_normalized = log_weights - torch.logsumexp(log_weights, dim=-1, keepdim=True)
        self.prev_log_Z = log_Z_estimate

        self._step = 0

        return x, log_weights, log_Z_estimate

    def continue_ais(
        self,
        _step, 
        target_log_prob,
        resample_batch_indices,
        proposal_log_prob,
        n_annealing_steps,
        n_mcmc_steps_per_transition,
        ess_threshold=0,
        verbose=False,
    ):
        """
        Continue AIS from current target t to t_new (usually t_new = t - 1)
        proposal should previous target (after resampling along batch dimension)
        Effectiely, we are moving particles from previous target at _step - 1 to current target at _step
        """

        assert _step == self._step + 1, \
            f"Step mismatch: {_step} != {self._step + 1}"

        assert (
            self.is_initialized
        ), "AIS is not initialized. Please run run_initial_ais first."


        # Resample along bsz dim (outer loop SMC)
        if resample_batch_indices is not None:
            assert resample_batch_indices.shape == (self.batch_size,), \
                f"Resample batch indices shape mismatch: {resample_batch_indices.shape} != ({self.batch_size},)"

            self.prev_particles = self.prev_particles[resample_batch_indices]
            self.prev_log_weights = self.prev_log_weights[resample_batch_indices]
            self.prev_log_Z = self.prev_log_Z[resample_batch_indices]

        if self.upper_bound is not None and self.lower_bound is not None:
            target_log_prob = make_truncated_logprob(target_log_prob, self.lower_bound, self.upper_bound)
        target_log_prob_and_grad = get_log_prob_and_grad_fn(target_log_prob)
        proposal_log_prob_and_grad = get_log_prob_and_grad_fn(proposal_log_prob)

        # Resample along n_is dim (inner loop SMC)
        proposal_samples, resampled_mask = systematic_resample_batch_first(self.prev_particles, self.prev_log_weights, ess_threshold=self.cont_ess_threshold)
                
        #print(f"step {_step}, resampled {resampled_mask.sum().item()} / {resampled_mask.numel()} particles during inner loop SMC")
        # if not resampled, accumulate previous log weights
        log_weights_init = self.prev_log_weights_normalized + np.log(self.n_is)
        # otherwise, set to 0
        _log_weights_resampled = torch.zeros_like(log_weights_init)
        # combine based on resampled_mask
        resampled_mask = resampled_mask.float().unsqueeze(-1)  # (bsz, 1)
        log_weights_init = resampled_mask * _log_weights_resampled + (1 - resampled_mask) * log_weights_init


        betas = torch.linspace(0.0, 1.0, n_annealing_steps+1).to(proposal_samples.device)
        
        assert not proposal_samples.requires_grad, f"AIS step {_step}, before SMC, proposal_samples requires_grad!"
        
        x, log_weights, log_Z_diff, step_size = smc_algorithm(
            proposal_samples,
            target_log_prob,
            target_log_prob_and_grad,
            proposal_log_prob_and_grad,
            betas,
            n_mcmc_steps_per_transition,
            init_step_size=self.step_size,
            adaptive_step_size=self.adaptive_step_size,
            log_weights_init=log_weights_init,
            ess_threshold=ess_threshold,
            verbose=verbose,
        )
        assert not x.requires_grad, f"AIS step {_step}, after SMC, x requires_grad!"


        assert (
            x.shape == proposal_samples.shape
        ), f"Particles shape mismatch: {x.shape} != {proposal_samples.shape}"

        log_Z_estimate = self.prev_log_Z + log_Z_diff
        self.step_size = step_size

        # update 
        self.prev_particles = x
        self.prev_log_weights = log_weights
        self.prev_log_weights_normalized = log_weights - torch.logsumexp(log_weights, dim=-1, keepdim=True)
        self.prev_log_Z = log_Z_estimate

        # update step
        self._step += 1

        return x, log_weights, log_Z_estimate, log_Z_diff


    def restart(self):
        """
        Restart the AIS sampler
        """
        self.is_initialized = False
        self._step = 0
        self.prev_particles = None
        self.prev_log_weights = None
        self.prev_log_Z = None
        self.step_size = None