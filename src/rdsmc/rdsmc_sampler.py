"""
RDSMC Sampler with callback-based architecture for logging and plotting.
"""
import torch
from torch.distributions import Normal
import numpy as np
from typing import Optional, List, Any, Dict
from dataclasses import dataclass
from abc import ABC
import time


from posterior_sampler.continual_ais import ContinualAIS
from rdsmc.resample import resampling_function


def clip_scores(scores: torch.Tensor, max_score_norm):
    """Clip score norms to prevent exploding gradients."""
    if max_score_norm is None:
        return scores

    _EPSILON = 1e-2
    score_norms = torch.linalg.vector_norm(scores, dim=-1).detach()

    clip_coefficient = torch.clamp(max_score_norm / (score_norms + _EPSILON), max=1)

    return scores * clip_coefficient.unsqueeze(-1)


@dataclass
class SamplingState:
    """State information passed to callbacks during sampling."""
    iteration: int
    t: float
    s: float
    x_t: torch.Tensor
    x_s: torch.Tensor
    log_ws: torch.Tensor
    log_wt: torch.Tensor
    log_wt_normalized: torch.Tensor
    weight_t: torch.Tensor
    score_xt: torch.Tensor
    score_xs: torch.Tensor
    log_pxt_estimate: torch.Tensor
    log_pxs_estimate: torch.Tensor
    log_Z_estimate: float
    normalized_ess_t: float
    is_resampled: bool
    resample_indices: Optional[torch.Tensor]
    x0_mean_predict: torch.Tensor
    final_iter: bool
    xt_true: Optional[torch.Tensor] = None
    log_Z: Optional[float] = None  # True log_Z if target has it
    # Transition metrics (computed in sample_step_fn)
    target_logprob: Optional[torch.Tensor] = None
    proposal_logprob: Optional[torch.Tensor] = None
    log_w_increment: Optional[torch.Tensor] = None  # log_w from sample_step
    # AIS samples (for plotting, only available when plot_iter is True)
    x0_samples: Optional[torch.Tensor] = None  # Raw AIS samples from posterior_inference_fn


class SamplingCallback(ABC):
    """Base class for sampling callbacks."""
    
    def on_iteration_start(self, state: SamplingState) -> None:
        """Called at the start of each iteration."""
        pass
        
    def on_step_complete(self, state: SamplingState) -> None:
        """Called after each sampling step completes."""
        pass
    
    def on_metrics_ready(self, state: SamplingState, log_dict: Dict[str, Any]) -> None:
        """Called when metrics should be computed and added to log_dict."""
        pass
    
    def on_plot_iteration(self, state: SamplingState, log_dict: Dict[str, Any]) -> None:
        """Called when plotting should happen. Can add plots to log_dict."""
        pass
    
    def on_final_iteration(self, state: SamplingState, run_time: float) -> None:
        """Called at the final iteration."""
        pass
    
    def on_log_update(self, state: SamplingState, log_dict: Dict[str, Any]) -> None:
        """Called when logging should happen."""
        pass


class RDSMCSampler:
    """
    RDSMC (Reversible Diffusion Sequential Monte Carlo) Sampler.
    
    This sampler implements the core sampling loop with a callback-based architecture
    for logging, plotting, and metrics computation.
    """
    
    def __init__(
        self,
        noiser: Any,
        target: Any,
        device: torch.device,
        batch_size: int,
        time_steps: torch.Tensor,
        cfg: Any,
        callbacks: Optional[List[SamplingCallback]] = None,
    ):
        """
        Initialize the RDSMC sampler.
        
        Args:
            noiser: The noiser object (e.g., VPNoiser)
            target: The target distribution
            device: Device to run on
            batch_size: Batch size for sampling
            time_steps: Tensor of time steps for the diffusion process
            ais_sampler: AIS sampler for posterior inference
            resample_fn: Function for resampling
            posterior_inference_fn: Function for posterior inference (posterior_inference_wrapper)
            sample_step_fn: Function for sampling step (sample_step)
            cfg: Configuration object
            callbacks: List of callbacks to use during sampling
        """
        self.noiser = noiser
        self.target = target
        self.device = device
        self.batch_size = batch_size
        self.time_steps = time_steps
        self.cfg = cfg
        self.callbacks = callbacks or []
        
        self.dim = target.dimensionality
        
        # Resampling settings
        self.ess_threshold = cfg.sampling.smc.ess_threshold
        self.start_resample_t = cfg.sampling.smc.start_twisting_t


        # Initialize AIS sampler for sequential posterior inference p(x0|xt)
        self.ais_sampler = ContinualAIS(
            batch_size=self.batch_size,
            n_is=self.cfg.score_approx.ais.n_is,
            dim=self.dim,
            adaptive_step_size=self.cfg.score_approx.ais.adaptive_step_size,
            step_size=self.cfg.score_approx.ais.step_size,
        )

        # SMC specs
        resample_strategy = "systematic"
        self.resample_fn = resampling_function(
            resample_strategy=resample_strategy, ess_threshold=self.ess_threshold, verbose=False
        )
        
    def _call_callbacks(self, method_name: str, *args, **kwargs) -> None:
        """Helper to call a callback method on all registered callbacks."""
        for callback in self.callbacks:
            method = getattr(callback, method_name, None)
            if method is not None:
                try:
                    method(*args, **kwargs)
                except Exception as e:
                    # Log error but continue sampling
                    print(f"Error in callback {callback.__class__.__name__}.{method_name}: {e}")
    
    def sample(self) -> Dict[str, Any]:
        """
        Run the RDSMC sampling algorithm.
        
        Returns:
            Dictionary containing:
                - samples: Final samples (torch.Tensor)
                - log_Z_estimate: Estimate of log partition function
                - weights: Final importance weights
                - run_time: Total runtime in seconds
        """
        
        start_time = time.time()
        
        # Initialize state
        x_t = self.noiser.prior.sample((self.batch_size, self.dim)).to(self.device)
        proposal_logprob = self.noiser.prior.log_prob(x_t).sum(-1)
        
        # Initial step
        t = self.time_steps[0]
        
        # Create log_dict for posterior_inference_fn (it expects this)
        log_dict = {}
        score_xt, log_pxt_estimate, _, _ = self.posterior_inference_fn(
            x_t,
            t,
            plot_iter=(getattr(self.cfg, 'plot_every', None) is not None),
            log_dict=log_dict
        )
        
        log_wt = log_pxt_estimate - proposal_logprob
        log_wt_normalized = log_wt - torch.logsumexp(log_wt, dim=0)
        log_Z_estimate = torch.logsumexp(log_wt, dim=0) - np.log(self.batch_size)

        # Main sampling loop
        for i in range(1, len(self.time_steps)):
            # sample xs given xt, s<t
            t = self.time_steps[i-1]
            s = self.time_steps[i]
            
            # Resample decision
            if t <= self.start_resample_t:
                resample_indices, is_resampled = self.resample_fn(log_wt)
            else:
                is_resampled = False
                resample_indices = None
            
            if is_resampled:
                x_t = x_t[resample_indices]
                score_xt = score_xt[resample_indices]
                log_pxt_estimate = log_pxt_estimate[resample_indices]
            else:
                resample_indices = None
            
            final_iter = (i == len(self.time_steps) - 1)
            plot_iter = getattr(self.cfg, 'plot_every', None) and (i % self.cfg.plot_every == 0)
            log_iter = getattr(self.cfg, 'log_every', None) and (i % self.cfg.log_every == 0)
            
            # Create log_dict for sample_step
            step_log_dict = {}
            
            # Perform sampling step
            x_s, log_ws, score_xs, log_pxs_estimate, x0_mean_predict, transition_metrics, x0_samples = self.sample_step_fn(
                x_t,
                t,
                s,
                log_pxt_estimate,
                score_xt,
                final_iter,
                plot_iter,
                step_log_dict,
            )
            
            # Update weights
            if not is_resampled:
                log_ws = log_wt_normalized + np.log(self.batch_size) + log_ws
            
            log_Z_estimate += torch.logsumexp(log_ws, dim=0) - np.log(self.batch_size)
            
            # Update state
            x_t = x_s
            score_xt = score_xs
            log_pxt_estimate = log_pxs_estimate
            log_wt = log_ws
            log_wt_normalized = log_wt - torch.logsumexp(log_wt, dim=0)
            weight_t = torch.exp(log_wt_normalized)
            normalized_ess_t = 1 / torch.sum(weight_t**2) / (weight_t.shape[0])
                        
            # Extract transition metrics
            target_logprob = transition_metrics.get('target_logprob')
            proposal_logprob = transition_metrics.get('proposal_logprob')
            log_w_increment = transition_metrics.get('log_w_increment')
            
            # Create state object for callbacks
            state = SamplingState(
                iteration=i,
                t=t.item() if isinstance(t, torch.Tensor) else t,
                s=s.item() if isinstance(s, torch.Tensor) else s,
                x_t=x_t,
                x_s=x_s,
                log_ws=log_ws,
                log_wt=log_wt,
                log_wt_normalized=log_wt_normalized,
                weight_t=weight_t,
                score_xt=score_xt,
                score_xs=score_xs,
                log_pxt_estimate=log_pxt_estimate,
                log_pxs_estimate=log_pxs_estimate,
                log_Z_estimate=log_Z_estimate.item(),
                normalized_ess_t=normalized_ess_t.item(),
                is_resampled=is_resampled,
                resample_indices=resample_indices,
                x0_mean_predict=x0_mean_predict,
                final_iter=final_iter,
                target_logprob=target_logprob,
                proposal_logprob=proposal_logprob,
                log_w_increment=log_w_increment,
                x0_samples=x0_samples,
            )
            
            # Call callbacks
            self._call_callbacks('on_iteration_start', state)
            
            # Prepare single log_dict for callbacks
            log_dict = {}
            if log_iter or final_iter or plot_iter:
                # Add step_log_dict from sample_step
                log_dict.update(step_log_dict)
                
                # Call on_metrics_ready to add metrics to log_dict
                # Metrics callbacks will compute and add metrics from SamplingState
                self._call_callbacks('on_metrics_ready', state, log_dict)
            
            # Call on_plot_iteration to add plots to log_dict (if plotting)
            if plot_iter or final_iter:
                self._call_callbacks('on_plot_iteration', state, log_dict)
            
            # Call on_log_update with the unified log_dict (includes metrics and plots)
            self._call_callbacks('on_log_update', state, log_dict)
            
            if final_iter:
                run_time = time.time() - start_time
                self._call_callbacks('on_final_iteration', state, run_time)
        
        run_time = time.time() - start_time
        
        return {
            'samples': x_t,
            'log_Z_estimate': log_Z_estimate.item(),
            'weights': weight_t,
            'run_time': run_time,
            'log_wt': log_wt,
            'x0_mean_predict': x0_mean_predict,
        }


    def posterior_inference_fn(
        self,
        x_t,
        t,
        plot_iter,
        log_dict: Optional[Dict[str, Any]] = None,
    ):
        """
        Run inference of the denoising posterior p(x0|xt)

        Args:
            x_t: The current time step x_t
            t: The current time step t
            plot_iter: Whether to plot the iteration
            log_dict: A dictionary to store the log values, used for AIS callbacks
            
        Returns:
            score_xt: The score of the target distribution at x_t
            log_pxt_estimate: The estimate of log p(x_t)
            x0_mean: The mean of the denoising posterior p(x0|xt)
            x0_samples_for_plot: The samples from the denoising posterior p(x0|xt) for plotting if plot_iter is True, otherwise None
        """
   
        noiser = self.noiser
        target_dist = self.target
        cfg = self.cfg
        n_is = self.cfg.score_approx.ais.n_is

        assert t.shape == (), t.shape

        alpha_t = noiser.alpha_t(t)
        sigma_t = noiser.sigma_t(t)

        assert len(x_t.shape) == 2, f"x_t should be 2D tensor, got shape {x_t.shape}"
        batch_size, data_dim = x_t.shape
        particle_shape = (batch_size, n_is, data_dim)

        if cfg.score_approx.ais.use_target_scale:
            # assert target_dist has this attribute
            assert hasattr(
                target_dist, "scale_approx"
            ), "Target distribution must have scale_approx attribute."
            target_scale_approx = target_dist.scale_approx

            posterior_var_approx = 1.0 / (
                1.0 / target_scale_approx**2 + alpha_t**2 / sigma_t**2
            )
            posterior_scale_approx = torch.sqrt(posterior_var_approx)

            posterior_loc_approx = posterior_var_approx * (alpha_t * x_t / sigma_t**2)

            x_importance_sample_loc = posterior_loc_approx.unsqueeze(1).expand(
                particle_shape
            )
            x_importance_sample_scale = posterior_scale_approx * torch.ones_like(x_importance_sample_loc)
        else:
            x_importance_sample_scale = (sigma_t / alpha_t) * torch.ones(particle_shape, device=x_t.device)

        if cfg.score_approx.ais.proposal_use_xt:
            x_importance_sample_loc = x_t.unsqueeze(1).expand(particle_shape)
        else:
            x_importance_sample_loc = (x_t / alpha_t).unsqueeze(1).expand(particle_shape)
        
        if cfg.score_approx.ais.proposal_loc_abs_max:
            x_importance_sample_loc = torch.clamp(
                x_importance_sample_loc, -cfg.score_approx.ais.proposal_loc_abs_max, cfg.score_approx.ais.proposal_loc_abs_max
            )

        if cfg.score_approx.ais.proposal_scale_max:
            x_importance_sample_scale = torch.clamp(
                x_importance_sample_scale, max=cfg.score_approx.ais.proposal_scale_max
            )

        def proposal_log_prob(x0):
            return (
                Normal(x_importance_sample_loc, x_importance_sample_scale)
                .log_prob(x0)
                .sum(-1)
            )
        
        proposal_samples = (
            x_importance_sample_loc
            + x_importance_sample_scale * torch.randn_like(x_importance_sample_loc)
        )

        def target_log_prob(x0):
            return target_dist.log_prob(x0) + Normal(alpha_t * x0, sigma_t).log_prob(
                x_t.unsqueeze(1)
            ).sum(-1)

        x0_samples, log_weights, log_pxt_estimate = self.ais_sampler.run_initial_ais(
            target_log_prob,
            proposal_samples,
            proposal_log_prob,
            cfg.score_approx.ais.n_annealing_steps,
            cfg.score_approx.ais.n_mcmc_steps_per_transition,
            ess_threshold=cfg.score_approx.ais.ess_threshold,
        )
        assert not x0_samples.requires_grad, "x0_samples should not require gradients"
        assert not log_weights.requires_grad, "log_weights should not require gradients"

        log_weights_max = torch.max(log_weights, dim=1, keepdim=True)[0]
        log_weights_normalized = log_weights - log_weights_max
        log_weights_normalized = log_weights_normalized - torch.logsumexp(
            log_weights_normalized, dim=1, keepdim=True
        )
        
        ais_weights = torch.exp(log_weights_normalized) # (bsz, n_is)
        # check if nan is ais_weights
        if torch.isnan(ais_weights).any():
            raise ValueError("ais_weights has nan")
        x0_mean = torch.sum(x0_samples * ais_weights.unsqueeze(-1), dim=1)
        if torch.isnan(x0_mean).any():
            raise ValueError("x0_mean has nan")

        ais_normalized_ess = 1 / torch.sum(ais_weights**2, dim=1) / (ais_weights.shape[1])
        log_dict['ais/ess_normalized'] = ais_normalized_ess.mean().item()
        log_dict['ais/step_size'] = self.ais_sampler.step_size.item()

        t = t.expand(x_t.shape[0], 1)

        if cfg.score_approx.score_estimator in ["msi", "tsi"]:
            x0_mean.requires_grad = True
            target_score = target_dist.log_prob(x0_mean)
            grads_x0 = torch.autograd.grad(target_score.sum(), x0_mean, create_graph=False)[
                0
            ]
            x0_mean = x0_mean.detach()
            # grads_x0 = process_fn(grads_x0)
            _target_score_avg = grads_x0
            assert (
                _target_score_avg.shape == x0_mean.shape
            ), f"{_target_score_avg.shape} != {x0_mean.shape}"
            tsi = _target_score_avg / alpha_t
            tsi_clipped = clip_scores(tsi, cfg.score_approx.max_score_norm)
        if cfg.score_approx.score_estimator in ["msi", "dsi"]:
            dsi = noiser.get_score_from_conditional_mean(x0_mean, x_t, t)
            dsi_clipped = clip_scores(dsi, cfg.score_approx.max_score_norm)

        if cfg.score_approx.score_estimator == "msi":
            snr = alpha_t**2 / sigma_t**2
            score_xt = (1 - snr) * dsi_clipped + snr * tsi_clipped
        elif cfg.score_approx.score_estimator == "tsi":
            score_xt = tsi_clipped
        else:
            assert (
                cfg.score_approx.score_estimator == "dsi"
            ), f"Score estimator: {cfg.score_approx.score_estimator} not implemented."
            score_xt = dsi_clipped

        # Return x0_samples if plot_iter is True (for plotting in callbacks)
        x0_samples_for_plot = x0_samples if plot_iter else None
        
        return score_xt, log_pxt_estimate, x0_mean, x0_samples_for_plot


    def sample_step_fn(
        self,
        x_t,
        t,
        s,
        log_pxt_estimate,
        score_xt,
        final_iter,
        plot_iter,
        log_dict={},
    ):
        """
        Sample xs given xt, s < t
        
        Args:
            step: The current step number
            x_t: The current time step x_t
            t: The current time step t
            s: The next time step s
            log_pxt_estimate: The estimate of log p(x_t)
            score_xt: The score estimate at x_t
            final_iter: Whether the current iteration is the final iteration
            plot_iter: Whether to plot the iteration
            log_dict: A dictionary to store the log values
            
        Returns:
            x_s: The sampled time step x_s
            log_w: The log importance weight
            score_xs: The score estimate at x_s
            log_pxs_estimate: The estimate of log p(x_s)
            x0_mean_predict: The mean estimate of the denoising posterior p(x0|x_s) for plotting
            transition_metrics: A dictionary to store the transition metrics, used for callbacks
            x0_samples: The samples from the denoising posterior p(x0|x_s) for plotting if plot_iter is True, otherwise None
        """
        noiser = self.noiser
        target_dist = self.target
        cfg = self.cfg

        # step size
        step_size = t - s
        assert torch.all(step_size > 0), step_size

        # by the reverse process formula
        g_t = noiser.g(t)
        f_t = noiser.f(x_t, t)

        if final_iter and cfg.score_approx.use_target_score_final_iter:
            x_t = x_t.requires_grad_()
            target_score = target_dist.log_prob(x_t)
            score_xt = torch.autograd.grad(target_score.sum(), x_t, create_graph=False)[0]
            score_xt = score_xt.detach()
            x_t = x_t.detach()
            assert not score_xt.requires_grad, "score_xt should not require gradients"
            assert not x_t.requires_grad, "x_s should not require gradients"

        drift = f_t - g_t**2 * score_xt
        proposal_mean = x_t - drift * step_size
        noise_scale = g_t * torch.sqrt(step_size)
        proposal_std = noise_scale

        # check if there is nan in score_xt
        if torch.isnan(score_xt).any():
            raise ValueError("NaN in score_xt")

        x_s = proposal_mean + proposal_std * torch.randn_like(x_t)
        proposal_logprob = Normal(proposal_mean, proposal_std).log_prob(x_s).sum(-1)

        # compute target density
        if cfg.sampling.forward_use_exact:
            # use exact target transition
            target_logprob = noiser.forward_logprob(x_t, t, x_s, s).sum(-1)
        else:
            # use discretized approximation
            f_s = noiser.f(x_s, s)
            target_mean = x_s + f_s * step_size
            g_s = noiser.g(s)
            if cfg.sampling.smc.use_same_variance:
                target_std = proposal_std
            else:
                target_std = g_s * torch.sqrt(step_size)
            target_logprob = Normal(target_mean, target_std).log_prob(x_t).sum(-1)

        if final_iter:
            log_pxs_estimate = target_dist.log_prob(x_s)  # NOTE: no approximation
            # score_xs = target_dist.score(x_s) # not required for the TSMC algorithm
            score_xs = torch.zeros_like(x_s)  # dummy
            x0_mean_predict = x_s
            # For final_iter, no x0_samples available (no AIS run)
            x0_samples = None
        else:
            score_xs, log_pxs_estimate, x0_mean_predict, x0_samples = (
                self.posterior_inference_fn(
                    x_s,
                    s,
                    plot_iter,
                    log_dict=log_dict,
                )
            )

        log_pxs_minus_log_pxt = log_pxs_estimate - log_pxt_estimate
        twisted_target_logprob = target_logprob + log_pxs_minus_log_pxt
        log_w = twisted_target_logprob - proposal_logprob

        # Return transition metrics to be stored in SamplingState
        transition_metrics = {
            'target_logprob': target_logprob,
            'proposal_logprob': proposal_logprob,
            'log_w_increment': log_w,
        }

        return x_s, log_w, score_xs, log_pxs_estimate, x0_mean_predict, transition_metrics, x0_samples

