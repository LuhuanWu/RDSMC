"""
Callbacks for RDSMC sampling experiments.
Extracted from sampling_rdsmc.py for use with RDSMCSampler.
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
import wandb
import math
from typing import Optional, Dict, Any


from rdsmc.rdsmc_sampler import SamplingCallback, SamplingState
from eval import (
    compute_tvd_and_ksd,
    compute_sliced_ks,
    compute_mode_weight_errors_gmm
)
from rdsmc.resample import resampling_function


def log_1d_metric(
    samples,
    true_samples,
    metric_dict,
    log_name,
    weights=None,
    hist_min=None,
    hist_max=None,
):
    """Log 1D metrics (TVD and KSD)."""
    tvd, ksd = compute_tvd_and_ksd(samples, true_samples, min_=hist_min, max_=hist_max)

    metric_dict.update({f"{log_name}_tvd": tvd, f"{log_name}_ksd": ksd})
    if weights is not None:
        tvd_weighted, ksd_weighted = compute_tvd_and_ksd(
            samples,
            true_samples,
            weights=weights,
            min_=hist_min,
            max_=hist_max,
            bins=256,
        )

        metric_dict.update(
            {
                f"{log_name}_tvd": tvd_weighted,
                f"{log_name}_ksd": ksd_weighted,
            }
        )


def log_metrics(target, samples, log_Z_estimate=None, weights=None, final_iter=True, metric_dict={}):
    """Compute and log metrics for different target distributions."""
    metric_prefix = "final_metrics" if final_iter else "interim_metrics"

    if hasattr(target, "log_Z") and log_Z_estimate is not None:
        log_Z = target.log_Z
        log_Z_bias = abs(log_Z_estimate - log_Z)
        metric_dict.update({f"{metric_prefix}/log_Z_bias": log_Z_bias, 
                            f"{metric_prefix}/log_Z_estimate": log_Z_estimate})
    
    if target.name == "logistic-regression":
        # compute joint log probability
        val_lls = target.val_log_prob(samples)
        test_lls = target.test_log_prob(samples)

        if weights is not None:
            assert (
                test_lls.shape == weights.shape
            ), f"{test_lls.shape} != {weights.shape}"
            assert val_lls.shape == weights.shape, f"{val_lls.shape} != {weights.shape}"
            test_ll= torch.sum(test_lls * weights) / torch.sum(weights)
            val_ll = torch.sum(val_lls * weights) / torch.sum(weights)
            metric_dict.update(
                {
                    f"{metric_prefix}/test_ll": test_ll.item(),
                    f"{metric_prefix}/val_ll": val_ll.item(),
                }
            )

        test_ll_unweighted = test_lls.mean().item()
        val_ll_unweighted = val_lls.mean().item()
        metric_dict.update(
            {
                f"{metric_prefix}/test_ll_unweighted": test_ll_unweighted,
                f"{metric_prefix}/val_ll_unweighted": val_ll_unweighted,
            }
        )

        # compute log pointwise predictive density
        if weights is not None:
            test_lppd = target.test_lppd(samples, weights).item()
            val_lppd = target.val_lppd(samples, weights).item()
            metric_dict.update(
                {
                    f"{metric_prefix}/test_lppd": test_lppd,
                    f"{metric_prefix}/val_lppd": val_lppd,
                }
            )

        test_lppd_unweighted = target.test_lppd(samples).item()
        val_lppd_unweighted = target.val_lppd(samples).item()
        metric_dict.update(
            {
                f"{metric_prefix}/test_lppd_unweighted": test_lppd_unweighted,
                f"{metric_prefix}/val_lppd_unweighted": val_lppd_unweighted,
            }
        )

    elif target.name == "gmm" and target.n_mixes == 2:
        if weights is not None:
            mode_weight_estimation_bias, mode_weight_estimate = compute_mode_weight_errors_gmm(
                target, samples, weights=weights
            )
            metric_dict.update(
                {
                    f"{metric_prefix}/mode_weight_estimation_bias": mode_weight_estimation_bias,
                    f"{metric_prefix}/mode_weight_estimate": mode_weight_estimate,
                }
            )

        mode_weight_estimation_bias_unweighted, mode_weight_estimate_unweighted = compute_mode_weight_errors_gmm(
            target, samples
        )
        metric_dict.update(
            {
                f"{metric_prefix}/mode_weight_estimation_bias_unweighted": mode_weight_estimation_bias_unweighted,
                f"{metric_prefix}/mode_weight_estimate_unweighted": mode_weight_estimate_unweighted,
            }
        )

    elif target.name == "funnel":
        if weights is not None:
            ks_distance_val_weighted = compute_sliced_ks(
                samples, target.val_data, weights=weights
            )
            metric_dict.update(
                {
                    f"{metric_prefix}/ks_sliced_val": ks_distance_val_weighted.item()
                }
            )

        ks_distance_val_unweighted = compute_sliced_ks(samples, target.val_data, weights=None)
        metric_dict.update({f"{metric_prefix}/ks_sliced_val_unweighted": ks_distance_val_unweighted.item()})

        if final_iter:
            test_data = target.sample(samples.shape[:-1])
            if test_data is not None:
                test_data = test_data.to(samples.device)

            if weights is not None:
                ks_distance_test = compute_sliced_ks(
                    samples, test_data, weights=weights
                )
                metric_dict.update(
                    {
                        f"{metric_prefix}/ks_sliced_test": ks_distance_test.item()
                    }
                )
            ks_distance_test_unweighted = compute_sliced_ks(
                samples, test_data, weights=None
            )
            metric_dict.update({f"{metric_prefix}/ks_sliced_test_unweighted": ks_distance_test_unweighted.item()})

    elif target.name == "rings" and final_iter:
        radius = target.compute_radius(samples)
        angle = target.compute_angle(samples)

        radius_val = target.compute_radius(target.val_data)
        angle_val = target.compute_angle(target.val_data)

        test_data = target.sample(samples.shape[:-1])
        radius_test = target.compute_radius(test_data)
        angle_test = target.compute_angle(test_data)


        for _sample, _true, _name in zip(
            [radius, radius, angle, angle],
            [radius_val, radius_test, angle_val, angle_test],
            ["radius_val", "radius_test", "angle_val", "angle_test"]
        ):
            log_1d_metric(
                _sample,
                _true,
                metric_dict,
                f"{metric_prefix}/{_name}",
                weights=weights,
                hist_min=0 if _name.startswith("radius") else -math.pi,
                hist_max=8 if _name.startswith("radius") else math.pi,
            )

            log_1d_metric(
                _sample,
                _true,
                metric_dict,
                f"{metric_prefix}/{_name}_unweighted",
                weights=None,
                hist_min=0 if _name.startswith("radius") else -math.pi,
                hist_max=8 if _name.startswith("radius") else math.pi,
            )

    return metric_dict

class WandbCallback(SamplingCallback):
    """Callback for logging to Weights & Biases."""
    
    def __init__(self, cfg: Any, exp_name: str):
        """
        Initialize Wandb callback.
        
        Args:
            cfg: Configuration object with wandb settings
            exp_name: Experiment name
        """
        self.cfg = cfg
        self.exp_name = exp_name
        self.wandb_initialized = False
        
        if cfg.wandb.use:
            try:
                from omegaconf import OmegaConf
                wandb.init(
                    project=cfg.wandb.project,
                    entity=cfg.wandb.entity,
                    config=OmegaConf.to_container(cfg),
                    name=exp_name,
                    reinit=True,
                )
                # Check if wandb was actually initialized
                self.wandb_initialized = wandb.run is not None
            except Exception as e:
                print(f"Warning: Failed to initialize wandb: {e}")
                self.wandb_initialized = False
    
    def _is_wandb_ready(self) -> bool:
        """Check if wandb is initialized and ready to log."""
        try:
            return wandb.run is not None
        except:
            return False
    
    def on_metrics_ready(self, state: SamplingState, log_dict: Dict[str, Any]) -> None:
        """Add basic metrics computed from SamplingState to log_dict."""
        # Add basic metrics computed from SamplingState
        log_dict.update({
            "score/score_estimate_norm": torch.norm(state.score_xs, dim=-1).mean().item(),
            "score/conditional_mean_estimate_norm": torch.norm(state.x0_mean_predict, dim=-1).mean().item(),
            "score/log_pxs_estimate": state.log_pxs_estimate.mean().item(),
            "smc/normalized_ess": state.normalized_ess_t,
            "smc/log_Z_estimate": state.log_Z_estimate,
            "smc/is_reampled": float(state.is_resampled),
            "smc/t": state.t,
        })
        
        # Add transition metrics if available
        if state.target_logprob is not None and state.proposal_logprob is not None:
            log_pxs_minus_log_pxt = state.log_pxs_estimate - state.log_pxt_estimate
            log_transition_and_proposal_diff = state.target_logprob - state.proposal_logprob
            twisted_target_logprob = state.target_logprob + log_pxs_minus_log_pxt
            
            log_dict.update({
                "transition/transition_logprob": state.target_logprob.mean().item(),
                "transition/log_pxs_estimate": state.log_pxs_estimate.mean().item(),
                "transition/log_pxt_estimate": state.log_pxt_estimate.mean().item(),
                "transition/log_twisting_diff": log_pxs_minus_log_pxt.mean().item(),
                "transition/log_transition_and_proposal_diff": log_transition_and_proposal_diff.mean().item(),
                "transition/proposal_logprob": state.proposal_logprob.mean().item(),
                "transition/twisted_target_logprob": twisted_target_logprob.mean().item(),
                "transition/log_w_increment": state.log_w_increment.mean().item() if state.log_w_increment is not None else None,
            })
    
    def on_log_update(self, state: SamplingState, log_dict: Dict[str, Any]) -> None:
        """Log the unified log_dict to wandb."""
        if log_dict and self._is_wandb_ready():
            try:
                wandb.log(log_dict, step=state.iteration)
            except Exception as e:
                print(f"Warning: Failed to log to wandb: {e}")
    
    def on_final_iteration(self, state: SamplingState, run_time: float) -> None:
        """Add final metrics and finalize wandb run."""
        # Add final metrics to log_dict
        final_log_dict = {
            "final_metrics/run_time": run_time,
        }
                
        # Log final metrics with explicit step
        if self._is_wandb_ready() and final_log_dict:
            try:
                wandb.log(final_log_dict, step=state.iteration)
            except Exception as e:
                print(f"Warning: Failed to log final metrics to wandb: {e}")
        
        # Finalize wandb run
        if self.wandb_initialized:
            wandb.finish()


class PlottingCallback(SamplingCallback):
    """Callback for generating plots during sampling."""
    
    def __init__(
        self,
        cfg: Any,
        target: Any,
        noiser: Any,
        true_samples: Optional[torch.Tensor] = None,
        device: torch.device = None,
    ):
        """
        Initialize plotting callback.
        
        Args:
            cfg: Configuration object
            target: Target distribution
            noiser: Noiser object
            true_samples: Optional ground truth samples for comparison
            device: Device for tensors
        """
        self.cfg = cfg
        self.target = target
        self.noiser = noiser
        self.true_samples = true_samples
        self.device = device
        self.dim = target.dimensionality
        
        # Create dummy resample function for plotting
        self.resample_fn_dummy = resampling_function(
            resample_strategy='systematic', ess_threshold=None, verbose=False
        )
    
    def on_plot_iteration(self, state: SamplingState, log_dict: Dict[str, Any]) -> None:
        """Generate plots when plotting is requested and add them to log_dict."""
        if not state.final_iter and self.cfg.plot_every:
            if state.iteration % self.cfg.plot_every != 0:
                return
        
        # Plot AIS samples if available
        if state.x0_samples is not None and self.cfg.wandb.use:
            # Plot AIS results
            dim = state.x0_mean_predict.shape[-1]
            x0_samples_np = state.x0_samples.view(-1, dim).cpu().numpy()
            x0_mean_np = state.x0_mean_predict.view(-1, dim).cpu().numpy()
            xt_np = state.x_t.view(-1, dim).cpu().numpy()
            fig = plt.figure(figsize=(10, 10))

            plt.scatter(
                x0_samples_np[:, 0],
                x0_samples_np[:, 1],
                alpha=0.05,
                label="x0_samples",
                color="C0",
            )
            plt.scatter(
                x0_mean_np[:, 0], x0_mean_np[:, 1], alpha=0.1, label="x0_mean", color="red"
            )
            plt.scatter(xt_np[:, 0], xt_np[:, 1], alpha=0.1, label="x_t", color="green")
            plt.title(f"t={state.t:.4f}")
            plt.legend()
            # Add fig to log_dict
            log_dict["ais/samples"] = wandb.Image(fig)
            plt.close()
        
        # Compute xt_true if available
        xt_true = None
        if self.true_samples is not None:
            alpha_t = self.noiser.alpha_t(torch.tensor(state.s, device=self.device))
            sigma_t = self.noiser.sigma_t(torch.tensor(state.s, device=self.device))
            xt_true = alpha_t * self.true_samples + sigma_t * torch.randn_like(self.true_samples)
        
        if self.target.name == 'rings':
            self._plot_rings(state, xt_true, log_dict)
        
        # Plot histograms and scatter plots
        self._plot_marginals(state, xt_true, log_dict)
        self._plot_scatter(state, xt_true, log_dict)
        self._plot_weight_histogram(state, log_dict)
    
    def _plot_rings(
        self, state: SamplingState, xt_true: Optional[torch.Tensor], log_dict: Dict[str, Any]
    ) -> None:
        """Plot ring-specific visualizations."""
        radius = self.target.compute_radius(state.x_t)
        angle = self.target.compute_angle(state.x_t)
        
        if xt_true is not None:
            radius_val = self.target.compute_radius(xt_true)
            angle_val = self.target.compute_angle(xt_true)
        else:
            radius_val = None
            angle_val = None
        
        # Radius histogram
        fig = plt.figure()
        if radius_val is not None:
            plt.hist(
                radius_val.cpu().numpy(),
                bins=100,
                density=True,
                histtype="step",
                linewidth=2,
                alpha=0.5,
                label="True",
            )
        plt.hist(
            radius.cpu().numpy(),
            bins=100,
            density=True,
            histtype="step",
            linewidth=2,
            alpha=0.5,
            label="Diffusion",
        )
        plt.legend()
        log_dict["trace/radius_histogram"] = wandb.Image(fig)
        plt.close()
        
        # Angle histogram
        fig = plt.figure()
        if angle_val is not None:
            plt.hist(
                angle_val.cpu().numpy(),
                bins=100,
                density=True,
                histtype="step",
                linewidth=2,
                alpha=0.5,
                label="True",
            )
        plt.hist(
            angle.cpu().numpy(),
            bins=100,
            density=True,
            histtype="step",
            linewidth=2,
            alpha=0.5,
            label="Diffusion",
        )
        plt.legend()
        log_dict["trace/angle_histogram"] = wandb.Image(fig)
        plt.close()
    
    def _plot_marginals(
        self,
        state: SamplingState,
        xt_true: Optional[torch.Tensor],
        log_dict: Dict[str, Any],
    ) -> None:
        """Plot marginal histograms."""
        max_dim_to_plot = min(3, self.dim)
        xt_true_np = xt_true.cpu().numpy() if xt_true is not None else None
        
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
                state.x_t.cpu().numpy()[:, _dim],
                bins=100,
                density=True,
                histtype="step",
                linewidth=2,
                alpha=0.5,
                label="Diffusion",
            )
            plt.hist(
                state.x_t.cpu().numpy()[:, _dim],
                bins=100,
                density=True,
                histtype="step",
                linewidth=2,
                alpha=0.5,
                label="Diffusion Reweighted",
                weights=state.weight_t.cpu().numpy(),
            )
            plt.legend()
            plt.title(f"Marginal Histogram of xt (dim {_dim}) at t={state.s:.2f}")
            log_dict[f"trace/xt_histogram_dim{_dim}"] = wandb.Image(fig)
            plt.close()
    
    def _plot_scatter(
        self,
        state: SamplingState,
        xt_true: Optional[torch.Tensor],
        log_dict: Dict[str, Any],
    ) -> None:
        """Plot scatter plots."""
        if self.dim < 2:
            return
        
        xt_true_np = xt_true.cpu().numpy() if xt_true is not None else None
        
        # Regular scatter
        fig = plt.figure()
        if xt_true_np is not None:
            plt.scatter(xt_true_np[:, 0], xt_true_np[:, 1], label="True", alpha=0.5)
        plt.scatter(
            state.x_t.cpu().numpy()[:, 0],
            state.x_t.cpu().numpy()[:, 1],
            label="Diffusion",
            alpha=0.5,
        )
        plt.legend()
        plt.title(f"True vs Diffusion (first 2 dim) at t={state.s:.2f}")
        log_dict["trace/xt_scatter"] = wandb.Image(fig)
        plt.close()
        
        # Resampled scatter
        _resample_indices, _is_resampled = self.resample_fn_dummy(state.log_wt)
        if _is_resampled:
            x_t_resampled = state.x_t[_resample_indices]
            fig = plt.figure()
            if xt_true_np is not None:
                plt.scatter(xt_true_np[:, 0], xt_true_np[:, 1], label="True", alpha=0.5)
            plt.scatter(
                x_t_resampled.cpu().numpy()[:, 0],
                x_t_resampled.cpu().numpy()[:, 1],
                label="Diffusion Resampled",
                alpha=0.5,
            )
            plt.legend()
            plt.title(f"True vs Diffusion Resampled (first 2 dim) at t={state.s:.2f}")
            log_dict["trace/xt_scatter_resampled"] = wandb.Image(fig)
            plt.close()
    
    def _plot_weight_histogram(self, state: SamplingState, log_dict: Dict[str, Any]) -> None:
        """Plot histogram of importance weights."""
        fig = plt.figure()
        plt.hist(
            state.weight_t.cpu().numpy(),
            bins=100,
            density=True,
            histtype="step",
            linewidth=2,
        )
        plt.title(f"Histogram of Importance Weights at t={state.s:.2f}")
        log_dict["trace/weight_histogram"] = wandb.Image(fig)
        plt.close()


class MetricsCallback(SamplingCallback):
    """Callback for computing and logging metrics."""
    
    def __init__(
        self,
        cfg: Any,
        target: Any,
        noiser: Any,
        true_samples: Optional[torch.Tensor] = None,
        device: torch.device = None,
    ):
        """
        Initialize metrics callback.
        
        Args:
            cfg: Configuration object
            target: Target distribution
            noiser: Noiser object (needed for computing xt_true)
            true_samples: Optional ground truth samples
            device: Device for tensors
        """
        self.cfg = cfg
        self.target = target
        self.noiser = noiser
        self.true_samples = true_samples
        self.device = device
    
    def on_metrics_ready(self, state: SamplingState, log_dict: Dict[str, Any]) -> None:
        """Compute metrics and add them to log_dict."""
        # Compute metrics when log_every is set and it's the right iteration, or on final iteration
        should_compute = (
            state.final_iter or 
            (self.cfg.log_every is not None and state.iteration % self.cfg.log_every == 0)
        )
        
        if should_compute:
            # Compute metrics using log_metrics function and add to log_dict
            log_metrics(
                self.target,
                state.x0_mean_predict,
                log_Z_estimate=state.log_Z_estimate,
                weights=state.weight_t if state.iteration > 0 else None,
                final_iter=state.final_iter,
                metric_dict=log_dict,
            )
            

class PrintCallback(SamplingCallback):
    """Simple callback for printing progress."""
    
    def __init__(self, cfg: Any, total_iterations: int):
        """
        Initialize print callback.
        
        Args:
            cfg: Configuration object (for print_every)
            total_iterations: Total number of iterations
        """
        self.print_every = cfg.print_every
        self.total_iterations = total_iterations
        self.final_metrics = None
    
    def on_iteration_start(self, state: SamplingState) -> None:
        """Print iteration info."""
        if state.iteration % self.print_every == 0:
            print(f"Sampling step {state.iteration}/{self.total_iterations-1}  "
                  f"(t={state.t:.3f} -> s={state.s:.3f})")
    
    def on_log_update(self, state: SamplingState, log_dict: Dict[str, Any]) -> None:
        """Capture final metrics from log_dict when it's the final iteration."""
        if state.final_iter:
            self.final_metrics = log_dict.copy()
    
    def on_final_iteration(self, state: SamplingState, run_time: float) -> None:
        """Print final iteration info."""
        print(f"\nSampling completed!")
        print(f"Total run time: {run_time:.2f} seconds")
        
        # Print final metrics if available
        if self.final_metrics is not None:
            print("\nFinal Metrics:")
            for key, value in sorted(self.final_metrics.items()):
                if key.startswith("final_metrics/"):
                    key = key[len("final_metrics/"):]
                    print(f"  {key:<40} {value:.4f}")


class SaveSamplesCallback(SamplingCallback):
    """Callback for saving samples to disk."""
    
    def __init__(self, cfg: Any, target: Any, exp_name: str):
        """
        Initialize save samples callback.
        
        Args:
            cfg: Configuration object
            target: Target distribution (for sampling test data)
            exp_name: Experiment name (for output directory)
        """
        self.cfg = cfg
        self.target = target
        self.exp_name = exp_name
    
    def on_final_iteration(self, state: SamplingState, run_time: float) -> None:
        """Save samples to disk."""
        if not self.cfg.save_samples:
            return
        
        import os
        from datetime import datetime
        from omegaconf import OmegaConf
        
        timestring = datetime.now().strftime("%Y%m%d_%H%M")
        output_dir = f"./outputs/{self.exp_name}_{timestring}"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        test_data = self.target.sample(state.x_t.shape[:-1])
        save_dict = {
            "test_data": test_data.detach().cpu(),
            "samples": state.x_t.detach().cpu(),
            "weights": state.weight_t.detach().cpu(),
        }
        torch.save(save_dict, os.path.join(output_dir, f"samples.pt"))
        OmegaConf.save(self.cfg, os.path.join(output_dir, f"config.yaml"))

