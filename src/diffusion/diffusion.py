from torch import nn
import torch
from torch import distributions
from rdsmc.utils.hmc import hmc_step, MomentumDist
from rdsmc.utils.utils import check_can_broadcast
from diffusion.noiser import Noiser
from rdsmc.utils.clipper import clip_scores
from rdsmc.utils.e3_data_utils import remove_mean
from diffusion.cnf import CNF
from typing import Optional, Any


class Denoiser(nn.Module):
    """Denoiser Module."""

    def __init__(
        self,
        noiser: Noiser,
        prior: Optional[distributions.Distribution] = None,
        variational_posterior: Optional[nn.Module] = None,
        score_network: Optional[nn.Module] = None,
        device: torch.device = None,
        cfg: Optional[Any] = None,  
    ) -> None:
        super().__init__()
        self.noiser = noiser
        self.prior = prior
        self.variational_posterior = variational_posterior
        self.score_network = score_network
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.cfg = cfg
        # self.parameterization = self.variational_posterior.parameterization
        if self.variational_posterior is not None:
            self.parameterization = self.variational_posterior.parameterization
        elif self.score_network is not None:
            self.parameterization = self.score_network.parameterization

        if self.cfg.target.is_molecule:
            self.n_spatial_dim = self.cfg.target.dimensionality // self.cfg.target.n_particles
            self.process = lambda x: remove_mean(x, n_particles=self.cfg.target.n_particles, n_dimensions=self.n_spatial_dim)
            
        # create associated CNF
        def vector_field(t, xt):
            if isinstance(t, float):
                t = torch.ones(*xt.shape[:-1], 1).to(xt.device) * t
            elif isinstance(t, torch.Tensor):
                if t.shape == () or t.shape == (1,):
                    t = t.expand(*xt.shape[:-1], 1)
                else:
                    assert t.shape == xt.shape[:-1] + (1,), f"t.shape={t.shape}, xt.shape={xt.shape}"
            else:
                raise ValueError('t must be a float or a torch.Tensor')
            
            f = self.noiser.f(xt, t)
            g = self.noiser.g(t)
            score = self.get_score(xt, t)
            v = f - 0.5 * g**2 * score
            return v
        self.cnf = CNF(vecfield=vector_field, use_exact_likelihood=True, 
                       method=cfg.cnf.method, 
                       num_steps=cfg.cnf.num_steps, 
                       max_steps_till_fallback=cfg.cnf.max_steps_till_fallback)
        
    def log_prob(self, samples, nugget=0.05):
        # run CNF from t=0 to 1 to compute dlogp
        
        x0 = samples.to(self.device)
        out = self.cnf.integrate(x0, start_time=nugget, end_time=1, return_dlogp=True)[-1]
        
        # check nan
        if torch.isnan(out).any():
            raise ValueError("NaN detected in CNF sampling")
        
        x1 = out[..., :-1]
        dlogp = out[..., -1]
        
        logp_x1 = self.prior.log_prob(x1)
        assert logp_x1.shape == dlogp.shape, \
            f"logp_x0.shape={logp_x1.shape}, dlogp.shape={dlogp.shape}"
        
        logp_x0 = logp_x1 - dlogp
        return logp_x0

    def get_score(self, xt, t):
        # return prediction of score at xt: \nabla_{xt} log p(xt)
        if self.variational_posterior is not None:
            score = self.variational_posterior.get_score(self.noiser, xt, t)
        elif self.score_network is not None:
            # Use the score network to compute the score
            score = self.score_network.get_score(self.noiser, xt, t)
        return score
    
    def get_conditional_mean(self, xt, t):
        if self.score_network is not None:
            return self.score_network.get_conditional_mean(self.noiser, xt, t)
        raise NotImplementedError("Conditional mean is not implemented for this denoiser")

    def get_noise(self, xt, t):
        if self.variational_posterior is not None:
            noise = self.variational_posterior.get_noise(self.noiser, xt, t)
        elif self.score_network is not None:
            noise = self.score_network.get_noise(self.noiser, xt, t)
        return noise

    def forward(
        self,
        x_t,
        t,
        **kwargs,
    ) -> distributions.Normal:
        """Estimate of :math:`p(x + f(x,t)dt \\mid x_t)`."""

        g_t = self.noiser.g(t) 
        step_size = torch.as_tensor(0.001)
        noise_scale = g_t * torch.sqrt(step_size)
        
        score = self.get_score(x_t, t)
        drift = self.noiser.f(x_t, t) - g_t ** 2 * score

        # Denoising estimate of x + f(x, t)dt
        loc = x_t - drift * step_size.view(-1, 1)
        scale = noise_scale.view(-1, 1) 

        return distributions.Normal(loc=loc, scale=scale, validate_args=False)

    def loss(self, x, t, reduce=True, **kwargs):
        assert x.shape[:-1] == t.shape[:-1]
        alpha_t = self.noiser.alpha_t(t)
        sigma_t = self.noiser.sigma_t(t)
        
        mean = alpha_t * x
        std = sigma_t + 1e-4  # Increased epsilon
        
        z = torch.randn_like(x)

        if self.cfg.target.is_molecule: # make sure score is centered at 0
            z = self.process(z)

        x_t = mean + std * z
        
        if self.cfg.target.is_molecule: # make sure score is centered at 0
            x_t = self.process(x_t)

        true_score = -z / std  # Avoid division by std^2
        score = self.get_score(x_t, t)

        # Multiply squared error by std^2 to prevent large losses when std is small
        if reduce:
            loss = torch.mean((std ** 2) * torch.square(score - true_score))
            return loss
        return torch.mean((score - true_score) ** 2, dim=-1) # averaged over dimensions


class DiffusionSampler:

    """Generate samples from a diffusion model given a denoiser / estimate of the score."""

    def __init__(self, denoiser, prior, cfg) -> None:
        #super().__init__(*args, **kwargs)

        self.denoiser = denoiser
        self.prior = prior     
        self.cfg = cfg

        if self.cfg.target.is_molecule:
            n_dimensions = self.cfg.target.dimensionality // self.cfg.target.n_particles
            self.process = lambda x: remove_mean(x, n_particles=self.cfg.target.n_particles, n_dimensions=n_dimensions)
        
    @torch.no_grad()
    def forward(
        self, 
        x_t,
        time_steps,
        return_trace=True,
        return_denoising_prediction_trace=False
    ) -> torch.Tensor:
        """Simulate reverse process from :math:`t = 1` to :math:`0`."""

        if return_trace:
            x_trace = torch.empty(len(time_steps), *x_t.shape)
            x_trace[0] = x_t.cpu()
        if return_denoising_prediction_trace:
            denoising_prediction_trace = torch.empty(len(time_steps), *x_t.shape)

        for i, (t, s) in enumerate(time_steps.unfold(-1, 2, 1)): # t>s
            x_t = self.step(x_t, t.to(x_t.device), s.to(x_t.device), return_denoising_prediction=return_denoising_prediction_trace)
            if return_denoising_prediction_trace:
                x_t, denoising_prediction = x_t
                denoising_prediction_trace[i+1] = denoising_prediction.cpu()
            if return_trace:
                x_trace[i+1] = x_t.cpu()
        
        extra_ouptut = {}
        if return_trace:
            extra_ouptut["x_trace"] = x_trace
        
        if return_denoising_prediction_trace:
            extra_ouptut["denoising_prediction_trace"] = denoising_prediction_trace
        if len(extra_ouptut) == 0:
            return x_t
        return x_t, extra_ouptut

    def step(self, x_t, t, s, return_denoising_prediction=False):
        # step size
        step_size = t - s
        assert torch.all(step_size > 0), step_size

        t_input = t.expand(*x_t.shape[:-1], 1)
        score = self.denoiser.get_score(x_t, t_input)

        # by the reverse process formula
        g_t = self.denoiser.noiser.g(t)
        f_t = self.denoiser.noiser.f(x_t, t)
        drift = f_t - g_t**2 * score
        noise_scale = g_t * torch.sqrt(step_size)
        
        e = torch.randn_like(x_t) 

        if self.cfg.target.is_molecule:
            e = self.process(e)

        x_s = x_t - drift * step_size + noise_scale * e

        if self.cfg.target.is_molecule:
            x_s = self.process(x_s)

        if return_denoising_prediction:
            denoising_prediction = self.denoiser.noiser.get_conditional_mean_from_score(score, x_t, t_input)
            return x_s, denoising_prediction
        return x_s

    @torch.no_grad()
    def sample(self, time_steps, sample_shape, 
               return_trace=False, 
               return_denoising_prediction_trace=False):        
        # Draw samples from prior
        x_1 = self.prior.sample(sample_shape)

        # remove mean in the prior
        if self.cfg.target.is_molecule:
            x_1 = self.process(x_1)

        # Simulate reverse process
        return self.forward(x_1, time_steps, return_trace=return_trace, return_denoising_prediction_trace=return_denoising_prediction_trace)
    
    def forward_sample(self, x0, time_steps):
        # forward sampling the diffusion chain
        # dxt = f(xt, t) dt + g(t) dWt
        # assume time_steps are from 0 to 1
        
        x_trace = torch.empty(len(time_steps), *x0.shape)
        xs = x0
        x_trace[0] = x0
        for i, (s, t) in enumerate(time_steps.unfold(-1, 2, 1)):
            assert torch.all(t > s), f"t: {t}, s: {s}"
            ft = self.denoiser.noiser.f(xs, t)
            gt = self.denoiser.noiser.g(t)

            e = torch.randn_like(xs)
            if self.cfg.target.is_molecule:
                e = self.process(e)
            
            xt = xs + ft * (t - s) + gt * torch.randn_like(xs) * torch.sqrt(t - s)

            if self.cfg.target.is_molecule:
                xt = self.process(xt)
            
            x_trace[i+1] = xt
            xs = xt
            
        return

    def forward_marginal_sample(self, x0, t):
        # generate marginal samples from p(xt|x0)
        check_can_broadcast(x0.shape, t.shape)
        
        alpha_t = self.denoiser.noiser.alpha_t(t)
        sigma_t = self.denoiser.noiser.sigma_t(t)

        e = torch.randn_like(x0)
        if self.cfg.target.is_molecule:
            e = self.process(e)

        xt = alpha_t * x0 + sigma_t * e

        return xt
    
    @torch.no_grad()
    def cnf_sample(self, batch_shape, return_logp=True):
        # run CNF from t=1 to 0
        x1 = self.prior.sample(batch_shape)
        out = self.denoiser.cnf.integrate(x1, start_time=1, end_time=0, return_dlogp=return_logp)[-1]
        if return_logp:     
            x0 = out[..., :-1]
            dlogp = out[..., -1]
            
            logp_x1 = self.prior.log_prob(x1)
            assert logp_x1.shape == x1.shape[:-1], \
                f"logp_init.shape={logp_x1.shape}, x_init.shape={x1.shape}"    
            logp_x0 = logp_x1 + dlogp
            return x0, logp_x0
        return out
