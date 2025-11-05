import torch
from torch.distributions import Normal


class Noiser:
    
    def sigma_t(self, t):
        raise NotImplementedError()
    
    def alpha_t(self, t):
        raise NotImplementedError()
    
    def forward(self, xt, t, tp):
        # return a distribution of the transition kernel p(xt+1 | xt, t)
        raise NotImplementedError()
    
    def sample_xt_given_x0(self, x0, t):
        alpha_t = self.alpha_t(t)
        sigma_t = self.sigma_t(t)
        return alpha_t * x0 + sigma_t * torch.randn_like(x0)
    
    def log_prob_xt_given_x0(self, xt, x0, t):
        alpha_t = self.alpha_t(t)
        sigma_t = self.sigma_t(t)
        return Normal(alpha_t * x0, sigma_t).log_prob(xt)
        
    def get_score_from_conditional_mean(self, conditional_mean, xt, t):
        assert conditional_mean.shape == xt.shape
        assert xt.shape[:-1] == t.shape[:-1]
        
        alpha_t = self.alpha_t(t)
        sigma_t = self.sigma_t(t)
        score = (alpha_t * conditional_mean - xt) / sigma_t**2
        
        return score
    
    def get_conditional_mean_from_score(self, score, xt, t):
        assert score.shape == xt.shape
        assert xt.shape[:-1] == t.shape[:-1]
        
        alpha_t = self.alpha_t(t)
        sigma_t = self.sigma_t(t)
        conditional_mean = (xt + sigma_t**2 * score) / alpha_t
        
        return conditional_mean
    
    def get_conditional_mean_from_noise(self, noise, xt, t):
        # xt = alpha_t * x0 + sigma_t * noise
        assert xt.shape[-1] == noise.shape[-1]
        assert xt.shape[:-1] == t.shape[:-1]
        
        alpha_t = self.alpha_t(t)
        sigma_t = self.sigma_t(t)
        
        conditional_mean = (xt - sigma_t * noise) / alpha_t
        return conditional_mean

    def get_score_from_noise(self, noise, xt, t):
        assert noise.shape == xt.shape
        assert xt.shape[:-1] == t.shape[:-1]
        
        sigma_t = self.sigma_t(t)
        score = -noise / sigma_t
        return score
    
    def get_noise_from_conditional_mean(self, conditional_mean, xt, t):
        # xt = alpha_t * x0 + sigma_t * noise
        assert xt.shape[:-1] == t.shape[:-1]
        
        alpha_t = self.alpha_t(t)
        sigma_t = self.sigma_t(t)
        noise = (xt - alpha_t * conditional_mean) / sigma_t
        return noise
    
    def get_noise_from_score(self, score, xt, t):
        assert score.shape == xt.shape
        assert xt.shape[:-1] == t.shape[:-1]
        
        sigma_t = self.sigma_t(t)
        noise = -sigma_t * score
        return noise
    
    def get_snr(self, t, epsilon=0.0):
        alpha_t = self.alpha_t(t)
        sigma_t = self.sigma_t(t)
        return alpha_t**2 / (sigma_t**2+epsilon)
    
    def get_log_snr(self, t, epsilon=0.0):
        return torch.log(self.get_snr(t, epsilon=epsilon))
    
    def get_inverse_snr(self, t, epsilon=0.0): 
        alpha_t = self.alpha_t(t)
        sigma_t = self.sigma_t(t)
        return alpha_t**2 / (sigma_t**2+epsilon)
    
    def get_dlogsnr_dt(self, t):
        # let lambda_t = log (alpha_t**2 / sigma_t**2)
        # d lambda_t / dt = 1/2 * (alpha_t' / alpha_t - sigma_t' / sigma_t)
        alpha_t = self.alpha_t(t)
        sigma_t = self.sigma_t(t)
        alpha_t_derivative = self.get_alpha_t_derivative(t)
        sigma_t_derivative = self.get_sigma_t_derivative(t)
        return 0.5 * (alpha_t_derivative / alpha_t - sigma_t_derivative / sigma_t)
    
    def get_alpha_t_derivative(self, t):
        raise NotImplementedError()
    
    def get_sigma_t_derivative(self, t):
        raise NotImplementedError()
        


class VPNoiser(Noiser):
    
    def __init__(self, b_min: float, b_max: float, **kwargs):
        super().__init__()
        self.b_min = b_min  # Set b_min and b_max for b(t)
        self.b_max = b_max

        self.prior = Normal(0, 1)
        
    def b(self, t):
        """Compute b(t) as a linear interpolation between b_min and b_max."""
        return self.b_min + t * (self.b_max - self.b_min)

    def b_bar(self, t):
        # compute the integral \int_0^t b(s) ds, where b(s) is a linear function of s
        return t * self.b_min + 0.5 * (self.b_max - self.b_min) * t**2 
    
    # compute the coefficients, alpha and sigma, for the perturbation kernel p(x_t | x_0) = N(x_t | alpha_t * x_0, sigma_t^2)
    def sigma_t(self, t):
        return torch.sqrt(1 - torch.exp(- self.b_bar(t)))
    
    def alpha_t(self, t):
        return torch.exp(-0.5 * self.b_bar(t))
    
    def f(self, x_t, t):
        b_t = self.b(t)
        return -0.5 * b_t * x_t

    def g(self, t):
        b_t = self.b(t)
        return torch.sqrt(b_t)

    def _get_b_bar_derivative(self, t):
        return self.b_min + (self.b_max - self.b_min) * t
    
    def get_alpha_t_derivative(self, t):
        alpha_t = self.alpha_t(t)
        b_bar_derivative = self._get_b_bar_derivative(t)
        return alpha_t * (-0.5*b_bar_derivative)
    
    def get_sigma_t_derivative(self, t):
        sigma_t = self.sigma_t(t)
        b_bar_derivative = self._get_b_bar_derivative(t)
        return 0.5 * torch.exp(-self.b_bar(t)) * b_bar_derivative/ sigma_t
    
    def forward(self, xt, t, tp):
        assert torch.all(tp > t), f"tp should be greater than t, but got t={t} and tp={tp}"
        # Return mean and std of the transition kernel p(xt+1 | xt, t)
        alpha_t = self.alpha_t(t)
        alpha_tp = self.alpha_t(tp)
        
        A = alpha_tp / alpha_t
        std = torch.sqrt(1- A**2)
        mean = A*xt
        return mean, std
    
    def forward_logprob(self, xtp, tp, xt, t):
        mean, std = self.forward(xt, t, tp)
        return Normal(mean, std).log_prob(xtp)
    

class VENoiser(Noiser):
    def __init__(self, sigma_min: float, sigma_max: float, **kwargs):
        super().__init__()
        self.sigma_min = torch.tensor(sigma_min)
        self.sigma_max = torch.tensor(sigma_max)
        self.sigma_diff = self.sigma_max / self.sigma_min
        self.log_sigma_diff = torch.log(self.sigma_diff)  # Pre-compute this

        self.prior = Normal(0, self.sigma_max)


    def g(self, t):
        """
        Compute g(t) according to Eq 192 in the paper.
        g(t) = sigma_min * sigma_d^t * sqrt(2 * log(sigma_d))
        where sigma_d = sigma_max / sigma_min
        """
        return self.sigma_min * (self.sigma_diff**t) * ((2 * self.log_sigma_diff) ** 0.5)

    def sigma_t(self, t):
        return self.sigma_min * (((self.sigma_diff ** (2 * t)) - 1) ** 0.5)
    
    def alpha_t(self, t):
        return torch.ones_like(t)

    def get_alpha_t_derivative(self, t):
        return torch.zeros_like(t)

    def get_sigma_t_derivative(self, t):
        sigma_t = self.sigma_t(t)
        dh_dt = 2 * self.sigma_min**2 * self.sigma_diff**(2*t) * self.log_sigma_diff
        return 0.5 * dh_dt / sigma_t

    def f(self, x_t, t):
        return torch.zeros_like(x_t)


class VENoiser2(Noiser):
    def __init__(self, sigma_min: float, sigma_max: float, **kwargs):
        super().__init__()
        self.sigma_min = torch.tensor(sigma_min, dtype=torch.float32)
        self.sigma_max = torch.tensor(sigma_max, dtype=torch.float32)
        self.prior = Normal(0, self.sigma_max)

    def f(self, x_t, t):
        return torch.zeros_like(x_t)
    
    def g(self, t):
        return torch.sqrt(2*t)
    
    def alpha_t(self, t):
        return torch.ones_like(t)
    
    def sigma_t(self, t):
        return t
