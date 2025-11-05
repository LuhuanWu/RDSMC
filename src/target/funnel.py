# Neal's Funnel

import torch
import math

"""
Funnel is given by p(x_{1:10}) = N(x_1; 0, \sigma^2)N(x_{2:10}; 0, exp(x1)I_9) 
"""


# Normal random variable log-likelihood
sqrt_two_pi = math.sqrt(2 * math.pi)


def log_prob_normal(t, loc, scale):
    return -0.5 * torch.square((t - loc) / scale) - torch.log(scale * sqrt_two_pi)


class Funnel(torch.distributions.Distribution):

    arg_constraints = {
        'dimentionality': torch.distributions.constraints.nonnegative_integer,
        'a': torch.distributions.constraints.positive,
        'b': torch.distributions.constraints.positive
    }
    support = torch.distributions.constraints.real_vector
    has_rsample = True

    def __init__(self, dimensionality, a=9.0, b=1.0, validate_args=False, val_seed=0, val_data_size=4096):
        self.a = a
        self.sqrt_a = math.sqrt(self.a)
        self.b = b
        self.dimensionality = dimensionality
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.torch_sqrt_a = torch.tensor(self.sqrt_a).to(self.device)

        self.is_molecule = False
        self.name = 'funnel'
        super(Funnel, self).__init__(validate_args=validate_args)
        
        
        torch.manual_seed(val_seed)
        self.val_data = self.sample((val_data_size, ))
        self.test_data = self.sample((val_data_size, ))

        # set approximate target scale
        R = 2.12
        tau = 0.0
        self.scale_approx = torch.sqrt(torch.tensor(R**2 + tau**2, device=self.device))
    
    @property
    def log_Z(self):
        return 0.0

    def to(self, device):
        self.device = device
        self.torch_sqrt_a = torch.tensor(self.sqrt_a).to(device)
        return self

    def rsample(self, sample_shape=torch.Size()):
        z = self.sqrt_a * torch.randn((*sample_shape, 1))
        x = torch.exp(self.b * z / 2) * torch.randn((*sample_shape, self.dimensionality - 1))
        return torch.concat((z, x), dim=-1).to(self.device)

    def log_prob(self, value):
        return log_prob_normal(value[..., 0], 0, self.torch_sqrt_a) \
            + torch.sum(log_prob_normal(value[..., 1:], 0,
                        torch.unsqueeze(torch.exp(self.b * value[..., 0] / 2), dim=-1)), dim=-1)