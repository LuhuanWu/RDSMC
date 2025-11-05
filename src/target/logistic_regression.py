# Importaed from SLIPS repo
import torch
from torch.distributions.utils import probs_to_logits
from torch.nn.functional import binary_cross_entropy_with_logits
import pickle
import os

# Logistic Regression

class _LogisticRegression:

    def __init__(self, X, y, use_intercept=True, intercept_scale=2.5, threshold=1e-8):    
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.X = X.float().to(device)
        self.y = y.float().to(device).flatten()
        
        self.dimensionality = self.X.shape[-1] # dim of params
        
        self.threshold = threshold
        # Priors
        self.weights_prior = torch.distributions.Independent(
            base_distribution=torch.distributions.Normal(
                loc=torch.zeros((self.dimensionality,), device=device),
                scale=torch.ones((self.dimensionality,), device=device)
            ), reinterpreted_batch_ndims=1)
        self.use_intercept = use_intercept
        if use_intercept:
            self.dimensionality += 1 # considering intercept
            self.intercept_prior = torch.distributions.Normal(
                loc=torch.tensor(0.0).to(device),
                scale=torch.tensor(intercept_scale).to(device)
            )

    def log_prob(self, params):
        # Ensure the shape of the params
        # params: (*batch_shape, dim)
        batch_shape = params.shape[:-1]
        params = params.reshape((-1, params.shape[-1])) # (bsz, dim)
        # Unpack the parameters
        if self.use_intercept:
            weights, intercept = params[..., :-1], params[..., -1]
        else:
            weights = params
        # Compute the prior
        prior_log_prob = self.weights_prior.log_prob(weights)
        if self.use_intercept:
            prior_log_prob += self.intercept_prior.log_prob(intercept)
            # Compute the likelihood
            probs = torch.special.expit(torch.matmul(self.X, weights.T).T+ intercept.unsqueeze(-1))
        else:
            # likelihood
            probs = torch.special.expit(torch.matmul(self.X, weights.T).T)
    
        probs = torch.clip(probs, self.threshold, 1.0 - self.threshold)
        logits = probs_to_logits(probs, is_binary=True) # (bsz, n_data)
        log_prob = - \
            binary_cross_entropy_with_logits(logits, self.y.unsqueeze(
                0).expand((logits.shape[0], -1)), reduction="none").sum(dim=-1) # (bsz,)
        joint_log_prob = log_prob + prior_log_prob
        joint_log_prob = joint_log_prob.reshape(batch_shape) # batch_shape
        return joint_log_prob
    
    def compute_lppd(self, params, params_weights=None):
        # Log pointwise predictive density
        # if weights is None, compute log 1/N sum_{i=1}^N p(y | x, theta_i)
        # otherwise, compute log sum_{i=1}^N p(y | x, theta_i) w_i / (sum w_i)
        # note that weights may not be normalized
        
        # Ensure the shape of the params
        # params: (bsz, dim)
        assert params.ndim == 2, f"Params must be a 2D tensor, but got params.shape={params.shape}"
        bsz = params.shape[0]

        # Unpack the parameters
        if self.use_intercept:
            weights, intercept = params[..., :-1], params[..., -1]
        else:
            weights = params
        
        # Compute the likelihood
        if self.use_intercept:
            probs = torch.special.expit(torch.matmul(self.X, weights.T).T+ intercept.unsqueeze(-1))
        else:
            probs = torch.special.expit(torch.matmul(self.X, weights.T).T)
    
        probs = torch.clip(probs, self.threshold, 1.0 - self.threshold)
        logits = probs_to_logits(probs, is_binary=True)
        log_prob = - \
            binary_cross_entropy_with_logits(logits, self.y.unsqueeze(
                0).expand((logits.shape[0], -1)), reduction="none") # (bsz, n_data)
        
        if params_weights is not None:
            assert params_weights.shape == (bsz,), \
                f"params_weights must have shape ({bsz},), but got params_weights.shape={weights.shape}"
            log_w = torch.log(params_weights + 1e-8)
            log_w = log_w - torch.logsumexp(log_w, dim=0, keepdim=True) # (bsz,)
            log_prob = log_prob + log_w.unsqueeze(-1) # (bsz, n_data)
        else:
            log_prob = log_prob - torch.log(bsz*torch.ones((bsz, 1), device=log_prob.device)) # (bsz, n_data)
            
        lppd = torch.logsumexp(log_prob, dim=0) # (n_data,)
        assert lppd.ndim == 1, f"lppd must be a 1D tensor, but got lppd.shape={lppd.shape}"
        lppd = lppd.sum()        
        return lppd


class LogisticRegression:
    
    def __init__(self, dataset_path, use_intercept=True, intercept_scale=2.5, threshold=1e-8):
        # Resolve dataset path - handle relative paths correctly
        # When run.py is executed from experiments/, the path should be relative to experiments/
        if not os.path.isabs(dataset_path):
            # First try the path as-is (in case we're already in the right directory)
            if os.path.exists(dataset_path):
                pass  # Path is already correct
            # Try relative to experiments/ directory (where run.py is executed from)
            elif os.path.exists(os.path.join("experiments", dataset_path)):
                dataset_path = os.path.join("experiments", dataset_path)
            # Try relative to parent directory (old behavior for backward compatibility)
            elif os.path.exists(os.path.join("../", dataset_path)):
                dataset_path = os.path.join("../", dataset_path)
            else:
                # If none of the above work, raise a helpful error
                raise FileNotFoundError(
                    f"Could not find dataset file: {dataset_path}\n"
                    f"Tried:\n"
                    f"  - {dataset_path}\n"
                    f"  - {os.path.join('experiments', dataset_path)}\n"
                    f"  - {os.path.join('../', dataset_path)}\n"
                    f"Current working directory: {os.getcwd()}"
                )
        with open(dataset_path, 'rb') as f:
            d = pickle.load(f)
            X, y = d['X_train'], d['y_train']
            X_val, y_val = d['X_val'], d['y_val']
            X_test, y_test = d['X_test'], d['y_test']

        self.train_model = _LogisticRegression(X, y, use_intercept, intercept_scale, threshold)
        self.val_model = _LogisticRegression(X_val, y_val, use_intercept, intercept_scale, threshold)
        self.test_model = _LogisticRegression(X_test, y_test, use_intercept, intercept_scale, threshold)

        self.name = 'logistic-regression'
        self.is_molecule = False
        
        self.dimensionality = X.shape[-1] # dim of params
        if use_intercept:
            self.dimensionality += 1

        # setup approximate target scale
        R = 2.5
        tau = 0.0
        self.scale_approx = torch.sqrt(torch.tensor(R**2 + tau**2, device=self.train_model.X.device))
        
    def log_prob(self, params):
        return self.train_model.log_prob(params)
    
    def val_log_prob(self, params):
        return self.val_model.log_prob(params)
    
    def test_log_prob(self, params):
        return self.test_model.log_prob(params)
    
    def val_lppd(self, params, params_weights=None):
        return self.val_model.compute_lppd(params, params_weights)
    
    def test_lppd(self, params, params_weights=None):
        return self.test_model.compute_lppd(params, params_weights)
    
    def sample(self, shape):
        return None