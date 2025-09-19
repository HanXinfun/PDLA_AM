import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import calculate_prior

class PDLALoss(nn.Module):
    def __init__(
        self,
        num_classes,
        img_max = None,
        prior = None,
        prior_txt = None,
        tau = 1.0,
        sigma = 1.0,
        alpha = 1.0,
        lam = 1.0,
        noise_type = 'gaussian',
        epsilon = 1e-7,
        reverse = False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.tau = tau
        self.sigma = sigma
        self.alpha = alpha
        self.lam = lam
        self.noise_type = noise_type
        self.epsilon = epsilon

        img_num_per_cls = calculate_prior(
            num_classes, img_max, prior, prior_txt, reverse, return_num=True
        ).float()
        pi_s = img_num_per_cls / img_num_per_cls.sum()

        n_max = img_num_per_cls.max()
        delta = torch.log(n_max + epsilon) - torch.log(img_num_per_cls + epsilon)

        p_t = pi_s.clone()
        p_t = p_t / (p_t.sum() + epsilon)

        # register buffers
        self.register_buffer('img_num_per_cls', img_num_per_cls)
        self.register_buffer('pi_s', pi_s)
        self.register_buffer('delta', delta)
        self.register_buffer('p_t', p_t)

    def add_cloud_noise(self, logits):
        if not self.training:
            return logits

        if self.noise_type == 'gaussian':
            noise = torch.randn_like(logits)
        elif self.noise_type == 'uniform':
            noise = (torch.rand_like(logits) - 0.5) * 2.0
        else:
            raise ValueError(f"Unknown noise type: {self.noise_type}")

        noise = -noise.abs()  # ensure negative perturbation
        # scale per-class
        return logits + noise * self.delta.unsqueeze(0) * self.sigma

    def dv_regularization(self, clouded_logits, labels):
        N, C = clouded_logits.size()
        dv = torch.zeros(C, device=clouded_logits.device)

        # precompute weighted exp for denominator
        # weight correction = (1/C) / pi_s[y_i]
        weight_corr = (1.0 / C) / (self.pi_s[labels] + self.epsilon)
        exp_logits = torch.exp(clouded_logits)
        denom_terms = exp_logits * weight_corr.unsqueeze(1)  # [N, C]
        # batch estimates
        denom = denom_terms.mean(dim=0)  # [C]

        # for each class j
        for j in range(C):
            mask = (labels == j)
            if mask.sum() == 0:
                continue
            pos_mean = clouded_logits[mask, j].mean()
            log_d = torch.log(denom[j] + self.epsilon)
            dv[j] = -pos_mean + log_d + self.lam * log_d * log_d

        # weight by source prior
        return (self.pi_s * dv).sum()

    def forward(self, logits, labels):
        clouded = self.add_cloud_noise(logits)
        L_dv = self.dv_regularization(clouded, labels)
        adjusted = clouded + self.tau * torch.log(self.p_t.unsqueeze(0) + self.epsilon)
        L_ce = F.cross_entropy(adjusted, labels)
        return L_ce + self.alpha * L_dv


def create_loss(
    num_classes,
    img_max = None,
    prior = None,
    prior_txt = None,
    tau = 1.0,
    sigma = 1.0,
    alpha = 1.0,
    lam = 1.0,
    noise_type = 'gaussian',
    reverse = False,
    epsilon = 1e-7,
):
    print(f'Creating PDLA Loss (tau={tau}, sigma={sigma}, alpha={alpha}, lam={lam})...')
    return PDLALoss(
        num_classes=num_classes,
        img_max=img_max,
        prior=prior,
        prior_txt=prior_txt,
        tau=tau,
        sigma=sigma,
        alpha=alpha,
        lam=lam,
        noise_type=noise_type,
        reverse=reverse,
        epsilon=epsilon
    )
