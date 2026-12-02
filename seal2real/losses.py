"""Paper equations, one function per equation.

This module is deliberately **dependency-free** (torch only) so that every
equation in the paper can be unit-tested without Stable Diffusion weights,
without `diffusers`, and without a GPU.

Paper
-----
Seal2Real: Prompt Prior Learning on Diffusion Model for Unsupervised
Document Seal Data Generation and Realisation (arXiv:2310.00546)

  Eq.1  L_prompts = E[min_{T_r} |SD(I_r, t_r, T_r) - e_r|^2]
                  + E[min_{T_f} |SD(I_s, t_f, T_f) - e_f|^2]      (p.9)
  Eq.2  L_UNet    = same two terms, minimised over theta, prompts fixed (p.9)
  Eq.3  L_prior   = E[min_phi |SD(f_phi(I_s), t_r, T_r) - e_r|^2]    (p.10)
  Eq.4  L_content = sum_{l=0..4} a_l ||Phi^l(I_f) - Phi^l(I_s)||_2   (p.10)
  Eq.5  L_forger  = L_prior + w * L_content                          (p.11)
  Eq.6  L_adv     = E[min_{T_f,theta} |SD(I_r, t_f, T_f) - e_r|^2]
                  + E[min_phi     |SD(f_phi(I_s), t_f, T_f) - e_f|^2] (p.11)

Injected dependencies
---------------------
predict  : callable ``(image, embedding, t) -> (eps_hat, eps_target)``
           ``image``  [B,3,H,W] in [-1,1]
           ``embedding`` either [1,L,D] (shared) or [B,L,D]
           ``t``      [B] integer timesteps
           Returns the predicted noise and the *exact* noise that was added,
           so the target always matches the corruption actually applied.  This
           matters because the Stable Diffusion predictor works in VAE latent
           space, where the noise tensor has a different shape than the image.
sample_t : callable ``(batch_size) -> LongTensor[B]``
features : callable ``(x) -> list[Tensor]`` (multi-layer VGG extractor)
"""
from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

import torch
import torch.nn.functional as F

# (image, embedding, t) -> (eps_hat, eps_target)
NoisePredict = Callable[[torch.Tensor, torch.Tensor, torch.Tensor],
                        Tuple[torch.Tensor, torch.Tensor]]
TSampler = Callable[[int], torch.Tensor]
FeatureFn = Callable[[torch.Tensor], List[torch.Tensor]]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def make_t_sampler(num_train_timesteps: int = 1000,
                   device: torch.device | str | None = None,
                   generator: torch.Generator | None = None) -> TSampler:
    """Uniform timestep sampler used by every expectation in Eq.1-Eq.6."""

    def sample(batch_size: int) -> torch.Tensor:
        return torch.randint(0, num_train_timesteps, (batch_size,),
                             device=device, generator=generator)

    return sample


def _mse_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error, averaged over every non-batch dimension."""
    return F.mse_loss(pred, target, reduction="none").flatten(1).mean(dim=1)


def _scalar(loss: torch.Tensor) -> torch.Tensor:
    return loss.mean()


# ---------------------------------------------------------------------------
# Eq.1 -- prompt learning (U-Net theta frozen)
# ---------------------------------------------------------------------------

def eq1_prompt_loss(predict: NoisePredict,
                    I_r: torch.Tensor, T_r: torch.Tensor,
                    I_s: torch.Tensor, T_f: torch.Tensor,
                    sample_t: TSampler) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eq.1.  Optimises the two prompt embeddings, theta frozen.

    Returns ``(total, loss_real, loss_fake)``; the two parts are detached
    copies for logging only.
    """
    t_r = sample_t(I_r.shape[0])
    t_f = sample_t(I_s.shape[0])
    eps_hat_r, eps_r = predict(I_r, T_r, t_r)   # SD_theta(I_r, t_r, T_r)
    eps_hat_f, eps_f = predict(I_s, T_f, t_f)   # SD_theta(I_s, t_f, T_f)
    loss_real = _scalar(_mse_per_sample(eps_hat_r, eps_r))
    loss_fake = _scalar(_mse_per_sample(eps_hat_f, eps_f))
    return loss_real + loss_fake, loss_real.detach(), loss_fake.detach()


# ---------------------------------------------------------------------------
# Eq.2 -- U-Net fine-tuning (prompts fixed)
# ---------------------------------------------------------------------------

def eq2_unet_loss(predict: NoisePredict,
                  I_r: torch.Tensor, T_r: torch.Tensor,
                  I_s: torch.Tensor, T_f: torch.Tensor,
                  sample_t: TSampler) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eq.2.  Same two terms as Eq.1 but minimised over theta.

    The prompt embeddings are detached so that this step can only move the
    U-Net, exactly as the paper separates Eq.1 from Eq.2.
    """
    return eq1_prompt_loss(predict, I_r, T_r.detach(), I_s, T_f.detach(), sample_t)


# ---------------------------------------------------------------------------
# Eq.3 -- prompt prior on the forged image
# ---------------------------------------------------------------------------

def eq3_prior_loss(predict: NoisePredict,
                   forged: torch.Tensor, T_r: torch.Tensor,
                   sample_t: TSampler) -> torch.Tensor:
    """Eq.3  L_prior: the forged image must look real to the learned prior.

    Timesteps follow the *real* branch distribution (``t_r``).
    """
    t = sample_t(forged.shape[0])
    eps_hat, eps = predict(forged, T_r, t)
    return _scalar(_mse_per_sample(eps_hat, eps))


# ---------------------------------------------------------------------------
# Eq.4 -- content / perceptual loss (VGG, 5 layers)
# ---------------------------------------------------------------------------

def eq4_content_loss(features: FeatureFn,
                     forged: torch.Tensor,
                     I_s: torch.Tensor,
                     layer_weights: Sequence[float]) -> torch.Tensor:
    """Eq.4  L_content = sum_l a_l * ||Phi^l(I_f) - Phi^l(I_s)||_2.

    ``features`` must return one feature map per entry of ``layer_weights``
    in the same order.  The paper writes an (un-squared) L2 norm, so we take
    ``norm(dim=features).mean()`` per layer rather than an MSE.
    """
    feats_f = features(forged)
    feats_s = features(I_s.detach())
    if len(feats_f) != len(layer_weights):
        raise ValueError(
            f"feature extractor returned {len(feats_f)} maps but "
            f"{len(layer_weights)} weights were given")
    total = forged.new_zeros(())
    for weight, f_f, f_s in zip(layer_weights, feats_f, feats_s):
        total = total + float(weight) * (f_f - f_s).flatten(1).norm(dim=1).mean()
    return total


# ---------------------------------------------------------------------------
# Eq.5 -- the forger objective
# ---------------------------------------------------------------------------

def eq5_forger_loss(l_prior: torch.Tensor,
                    l_content: torch.Tensor,
                    w: float) -> torch.Tensor:
    """Eq.5  L_forger = L_prior + w * L_content."""
    return l_prior + float(w) * l_content


# ---------------------------------------------------------------------------
# Eq.6 -- alternating adversarial training
# ---------------------------------------------------------------------------

def eq6_adv_discriminator_loss(predict: NoisePredict,
                               I_r: torch.Tensor,
                               T_f: torch.Tensor,
                               sample_t: TSampler) -> torch.Tensor:
    """Eq.6, first term.  Minimised over the **fake prompt** ``T_f`` and theta.

    A real image must be explained by the fake prompt just as well as the real
    one is -- this is what keeps the fake prior from collapsing.
    """
    t = sample_t(I_r.shape[0])
    eps_hat, eps = predict(I_r, T_f, t)
    return _scalar(_mse_per_sample(eps_hat, eps))


def eq6_adv_forger_loss(predict: NoisePredict,
                        forged: torch.Tensor,
                        T_f: torch.Tensor,
                        sample_t: TSampler) -> torch.Tensor:
    """Eq.6, second term.  Minimised over the forger parameters phi."""
    t = sample_t(forged.shape[0])
    eps_hat, eps = predict(forged, T_f, t)
    return _scalar(_mse_per_sample(eps_hat, eps))
