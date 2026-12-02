"""Unit tests for paper Eq.1 - Eq.6 (``seal2real/losses.py``)."""
from __future__ import annotations

import pytest
import torch

from seal2real.losses import (
    eq1_prompt_loss,
    eq2_unet_loss,
    eq3_prior_loss,
    eq4_content_loss,
    eq5_forger_loss,
    eq6_adv_discriminator_loss,
    eq6_adv_forger_loss,
    make_t_sampler,
)

SHAPE = (2, 3, 8, 8)
EMB = (1, 4, 6)


def stub_predict(target_value: float = 0.0, theta: torch.Tensor | None = None):
    """Predictor whose output depends on both the image and the embedding.

    ``theta`` stands in for the U-Net parameters: it is the only thing Eq.2 is
    allowed to move.
    """

    def predict(image, embedding, t):
        batch = image.shape[0]
        emb = embedding.expand(batch, -1, -1) if embedding.shape[0] == 1 else embedding
        eps_hat = 0.1 * image + 0.01 * emb.mean()
        if theta is not None:
            eps_hat = eps_hat + theta
        target = torch.full_like(image, target_value)
        return eps_hat, target

    return predict


def rand_emb(requires_grad: bool = True) -> torch.Tensor:
    emb = torch.randn(*EMB)
    return emb.requires_grad_(requires_grad)


def sampler():
    return make_t_sampler(1000, device="cpu")


# ---------------------------------------------------------------------------

def test_make_t_sampler_range():
    t = sampler()(16)
    assert t.shape == (16,)
    assert t.min() >= 0 and t.max() < 1000


def test_eq1_backprops_to_both_prompts():
    T_r, T_f = rand_emb(), rand_emb()
    I_r, I_s = torch.rand(*SHAPE), torch.rand(*SHAPE)
    total, l_r, l_f = eq1_prompt_loss(stub_predict(), I_r, T_r, I_s, T_f, sampler())
    total.backward()
    assert T_r.grad is not None and T_r.grad.abs().sum() > 0
    assert T_f.grad is not None and T_f.grad.abs().sum() > 0
    assert total.item() == pytest.approx(l_r.item() + l_f.item(), rel=1e-5)


def test_eq2_leaves_prompts_untouched():
    """Eq.2 optimises theta only -- the prompts must be detached."""
    theta = torch.zeros(*SHAPE, requires_grad=True)
    T_r, T_f = rand_emb(), rand_emb()
    I_r, I_s = torch.rand(*SHAPE), torch.rand(*SHAPE)
    loss, _, _ = eq2_unet_loss(stub_predict(theta=theta), I_r, T_r, I_s, T_f, sampler())
    loss.backward()
    assert theta.grad is not None and theta.grad.abs().sum() > 0
    assert T_r.grad is None and T_f.grad is None


def test_eq3_grad_flows_to_forged_image():
    forged = torch.rand(*SHAPE, requires_grad=True)
    T_r = rand_emb(requires_grad=False)
    loss = eq3_prior_loss(stub_predict(), forged, T_r, sampler())
    loss.backward()
    assert forged.grad is not None and forged.grad.abs().sum() > 0


def test_eq4_is_a_weighted_sum_of_layer_norms():
    def features(x):
        return [x, 2 * x]

    forged = torch.rand(*SHAPE)
    target = torch.rand(*SHAPE)

    got = eq4_content_loss(features, forged, target, [1.0, 1.0])
    manual = ((forged - target).flatten(1).norm(dim=1).mean()
              + (2 * (forged - target)).flatten(1).norm(dim=1).mean())
    assert got.item() == pytest.approx(manual.item(), rel=1e-5)

    zero_weight = eq4_content_loss(features, forged, target, [1.0, 0.0])
    single = (forged - target).flatten(1).norm(dim=1).mean()
    assert zero_weight.item() == pytest.approx(single.item(), rel=1e-5)


def test_eq4_rejects_mismatched_layer_count():
    with pytest.raises(ValueError):
        eq4_content_loss(lambda x: [x], torch.rand(*SHAPE),
                         torch.rand(*SHAPE), [1.0, 1.0])


def test_eq5_identity():
    l_prior, l_content = torch.tensor(2.0), torch.tensor(3.0)
    assert eq5_forger_loss(l_prior, l_content, w=1.0).item() == pytest.approx(5.0)
    assert eq5_forger_loss(l_prior, l_content, w=0.5).item() == pytest.approx(3.5)


def test_eq6_discriminator_updates_fake_prompt():
    T_f = rand_emb()
    I_r = torch.rand(*SHAPE)
    loss = eq6_adv_discriminator_loss(stub_predict(), I_r, T_f, sampler())
    loss.backward()
    assert T_f.grad is not None and T_f.grad.abs().sum() > 0


def test_eq6_forger_term_updates_only_phi():
    T_f = rand_emb(requires_grad=False)
    forged = torch.rand(*SHAPE, requires_grad=True)
    loss = eq6_adv_forger_loss(stub_predict(), forged, T_f.detach(), sampler())
    loss.backward()
    assert forged.grad is not None and forged.grad.abs().sum() > 0
    assert T_f.grad is None
