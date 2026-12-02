"""Forger U-Net and stub backend tests."""
import torch

from seal2real.models.forger_unet import ForgerUNet
from seal2real.models.stub_sd import StubBackend
from seal2real.models.vgg_features import DEFAULT_LAYER_IDS


def test_forger_keeps_shape_and_range():
    model = ForgerUNet(base_channels=8, depths=4)
    x = torch.randn(2, 3, 64, 64)
    y = model(x)
    assert y.shape == x.shape
    assert y.min() >= -1.0 and y.max() <= 1.0


def test_forger_is_differentiable():
    model = ForgerUNet(base_channels=8, depths=4)
    x = torch.rand(1, 3, 32, 32, requires_grad=True)
    model(x).mean().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_stub_backend_interface():
    backend = StubBackend(embed_dim=8, max_length=4)
    emb = backend.encode_text("real seal")
    assert emb.shape == (1, 4, 8)

    image = torch.rand(2, 3, 16, 16)
    t = torch.randint(0, 1000, (2,))
    eps_hat, eps = backend.predict(image, emb, t)
    assert eps_hat.shape == image.shape and eps.shape == image.shape

    sampled = backend.sample(emb, num_steps=2, size=16)
    assert sampled.shape == (1, 3, 16, 16)


def test_stub_backend_freeze_toggles_grad():
    backend = StubBackend(embed_dim=8, max_length=4)
    backend.set_denoiser_trainable(False)
    assert all(not p.requires_grad for p in backend.denoiser_parameters())
    backend.set_denoiser_trainable(True)
    assert all(p.requires_grad for p in backend.denoiser_parameters())


def test_stub_backend_state_roundtrip():
    a = StubBackend(embed_dim=8, max_length=4)
    b = StubBackend(embed_dim=8, max_length=4)
    ref = {k: v.detach().clone() for k, v in a.denoiser_state_dict().items()}
    b.load_denoiser_state_dict(a.denoiser_state_dict())
    for k, v in b.denoiser_state_dict().items():
        assert torch.equal(v, ref[k]), k


def test_eq4_default_layer_ids_are_five():
    assert len(DEFAULT_LAYER_IDS) == 5
    assert list(DEFAULT_LAYER_IDS) == sorted(DEFAULT_LAYER_IDS)
