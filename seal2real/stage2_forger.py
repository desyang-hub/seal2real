"""Stage 2 -- Forger Network f_phi (paper Eq.3-Eq.6, p.10-11).

Three-phase schedule, following Sec. 2.3 verbatim:

  phase A  content      |  minimise Eq.4 only
                        |  "First, we apply L_content to encourage the
                        |   forged output to remain similar to I_s"
  phase B  forger       |  minimise Eq.5 = Eq.3 + w * Eq.4
                        |  "Then, we use L_forger to train the forger
                        |   network f_phi"
  phase C  adversarial  |  "Once f_phi is sufficiently trained, we alternate
                        |   by feeding I_f into the Stable Diffusion model
                        |   and fine-tune both the prompts and the U-Net"
                        |
                        |  phi     <- grad(Eq.5 + adv_weight * Eq.6 right term)
                        |  T_f, th <- grad(Eq.6 left term)      every adv_every

The previous revision used ``MSE(pred_f, pred_s)`` between two predictions
computed at *different* random timesteps and *different* noise samples; that
quantity has no meaning and is removed.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision.utils import save_image

from .data.datasets import FakeDataset, RealDataset
from .losses import (
    eq3_prior_loss,
    eq4_content_loss,
    eq5_forger_loss,
    eq6_adv_discriminator_loss,
    eq6_adv_forger_loss,
    make_t_sampler,
)
from .models.forger_unet import ForgerUNet, save_forger
from .models.sd_adapter import build_backend
from .models.vgg_features import DEFAULT_LAYER_IDS, VGGFeatureExtractor


class Stage2Trainer:
    def __init__(self, cfg: dict, device: torch.device, backend=None,
                 stage1_ckpt: str | None = None, resume: str | None = None):
        self.cfg = cfg
        self.device = device
        s2 = cfg["stage2"]
        self.resolution = int(cfg["sd"].get("resolution", 512))

        ckpt_path = stage1_ckpt or os.path.join(cfg["data"]["out_dir"],
                                                "stage1", "final.pth")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(
                f"Stage-1 checkpoint not found: {ckpt_path}. Run stage 1 first.")
        ckpt = torch.load(ckpt_path, map_location="cpu")

        # ---- backend carrying the Stage-1 theta and prompts --------------
        self.backend = backend if backend is not None else build_backend(cfg, device)
        if getattr(self.backend, "is_stub", False):
            self.backend.to(device)
        self.backend.load_denoiser_state_dict(ckpt["denoiser"])
        self.backend.set_denoiser_trainable(False)   # Eq.3/Eq.4/Eq.5 are theta-frozen

        self.T_r = ckpt["real_embedding"].to(device)          # frozen evaluator
        self.T_f = torch.nn.Parameter(ckpt["fake_embedding"].to(device))  # Eq.6

        # ---- forger f_phi ------------------------------------------------
        self.forger = ForgerUNet(
            in_ch=3, out_ch=3,
            base_channels=int(s2["unet_base_channels"]),
            depths=int(s2["unet_depths"]),
        ).to(device)

        # ---- Eq.4 feature extractor --------------------------------------
        self.layer_ids = list(s2.get("vgg_layer_ids", DEFAULT_LAYER_IDS))
        self.layer_weights = list(s2.get("vgg_layer_weights",
                                         [1.0] * len(self.layer_ids)))
        if len(self.layer_ids) != len(self.layer_weights):
            raise ValueError("vgg_layer_ids and vgg_layer_weights must match")
        self.vgg = VGGFeatureExtractor(self.layer_ids,
                                       pretrained=s2.get("vgg_pretrained", True)
                                       ).to(device)

        # ---- optimisers --------------------------------------------------
        self.opt_forger = torch.optim.Adam(self.forger.parameters(),
                                           lr=float(s2["lr_forger"]))
        self.opt_prompt_adv = torch.optim.Adam([self.T_f],
                                               lr=float(s2.get("lr_prompt_adv", 1e-3)))
        self.opt_sd_adv = torch.optim.Adam(self.backend.denoiser_parameters(),
                                           lr=float(s2.get("lr_sd_adv", 2e-6)))

        # ---- data: I_s for phi, I_r for Eq.6 left term --------------------
        fake_ds = FakeDataset(cfg["data"]["synthetic_seals"], size=self.resolution)
        bs = int(s2["batch_size"])
        nw = int(s2.get("num_workers", 2))
        self.fake_dl = DataLoader(fake_ds, batch_size=bs, shuffle=True,
                                  num_workers=nw, drop_last=True)
        real_dir = cfg["data"].get("real_dir")
        self.real_dl = None
        if real_dir and os.path.isdir(real_dir):
            real_ds = RealDataset(real_dir, size=self.resolution)
            self.real_dl = DataLoader(real_ds, batch_size=bs, shuffle=True,
                                      num_workers=nw, drop_last=True)

        self.sample_t = make_t_sampler(1000, device=device)
        self.out_dir = os.path.join(cfg["data"]["out_dir"], "stage2")
        os.makedirs(os.path.join(self.out_dir, "vis"), exist_ok=True)

        self.start_step = 0
        if resume:
            self.load(resume)

    # ------------------------------------------------------------------
    # phase bookkeeping
    # ------------------------------------------------------------------
    def phases(self) -> tuple[int, int, int]:
        s2 = self.cfg["stage2"]
        a = int(s2.get("content_steps", 1000))
        b = a + int(s2.get("forger_steps", 4000))
        c = int(s2.get("train_steps", 10000))
        if not (0 <= a <= b <= c):
            raise ValueError(f"invalid stage2 schedule: {a}, {b}, {c}")
        return a, b, c

    @staticmethod
    def _cycle(loader, iterator):
        try:
            return next(iterator), iterator
        except StopIteration:
            iterator = iter(loader)
            return next(iterator), iterator

    # ------------------------------------------------------------------
    # losses
    # ------------------------------------------------------------------
    def _content(self, forged: torch.Tensor, I_s: torch.Tensor) -> torch.Tensor:
        """Eq.4 (+ optional pixel term, default off; see config)."""
        loss = eq4_content_loss(self.vgg.forward_multi, forged, I_s,
                                self.layer_weights)
        pw = float(self.cfg["stage2"].get("content_pixel_weight", 0.0))
        if pw:
            loss = loss + pw * F.mse_loss(forged, I_s)
        return loss

    def _forger_objective(self, forged: torch.Tensor, I_s: torch.Tensor,
                          adv_weight: float = 0.0) -> tuple[torch.Tensor, dict]:
        """Eq.5, optionally plus Eq.6's forger term."""
        l_content = self._content(forged, I_s)
        l_prior = eq3_prior_loss(self.backend.predict, forged, self.T_r,
                                 self.sample_t)
        w = float(self.cfg["stage2"].get("w",
                                         self.cfg["stage2"].get("alpha", 1.0)))
        total = eq5_forger_loss(l_prior, l_content, w)
        parts = {"prior": float(l_prior.detach()),
                 "content": float(l_content.detach())}
        if adv_weight:
            l_adv_f = eq6_adv_forger_loss(self.backend.predict, forged,
                                          self.T_f.detach(), self.sample_t)
            total = total + adv_weight * l_adv_f
            parts["adv_phi"] = float(l_adv_f.detach())
        return total, parts

    # ------------------------------------------------------------------
    def save(self, path: str, step: int) -> None:
        torch.save({
            "forger": self.forger.state_dict(),
            "fake_prompt": self.T_f.detach().cpu(),
            "denoiser": {k: v.detach().cpu()
                         for k, v in self.backend.denoiser_state_dict().items()},
            "step": step,
            "cfg": self.cfg,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        self.forger.load_state_dict(ckpt["forger"])
        with torch.no_grad():
            self.T_f.copy_(ckpt["fake_prompt"].to(self.T_f.device))
        self.backend.load_denoiser_state_dict(ckpt["denoiser"])
        self.start_step = int(ckpt.get("step", 0))
        print(f"[stage2] resumed from {path} at step {self.start_step}")

    # ------------------------------------------------------------------
    def run(self) -> None:
        s2 = self.cfg["stage2"]
        content_end, forger_end, total_steps = self.phases()
        adv_every = int(s2.get("adv_every", 4))
        adv_weight = float(s2.get("adv_weight", 1.0))
        grad_clip = float(s2.get("grad_clip", 1.0))
        save_every = int(s2.get("save_every", 500))
        vis_every = int(s2.get("vis_every", 500))

        if self.real_dl is None and self.start_step < forger_end:
            raise FileNotFoundError(
                "Eq.6's first term needs real seal images but "
                f"'{self.cfg['data'].get('real_dir')}' is missing/empty.")

        fake_it = iter(self.fake_dl)
        real_it = iter(self.real_dl) if self.real_dl is not None else None

        pbar = tqdm(range(self.start_step, total_steps),
                    desc="Stage-2 (Eq.3-Eq.6)", initial=self.start_step,
                    total=total_steps)
        for step in pbar:
            batch, fake_it = self._cycle(self.fake_dl, fake_it)
            I_s = (batch[0] if isinstance(batch, (tuple, list)) else batch).to(self.device)

            forged = self.forger(I_s)

            # ---------------- phase A: Eq.4 only --------------------------
            if step < content_end:
                loss = self._content(forged, I_s)
                self.opt_forger.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.forger.parameters(), grad_clip)
                self.opt_forger.step()
                pbar.set_postfix(phase="A/content", content=f"{loss.item():.4f}")

            # ---------------- phase B: Eq.5 -------------------------------
            elif step < forger_end:
                self.backend.set_denoiser_trainable(False)
                loss, parts = self._forger_objective(forged, I_s)
                self.opt_forger.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.forger.parameters(), grad_clip)
                self.opt_forger.step()
                pbar.set_postfix(phase="B/forger", **{k: f"{v:.4f}"
                                                     for k, v in parts.items()})

            # ---------------- phase C: alternating adversarial ------------
            else:
                self.backend.set_denoiser_trainable(False)
                loss, parts = self._forger_objective(forged, I_s,
                                                     adv_weight=adv_weight)
                self.opt_forger.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.forger.parameters(), grad_clip)
                self.opt_forger.step()

                if step % adv_every == 0 and real_it is not None:
                    real_batch, real_it = self._cycle(self.real_dl, real_it)
                    I_r = real_batch.to(self.device)
                    self.backend.set_denoiser_trainable(True)
                    self.T_f.requires_grad_(True)
                    l_dis = eq6_adv_discriminator_loss(
                        self.backend.predict, I_r, self.T_f, self.sample_t)
                    self.opt_prompt_adv.zero_grad(set_to_none=True)
                    self.opt_sd_adv.zero_grad(set_to_none=True)
                    l_dis.backward()
                    torch.nn.utils.clip_grad_norm_([self.T_f], grad_clip)
                    torch.nn.utils.clip_grad_norm_(
                        self.backend.denoiser_parameters(), grad_clip)
                    self.opt_prompt_adv.step()
                    self.opt_sd_adv.step()
                    self.backend.set_denoiser_trainable(False)
                    parts["adv_dis"] = float(l_dis.detach())
                pbar.set_postfix(phase="C/adv",
                                 **{k: f"{v:.4f}" for k, v in parts.items()})

            # ---------------- bookkeeping ---------------------------------
            if (step + 1) % save_every == 0:
                self.save(os.path.join(self.out_dir, f"ckpt_{step + 1}.pth"),
                          step + 1)
            if (step + 1) % vis_every == 0:
                stack = torch.cat([I_s[:1], forged[:1]], dim=0)
                save_image((stack + 1) / 2, os.path.join(self.out_dir, "vis",
                                                          f"step_{step + 1}.jpg"))

        self.save(os.path.join(self.out_dir, "ckpt_final.pth"), total_steps)
        save_forger(self.forger, os.path.join(self.out_dir, "forger_final.pth"))
        torch.save({"fake_prompt": self.T_f.detach().cpu(),
                    "denoiser": {k: v.detach().cpu()
                                 for k, v in self.backend.denoiser_state_dict().items()}},
                   os.path.join(self.out_dir, "stage2_prior.pth"))
        print(f"Stage 2 complete -> {self.out_dir}")
