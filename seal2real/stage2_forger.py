"""Stage 2 — Forger Network  f_φ   (paper Eq. 3–6).

The official repo has NO stage-2 code.  This module implements the full
forger training loop:

    L_forger = L_prompt + α · L_content          (Eq. 5)
    L_total  = L_forger + λ_img · L_image + λ_adv · L_adversarial

Alternating schedule:
    steps 0 … gan_warmup      : content + prompt only
    steps gan_warmup … end    : + VGG feature matching + SD-UNet adversarial
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from diffusers import DDIMScheduler
from diffusers.pipelines.stable_diffusion import StableDiffusionPipeline

from .data.datasets import FakeDataset
from .models.forger_unet import ForgerUNet
from .models.vgg_features import VGGFeatureExtractor, vgg_feature_loss


class Stage2Trainer:
    def __init__(self, cfg: dict, device: torch.device):
        self.cfg = cfg
        self.device = device
        s2 = cfg["stage2"]

        # ---- load Stage-1 checkpoint ----
        ckpt_path = os.path.join(cfg["data"]["out_dir"], "stage1", "final.pth")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(
                f"Stage-1 checkpoint not found at {ckpt_path}. "
                "Run stage 1 first (scripts/run_stage1.py).")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        self.real_embedding = ckpt["real_embedding"].to(device)   # [1, L, D]
        self.fake_embedding = ckpt["fake_embedding"].to(device)

        # ---- load fine-tuned SD UNet (frozen, used as discriminator) ----
        sd_cfg = cfg["sd"]
        self.pipe = StableDiffusionPipeline.from_pretrained(
            sd_cfg["model_id"], safety_checker=None,
            scheduler=DDIMScheduler(beta_start=0.00085, beta_end=0.012,
                                    beta_schedule="scaled_linear",
                                    clip_sample=False, set_alpha_to_one=False),
        ).to(device)
        self.pipe.unet.load_state_dict(ckpt["unet"])
        self.pipe.unet.requires_grad_(False)
        self.pipe.unet.eval()
        self.pipe.vae.requires_grad_(False)
        self.pipe.vae.eval()
        self.pipe.text_encoder.requires_grad_(False)
        self.pipe.text_encoder.eval()

        # ---- forger network f_φ ----
        self.forger = ForgerUNet(
            in_ch=3, out_ch=3,
            base_channels=s2["unet_base_channels"],
            depths=s2["unet_depths"],
        ).to(device)
        self.opt_forger = torch.optim.Adam(
            self.forger.parameters(), lr=s2["lr_forger"])

        # ---- VGG feature extractor (L_image) ----
        self.vgg = VGGFeatureExtractor(layer_idx=s2.get("vgg_layer", 32)).to(device)

        # ---- data: synthetic seal images (input to forger) ----
        fake_ds = FakeDataset(cfg["data"]["synthetic_seals"], size=512)
        self.fake_dl = DataLoader(fake_ds, batch_size=s2["batch_size"],
                                  shuffle=True, num_workers=2)

        self.out_dir = os.path.join(cfg["data"]["out_dir"], "stage2")
        os.makedirs(self.out_dir, exist_ok=True)
        os.makedirs(self.out_dir + "/vis", exist_ok=True)

    # ------------------------------------------------------------------
    def _encode(self, image: torch.Tensor) -> torch.Tensor:
        return 0.18215 * self.pipe.vae.encode(image).latent_dist.sample()

    def _sd_noise_pred(self, image: torch.Tensor,
                       embedding: torch.Tensor) -> torch.Tensor:
        """Run one forward pass of the frozen SD UNet (Eq. 3 / Eq. 6)."""
        z = self._encode(image)
        noise = torch.randn_like(z)
        t = torch.randint(0, 1000, (z.shape[0],), device=self.device)
        noisy = self.pipe.scheduler.add_noise(z, noise, t)
        pred = self.pipe.unet(noisy, t, encoder_hidden_states=
                              embedding.repeat(z.shape[0], 1, 1)).sample
        return pred, noise, t, z

    # ------------------------------------------------------------------
    def run(self):
        s2 = self.cfg["stage2"]
        steps = s2["train_steps"]
        alpha = s2["alpha"]
        img_w = s2.get("image_loss_weight", 0.5)
        adv_w = s2.get("gan_weight", 0.1)
        warmup = s2.get("gan_warmup", 500)
        vis_every = s2.get("save_every", 500)

        fake_it = iter(self.fake_dl)
        pbar = tqdm(range(steps), desc="Stage-2 forger training")

        for step in pbar:
            try:
                x, _ = next(fake_it)
            except StopIteration:
                fake_it = iter(self.fake_dl)
                x, _ = next(fake_it)
            x = x.to(self.device)          # synthetic seal doc, [-1, 1]

            # ---- forger forward ----
            forged = self.forger(x)        # [-1, 1]

            # ---- L_content (Eq. 4): pixel L2 ----
            loss_content = F.mse_loss(forged, x)

            # ---- L_prompt (Eq. 3): align forged with real distribution ----
            pred_f, noise_f, t_f, z_f = self._sd_noise_pred(forged, self.real_embedding)
            loss_prompt = F.mse_loss(pred_f, noise_f, reduction="none").mean([1, 2, 3]).mean()

            # ---- L_forger (Eq. 5) ----
            loss_forger = loss_prompt + alpha * loss_content

            total = loss_forger.clone()

            # ---- after warmup: + L_image + L_adversarial ----
            if step >= warmup:
                # L_image (Eq. 6): VGG feature matching
                loss_image = vgg_feature_loss(forged, x, self.vgg)
                total = total + img_w * loss_image

                # L_adversarial (Eq. 6): frozen SD UNet as discriminator
                #   the UNet was trained to predict noise for REAL images;
                #   if the forged image looks real, its noise prediction
                #   should be consistent (low MSE against a fresh noise).
                #   We use the fake-branch embedding as the "fake" reference.
                pred_s, noise_s, t_s, z_s = self._sd_noise_pred(x, self.fake_embedding)
                adv_score = F.mse_loss(pred_f, pred_s)
                total = total + adv_w * adv_score

                pbar.set_postfix(
                    prompt=f"{loss_prompt.item():.4f}",
                    content=f"{loss_content.item():.4f}",
                    image=f"{loss_image.item():.4f}",
                    adv=f"{adv_score.item():.4f}",
                )
            else:
                pbar.set_postfix(
                    prompt=f"{loss_prompt.item():.4f}",
                    content=f"{loss_content.item():.4f}")

            # ---- backprop ----
            self.opt_forger.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(self.forger.parameters(), 1.0)
            self.opt_forger.step()

            # ---- visualise ----
            if (step + 1) % vis_every == 0:
                from torchvision.utils import save_image
                vis = torch.cat([x[:1], forged[:1]], dim=0)
                save_image((vis + 1) / 2, os.path.join(self.out_dir, "vis",
                                                       f"step_{step}.jpg"))
                torch.save(self.forger.state_dict(),
                           os.path.join(self.out_dir, f"forger_{step}.pth"))

        torch.save(self.forger.state_dict(),
                   os.path.join(self.out_dir, "forger_final.pth"))
        print("Stage 2 complete.")
