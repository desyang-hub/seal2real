"""Stage 1 — Prompt Prior Learning  (paper Eq. 1–2).

Learns two learnable CLIP text-embedding vectors:
    T_r  (real seal prompt)   T_f  (fake/synthetic seal prompt)
by fine-tuning the SD UNet on the Seal-DB pair (real docs, synthetic docs).

Key fix vs. the official repo: BOTH branches contribute to the loss in
every step (the official train.py only back-propagated the real branch,
leaving the fake embedding untrained).

Usage
-----
    from seal2real.stage1_prompt_learning import Stage1Trainer
    trainer = Stage1Trainer(config, device)
    trainer.run()
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from diffusers import DDIMScheduler
from diffusers.pipelines.stable_diffusion import StableDiffusionPipeline

from .data.datasets import RealDataset, FakeDataset


class Stage1Trainer:
    def __init__(self, cfg: dict, device: torch.device):
        self.cfg = cfg
        self.device = device
        sd_cfg = cfg["sd"]
        s1 = cfg["stage1"]

        # ---- load SD pipeline ----
        self.pipe = StableDiffusionPipeline.from_pretrained(
            sd_cfg["model_id"],
            safety_checker=None,
            scheduler=DDIMScheduler(
                beta_start=0.00085, beta_end=0.012,
                beta_schedule="scaled_linear",
                clip_sample=False, set_alpha_to_one=False,
            ),
        ).to(device)

        # freeze VAE + text encoder; UNet is fine-tuned
        self.pipe.vae.requires_grad_(False)
        self.pipe.text_encoder.requires_grad_(False)
        self.pipe.vae.eval()
        self.pipe.text_encoder.eval()
        self.pipe.unet.requires_grad_(True)
        self.pipe.unet.train()

        # ---- initial prompt embeddings from text ----
        tok = self.pipe.tokenizer
        enc = self.pipe.text_encoder
        max_len = tok.model_max_length

        def _embed(text: str) -> torch.nn.Parameter:
            ids = tok(text, padding="max_length", max_length=max_len,
                      truncation=True, return_tensors="pt").input_ids.to(device)
            with torch.no_grad():
                emb = enc(ids)[0]          # [1, L, D]
            emb = emb.detach().requires_grad_(True)
            return emb

        self.real_embedding = _embed(s1["real_prompt_init"])
        self.fake_embedding = _embed(s1["fake_prompt_init"])

        # ---- optimizers (paper: prompt lr >> unet lr) ----
        self.opt_prompt = torch.optim.Adam(
            [self.real_embedding, self.fake_embedding],
            lr=s1["lr_prompt"],
        )
        self.opt_unet = torch.optim.Adam(
            self.pipe.unet.parameters(),
            lr=s1["lr_unet"],
        )

        # ---- data ----
        real_ds = RealDataset(cfg["data"]["real_dir"], size=512)
        fake_ds = FakeDataset(cfg["data"]["synthetic_seals"], size=512)
        bs = s1["batch_size"]
        self.real_dl = DataLoader(real_ds, batch_size=bs, shuffle=True, num_workers=2)
        self.fake_dl = DataLoader(fake_ds, batch_size=bs, shuffle=True, num_workers=2)

        self.out_dir = os.path.join(cfg["data"]["out_dir"], "stage1")
        os.makedirs(self.out_dir, exist_ok=True)
        os.makedirs(self.out_dir + "/vis", exist_ok=True)

    # ------------------------------------------------------------------
    def _encode_latents(self, image: torch.Tensor) -> torch.Tensor:
        dist = self.pipe.vae.encode(image).latent_dist
        z = dist.sample()
        return 0.18215 * z

    # ------------------------------------------------------------------
    def _diffusion_loss(self, image: torch.Tensor,
                        embedding: torch.nn.Parameter) -> torch.Tensor:
        """Eq. 1 / Eq. 2 single-branch loss."""
        z = self._encode_latents(image)
        noise = torch.randn_like(z)
        t = torch.randint(0, 1000, (z.shape[0],), device=self.device)
        noisy = self.pipe.scheduler.add_noise(z, noise, t)
        pred = self.pipe.unet(noisy, t, encoder_hidden_states=
                              embedding.repeat(z.shape[0], 1, 1)).sample
        return F.mse_loss(pred, noise, reduction="none").mean([1, 2, 3]).mean()

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _sample(self, embedding: torch.nn.Parameter, steps: int = 20,
                tag: str = "latest"):
        """Quick DDIM sample for visualisation (with CFG)."""
        self.pipe.scheduler.set_timesteps(steps)
        bs = embedding.shape[0]
        h = w = 512 // 8
        shape = (bs, self.pipe.unet.in_channels, h, w)
        latents = torch.randn(shape, device=self.device,
                              dtype=embedding.dtype) * self.pipe.scheduler.init_noise_sigma

        # unconditional embedding for classifier-free guidance
        uncond_ids = self.pipe.tokenizer(
            [""] * bs, padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True, return_tensors="pt").input_ids.to(self.device)
        uncond_emb = self.pipe.text_encoder(uncond_ids)[0]
        gs = 7.5

        for t in self.pipe.scheduler.timesteps:
            inp = self.pipe.scheduler.scale_model_input(
                torch.cat([latents, latents]), t)
            cond = torch.cat([uncond_emb, embedding.repeat(bs, 1, 1)])
            pred = self.pipe.unet(inp, t, encoder_hidden_states=cond).sample
            pred_u, pred_c = pred.chunk(2)
            pred = pred_u + gs * (pred_c - pred_u)
            latents = self.pipe.scheduler.step(pred, t, latents).prev_sample

        latents = latents / 0.18215
        img = self.pipe.vae.decode(latents).sample
        img = (img / 2 + 0.5).clamp(0, 1)
        from torchvision.utils import save_image
        save_image(img[0], os.path.join(self.out_dir, "vis", f"{tag}.png"))

    # ------------------------------------------------------------------
    def run(self):
        s1 = self.cfg["stage1"]
        steps = s1["train_steps"]
        vis_every = s1.get("save_every", 500)
        unet_every = s1.get("unet_finetune_every", 5)

        real_it = iter(self.real_dl)
        fake_it = iter(self.fake_dl)

        pbar = tqdm(range(steps), desc="Stage-1 prompt learning")
        for step in pbar:
            # fetch batches (cycle)
            try:
                real_img = next(real_it)
            except StopIteration:
                real_it = iter(self.real_dl)
                real_img = next(real_it)
            try:
                fake_img, _ = next(fake_it)
            except StopIteration:
                fake_it = iter(self.fake_dl)
                fake_img, _ = next(fake_it)

            real_img = real_img.to(self.device)
            fake_img = fake_img.to(self.device)

            # ---- Eq. 1 (real branch) + Eq. 2 (fake branch) ----
            loss_real = self._diffusion_loss(real_img, self.real_embedding)
            loss_fake = self._diffusion_loss(fake_img, self.fake_embedding)
            loss = loss_real + loss_fake

            # ---- prompt update ----
            self.opt_prompt.zero_grad()
            loss.backward()
            self.opt_prompt.step()

            # ---- periodic UNet fine-tuning (Eq. 2 L^{U-Net}) ----
            if step % unet_every == 0:
                self.opt_unet.zero_grad()
                # recompute with UNet in the graph
                loss_unet = self._diffusion_loss(real_img, self.real_embedding) \
                          + self._diffusion_loss(fake_img, self.fake_embedding)
                loss_unet.backward()
                torch.nn.utils.clip_grad_norm_(self.pipe.unet.parameters(),
                                               s1.get("grad_clip", 1.0))
                self.opt_unet.step()

            pbar.set_postfix(loss=f"{loss.item():.4f}",
                             real=f"{loss_real.item():.4f}",
                             fake=f"{loss_fake.item():.4f}")

            if (step + 1) % vis_every == 0:
                self._sample(self.real_embedding, tag=f"real_{step}")
                self._sample(self.fake_embedding, tag=f"fake_{step}")
                torch.save({
                    "real_embedding": self.real_embedding.detach(),
                    "fake_embedding": self.fake_embedding.detach(),
                    "unet": self.pipe.unet.state_dict(),
                    "step": step,
                }, os.path.join(self.out_dir, f"ckpt_{step}.pth"))
                print(f"  saved ckpt_{step}.pth")

        # final save
        torch.save({
            "real_embedding": self.real_embedding.detach(),
            "fake_embedding": self.fake_embedding.detach(),
            "unet": self.pipe.unet.state_dict(),
        }, os.path.join(self.out_dir, "final.pth"))
        print("Stage 1 complete.")
