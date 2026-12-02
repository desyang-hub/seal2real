"""Stage 1 -- Prompt Prior Learning (paper Eq.1 and Eq.2, p.9).

Learns two prompt embeddings, ``T_r`` (real seal) and ``T_f`` (synthetic seal),
from the Seal-DB pairs, and fine-tunes the Stable Diffusion U-Net on the same
data.  The two objectives are kept strictly separate, exactly as the paper
phrases them:

  Eq.1  optimise ``T_r, T_f`` with theta **frozen**  ("keeping the U-Net
        parameters theta frozen")
  Eq.2  optimise theta with the prompts **fixed**

The official repository only ever back-propagated the real branch, so its
``T_f`` never moved; that bug is fixed here (both branches always contribute).
"""
from __future__ import annotations

import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision.utils import save_image

from .data.datasets import RealDataset, FakeDataset
from .losses import eq1_prompt_loss, eq2_unet_loss, make_t_sampler
from .models.sd_adapter import build_backend


class Stage1Trainer:
    def __init__(self, cfg: dict, device: torch.device, backend=None,
                 resume: str | None = None):
        self.cfg = cfg
        self.device = device
        s1 = cfg["stage1"]
        self.resolution = int(cfg["sd"].get("resolution", 512))

        self.backend = backend if backend is not None else build_backend(cfg, device)
        if getattr(self.backend, "is_stub", False):
            self.backend.to(device)

        # ---- prompt embeddings, initialised from the paper's strings ----
        self.T_r = torch.nn.Parameter(self.backend.encode_text(s1["real_prompt_init"]))
        self.T_f = torch.nn.Parameter(self.backend.encode_text(s1["fake_prompt_init"]))

        self.opt_prompt = torch.optim.Adam([self.T_r, self.T_f], lr=s1["lr_prompt"])
        self.opt_unet = torch.optim.Adam(self.backend.denoiser_parameters(),
                                         lr=s1["lr_unet"])

        steps = int(s1["train_steps"])
        self.scheduler_prompt = self._make_scheduler(self.opt_prompt, steps, s1)
        self.scheduler_unet = self._make_scheduler(self.opt_unet, steps, s1)

        # ---- data ----
        real_ds = RealDataset(cfg["data"]["real_dir"], size=self.resolution)
        fake_ds = FakeDataset(cfg["data"]["synthetic_seals"], size=self.resolution)
        bs = int(s1["batch_size"])
        self.real_dl = DataLoader(real_ds, batch_size=bs, shuffle=True,
                                  num_workers=int(s1.get("num_workers", 2)),
                                  drop_last=True)
        self.fake_dl = DataLoader(fake_ds, batch_size=bs, shuffle=True,
                                  num_workers=int(s1.get("num_workers", 2)),
                                  drop_last=True)

        self.sample_t = make_t_sampler(1000, device=device)
        self.out_dir = os.path.join(cfg["data"]["out_dir"], "stage1")
        os.makedirs(os.path.join(self.out_dir, "vis"), exist_ok=True)

        self.start_step = 0
        if resume:
            self.load(resume)

    # ------------------------------------------------------------------
    @staticmethod
    def _make_scheduler(optimizer, total_steps: int, s1: dict):
        kind = str(s1.get("scheduler", "constant")).lower()
        if kind == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, total_steps), eta_min=0.0)
        return None

    def _cycle(self, loader, iterator):
        try:
            return next(iterator), iterator
        except StopIteration:
            iterator = iter(loader)
            return next(iterator), iterator

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _visualise(self, tag: str) -> None:
        steps = int(self.cfg["stage1"].get("vis_steps", 20))
        for name, emb in (("real", self.T_r), ("fake", self.T_f)):
            img = self.backend.sample(emb.detach(), num_steps=steps,
                                      size=self.resolution)
            save_image((img + 1) / 2, os.path.join(self.out_dir, "vis",
                                                   f"{name}_{tag}.png"))

    def save(self, path: str, step: int) -> None:
        torch.save({
            "real_embedding": self.T_r.detach().cpu(),
            "fake_embedding": self.T_f.detach().cpu(),
            "denoiser": {k: v.detach().cpu()
                         for k, v in self.backend.denoiser_state_dict().items()},
            "step": step,
            "cfg": self.cfg,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        with torch.no_grad():
            self.T_r.copy_(ckpt["real_embedding"].to(self.T_r.device))
            self.T_f.copy_(ckpt["fake_embedding"].to(self.T_f.device))
        self.backend.load_denoiser_state_dict(ckpt["denoiser"])
        self.start_step = int(ckpt.get("step", 0))
        print(f"[stage1] resumed from {path} at step {self.start_step}")

    # ------------------------------------------------------------------
    def run(self) -> None:
        s1 = self.cfg["stage1"]
        steps = int(s1["train_steps"])
        unet_every = int(s1.get("prompt_steps_per_unet", 4))
        grad_clip = float(s1.get("grad_clip", 1.0))
        save_every = int(s1.get("save_every", 500))
        vis_every = int(s1.get("vis_every", 500))

        real_it = iter(self.real_dl)
        fake_it = iter(self.fake_dl)

        pbar = tqdm(range(self.start_step, steps), desc="Stage-1 (Eq.1/Eq.2)",
                    initial=self.start_step, total=steps)
        for step in pbar:
            real_batch, real_it = self._cycle(self.real_dl, real_it)
            fake_batch, fake_it = self._cycle(self.fake_dl, fake_it)
            real_img = real_batch.to(self.device)      # RealDataset -> tensor
            fake_img = fake_batch[0].to(self.device)   # FakeDataset -> (img, label)

            # ---------------- Eq.1: prompts only, theta frozen -------------
            self.backend.set_denoiser_trainable(False)
            self.T_r.requires_grad_(True)
            self.T_f.requires_grad_(True)

            loss1, l_real, l_fake = eq1_prompt_loss(
                self.backend.predict, real_img, self.T_r,
                fake_img, self.T_f, self.sample_t)

            self.opt_prompt.zero_grad(set_to_none=True)
            loss1.backward()
            torch.nn.utils.clip_grad_norm_([self.T_r, self.T_f], grad_clip)
            self.opt_prompt.step()
            if self.scheduler_prompt is not None:
                self.scheduler_prompt.step()

            # ---------------- Eq.2: theta only, prompts fixed --------------
            loss2 = None
            if (step + 1) % unet_every == 0:
                self.backend.set_denoiser_trainable(True)
                loss2, _, _ = eq2_unet_loss(
                    self.backend.predict, real_img, self.T_r,
                    fake_img, self.T_f, self.sample_t)
                self.opt_unet.zero_grad(set_to_none=True)
                loss2.backward()
                torch.nn.utils.clip_grad_norm_(self.backend.denoiser_parameters(),
                                               grad_clip)
                self.opt_unet.step()
                if self.scheduler_unet is not None:
                    self.scheduler_unet.step()
                self.backend.set_denoiser_trainable(False)

            post = {"eq1": f"{loss1.item():.4f}",
                    "real": f"{float(l_real):.4f}",
                    "fake": f"{float(l_fake):.4f}"}
            if loss2 is not None:
                post["eq2"] = f"{loss2.item():.4f}"
            pbar.set_postfix(**post)

            # ---------------- bookkeeping ----------------------------------
            if (step + 1) % save_every == 0:
                path = os.path.join(self.out_dir, f"ckpt_{step + 1}.pth")
                self.save(path, step + 1)
            if (step + 1) % vis_every == 0:
                self._visualise(str(step + 1))

        final = os.path.join(self.out_dir, "final.pth")
        self.save(final, steps)
        print(f"Stage 1 complete -> {final}")
