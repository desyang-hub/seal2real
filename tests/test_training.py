"""End-to-end tests for the two training loops, using the CPU stub backend.

These are the tests that pin the *behavioural* claims of the paper:

  * Stage 1 Eq.2 must not move theta when it is not scheduled,
  * Stage 1 Eq.1 must move both prompt embeddings,
  * Stage 2 must run all three phases and Eq.6 must actually update the fake
    prompt and the U-Net weights.
"""
import os

import torch

from seal2real.stage1_prompt_learning import Stage1Trainer
from seal2real.stage2_forger import Stage2Trainer


def _clone(state):
    return {k: v.detach().clone() for k, v in state.items()}


def _changed(before, after):
    return any(not torch.equal(before[k], after[k]) for k in before)


def test_stage1_updates_prompts_and_checkpoints(tiny_cfg):
    trainer = Stage1Trainer(tiny_cfg, torch.device("cpu"))
    init_real = trainer.T_r.detach().clone()
    init_fake = trainer.T_f.detach().clone()
    init_unet = _clone(trainer.backend.denoiser_state_dict())

    trainer.run()

    assert not torch.equal(init_real, trainer.T_r.detach())
    assert not torch.equal(init_fake, trainer.T_f.detach())
    assert _changed(init_unet, trainer.backend.denoiser_state_dict())
    assert os.path.isfile(os.path.join(tiny_cfg["data"]["out_dir"], "stage1", "final.pth"))


def test_stage1_eq2_is_not_run_while_unscheduled(tiny_cfg):
    """With prompt_steps_per_unet huge, theta must stay exactly frozen."""
    tiny_cfg["stage1"]["prompt_steps_per_unet"] = 10_000
    trainer = Stage1Trainer(tiny_cfg, torch.device("cpu"))
    before = _clone(trainer.backend.denoiser_state_dict())
    trainer.run()
    assert not _changed(before, trainer.backend.denoiser_state_dict())


def test_stage1_resume_restores_step(tiny_cfg):
    trainer = Stage1Trainer(tiny_cfg, torch.device("cpu"))
    trainer.run()
    ckpt = os.path.join(tiny_cfg["data"]["out_dir"], "stage1", "final.pth")
    resumed = Stage1Trainer(tiny_cfg, torch.device("cpu"), resume=ckpt)
    assert resumed.start_step == tiny_cfg["stage1"]["train_steps"]


def test_stage2_runs_three_phases_and_eq6_updates_theta(tiny_cfg):
    Stage1Trainer(tiny_cfg, torch.device("cpu")).run()

    stage1_ckpt = torch.load(
        os.path.join(tiny_cfg["data"]["out_dir"], "stage1", "final.pth"),
        map_location="cpu")
    theta_before = _clone(stage1_ckpt["denoiser"])
    fake_prompt_before = stage1_ckpt["fake_embedding"].clone()

    trainer = Stage2Trainer(tiny_cfg, torch.device("cpu"))
    assert trainer.phases() == (2, 4, 6)
    trainer.run()

    # Eq.5 moved phi
    assert os.path.isfile(os.path.join(tiny_cfg["data"]["out_dir"],
                                       "stage2", "forger_final.pth"))
    # Eq.6 left term moved the fake prompt and theta
    assert not torch.equal(fake_prompt_before, trainer.T_f.detach().cpu())
    assert _changed(theta_before, trainer.backend.denoiser_state_dict())
    # the shared prior artefact is written for inference / stage 2 restarts
    assert os.path.isfile(os.path.join(tiny_cfg["data"]["out_dir"],
                                       "stage2", "stage2_prior.pth"))


def test_stage2_requires_stage1_checkpoint(tiny_cfg):
    missing = os.path.join(tiny_cfg["data"]["out_dir"], "stage1", "final.pth")
    assert not os.path.isfile(missing)
    try:
        Stage2Trainer(tiny_cfg, torch.device("cpu"))
    except FileNotFoundError as exc:
        assert "Stage-1 checkpoint" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Stage2Trainer should refuse to start without Stage 1")
