# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
import os
from typing import Optional

from omegaconf import OmegaConf

import dinov3.distributed as distributed

logger = logging.getLogger("dinov3")

try:
    import wandb
except ImportError:  # wandb is an optional dependency
    wandb = None


def init_wandb(cfg) -> Optional["wandb.sdk.wandb_run.Run"]:
    """Initialize a Weights & Biases run on the main process.

    Mirrors how the TensorBoard ``SummaryWriter`` is set up in the training loop:
    a single run is created on the main process only, gated by ``cfg.wandb.enabled``.

    Returns the wandb run, or ``None`` if wandb logging is disabled, the package
    is not installed, or this is not the main process.
    """
    wandb_cfg = OmegaConf.select(cfg, "wandb")
    if wandb_cfg is None or not wandb_cfg.get("enabled", False):
        return None
    if not distributed.is_main_process():
        return None
    if wandb is None:
        logger.warning(
            "wandb logging is enabled in the config but the `wandb` package is not installed; "
            "skipping. Install it with `pip install wandb`."
        )
        return None

    output_dir = cfg.train.output_dir
    # Derive a stable run name / id from the output directory so that resuming a
    # training run reattaches to the same wandb run instead of creating a new one.
    run_name = wandb_cfg.get("name", None) or os.path.basename(os.path.normpath(output_dir))
    run_id = wandb_cfg.get("id", None) or run_name

    run = wandb.init(
        project=wandb_cfg.get("project", "dinov3"),
        entity=wandb_cfg.get("entity", None),
        name=run_name,
        id=run_id,
        group=wandb_cfg.get("group", None),
        tags=list(wandb_cfg.get("tags", []) or []),
        notes=wandb_cfg.get("notes", "") or "",
        mode=wandb_cfg.get("mode", "online"),
        resume=wandb_cfg.get("resume", "allow"),
        dir=output_dir,
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    logger.info(f"Initialized wandb run '{run.name}' (id={run.id}) for project '{run.project}'")
    return run
