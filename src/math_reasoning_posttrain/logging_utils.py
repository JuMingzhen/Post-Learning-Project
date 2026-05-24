from __future__ import annotations

import os
from typing import Any


def apply_wandb_env(train_config: dict[str, Any]) -> None:
    project = train_config.get("wandb_project")
    if project:
        os.environ["WANDB_PROJECT"] = str(project)

    entity = train_config.get("wandb_entity")
    if entity:
        os.environ["WANDB_ENTITY"] = str(entity)

    group = train_config.get("wandb_group")
    if group:
        os.environ["WANDB_RUN_GROUP"] = str(group)

    mode = train_config.get("wandb_mode")
    if mode:
        os.environ["WANDB_MODE"] = str(mode)

