from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pandas as pd
import torch
from pydantic import BaseModel, Field
from tqdm.auto import tqdm

from radiosiren.data import ImageFitting
from radiosiren.model import Siren, SirenConfig

LOG_EVERY = 10


class TrainConfig(BaseModel):
    total_steps: int = Field(ge=1)
    weights_lr: float = Field(gt=0.0, default=1e-4)
    omegas_lr: float = Field(gt=0.0, default=0.2)
    model_out: Path | None = None
    history_out: Path | None = None

    tune_omega_parameters: bool = True
    use_scheduler: bool = True
    plateau_factor: float = Field(gt=0.0, lt=1.0, default=0.5)
    plateau_patience: int = Field(ge=1, default=30)
    plateau_min_lr: float = Field(gt=0.0, default=1e-6)

    compile_model: bool = True
    amp_dtype: str | None = "bf16"

    early_stop: bool = False
    early_stop_patience: int = Field(ge=1, default=3)
    early_stop_tolerance: float = Field(ge=0.0, default=1e-6)


@dataclass
class TrainResult:
    model_path: Path
    history_path: Path
    history: pd.DataFrame


def train(
    name: str,
    model_config: SirenConfig,
    train_config: TrainConfig,
    dataset: ImageFitting,
) -> TrainResult:

    if train_config.model_out is None or train_config.history_out is None:
        raise ValueError("model_out and history_out must be set before calling train()")

    device = torch.device(model_config.device_type)

    # Enable TF32 for matmul (free ~2x speedup on Ampere+ GPUs)
    torch.set_float32_matmul_precision("high")

    model = Siren(model_config)
    model.train()

    # torch.compile: fuse kernels, eliminate Python overhead
    if train_config.compile_model:
        model = torch.compile(model)

    weight_params = [
        parameter
        for pname, parameter in model.named_parameters()
        if "omega" not in pname
    ]
    optim_options = [{"params": weight_params, "lr": train_config.weights_lr}]

    if train_config.tune_omega_parameters:
        omega_params = [
            parameter
            for pname, parameter in model.named_parameters()
            if "omega" in pname
        ]
        optim_options.append({"params": omega_params, "lr": train_config.omegas_lr})

    optimizer = torch.optim.Adam(optim_options)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=train_config.plateau_factor,
        patience=train_config.plateau_patience,
        min_lr=train_config.plateau_min_lr,
    )

    # Resolve AMP dtype
    amp_dtype: torch.dtype | None = None
    if train_config.amp_dtype is not None:
        amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[
            train_config.amp_dtype
        ]

    history_rows: list[dict[str, Any]] = []
    best_loss = float("inf")
    patience_counter = 0

    pbar = tqdm(range(train_config.total_steps), desc=f"Training {name}")
    for step in pbar:
        # Sample directly from dataset (avoids DataLoader iterator overhead)
        coords, true_pixels = dataset[0]
        coords = coords.to(device, non_blocking=True).detach()
        true_pixels = true_pixels.to(device, non_blocking=True).detach()

        # AMP autocast for forward pass
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None
        ):
            model_output, _ = model(coords)
            loss = ((model_output - true_pixels) ** 2).mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if train_config.use_scheduler:
            scheduler.step(loss.item())

        # Log omegas only periodically (each .item() call forces a GPU sync)
        if step % LOG_EVERY == 0 or step == train_config.total_steps - 1:
            current_loss = float(loss.item())
            omegas = tuple(model.omegas_plain)
            row: dict[str, Any] = {"step": step, "loss": current_loss}
            for i, omega in enumerate(omegas):
                row[f"omega_{i}"] = omega
            history_rows.append(row)
            pbar.set_postfix(
                {
                    "loss": f"{current_loss:.6f}",
                    **{f"omega-{i}": omegas[i] for i in range(len(omegas))},
                }
            )

            # Early stopping: check at each log interval
            if train_config.early_stop:
                if best_loss - current_loss > train_config.early_stop_tolerance:
                    best_loss = current_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= train_config.early_stop_patience:
                        pbar.set_postfix_str(
                            f"Early stop at step {step} (no improvement for "
                            f"{patience_counter} checks)"
                        )
                        break

    history = pd.DataFrame(history_rows)

    # Unwrap compiled model for saving
    raw_model = cast(Siren, model._orig_mod if hasattr(model, "_orig_mod") else model)
    raw_model.save(train_config.model_out, overwrite=True)
    save_history(train_config.history_out, history)

    del model

    return TrainResult(
        model_path=train_config.model_out,
        history_path=train_config.history_out,
        history=history,
    )


def save_history(filename: str | Path, history: pd.DataFrame) -> None:
    """Save training history DataFrame to Parquet."""
    path = Path(filename).with_suffix(".parquet")
    history.to_parquet(path, index=False)


def load_history(filename: str | Path) -> pd.DataFrame:
    """Load training history from a Parquet file."""
    return pd.read_parquet(Path(filename).with_suffix(".parquet"))
