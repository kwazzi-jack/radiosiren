"""CLI for radiosiren: train and tune commands."""

from pathlib import Path

import click
import pandas as pd
import torch
import yaml
from pydantic import BaseModel

from radiosiren.configs import derive_device_type
from radiosiren.data import DataConfig, ImageFitting
from radiosiren.model import SirenConfig
from radiosiren.slurm import SlurmConfig
from radiosiren.training import TrainConfig, TrainResult, train
from radiosiren.tuning import (
    TuneConfig,
    apply_overrides,
    generate_grid,
    generate_random,
)


class ExperimentConfig(BaseModel):
    name: str = "experiment"
    data: DataConfig
    model: SirenConfig
    training: TrainConfig
    tune: TuneConfig | None = None
    slurm: SlurmConfig | None = None


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path) as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise click.ClickException(
            f"Config file must be a YAML mapping, got {type(raw).__name__}"
        )
    return ExperimentConfig.model_validate(raw)


def _resolve_device(
    model_config: SirenConfig, device_override: str | None
) -> SirenConfig:
    """Resolve 'auto' device and apply CLI override."""
    device_type = device_override or model_config.device_type
    if device_type == "auto":
        resolved = derive_device_type("auto")
        device_type = resolved.type
    return model_config.model_copy(update={"device_type": device_type})


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.dump(
            config.model_dump(mode="json"), f, default_flow_style=False, sort_keys=False
        )


def _final_loss(result: TrainResult) -> float:
    if result.history.empty:
        return float("nan")
    return float(result.history["loss"].iloc[-1])


def _best_loss(result: TrainResult) -> tuple[float, int]:
    """Return (best_loss, step_at_best) from the training history."""
    if result.history.empty:
        return float("nan"), -1
    idx: int = int(result.history["loss"].idxmin())
    best_loss = float(result.history["loss"].iloc[idx])
    best_step = int(result.history["step"].iloc[idx])
    return best_loss, best_step


@click.group()
def cli() -> None:
    """radiosiren: SIREN neural networks for radio astronomy."""


@cli.command()
@click.argument("config", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output-dir", type=click.Path(path_type=Path), default="runs")
@click.option("--steps", type=int, default=None, help="Override total_steps")
@click.option(
    "--device", type=click.Choice(["auto", "cuda", "mps", "cpu"]), default=None
)
@click.option(
    "--name", "run_name", type=str, default=None, help="Override experiment name"
)
@click.option("--slurm", "use_slurm", is_flag=True, help="Submit as a SLURM job via submitit")
@click.option("--slurm-local", "use_slurm_local", is_flag=True, help="Test submitit locally (no SLURM needed)")
def train_cmd(
    config: Path,
    output_dir: Path,
    steps: int | None,
    device: str | None,
    run_name: str | None,
    use_slurm: bool,
    use_slurm_local: bool,
) -> None:
    """Train a SIREN model from a YAML config."""
    exp = load_config(config)

    if use_slurm or use_slurm_local:
        from radiosiren.slurm import submit_train

        slurm = exp.slurm or SlurmConfig()
        job_id = submit_train(
            config, output_dir, device, run_name, steps, slurm,
            local=use_slurm_local, name=run_name or exp.name,
        )
        click.echo(f"Submitted {'local' if use_slurm_local else 'SLURM'} job {job_id}")
        return

    # Apply CLI overrides
    if run_name is not None:
        exp = exp.model_copy(update={"name": run_name})
    if steps is not None:
        exp = exp.model_copy(
            update={"training": exp.training.model_copy(update={"total_steps": steps})}
        )

    exp = exp.model_copy(update={"model": _resolve_device(exp.model, device)})

    # Set up output directory
    run_dir = output_dir / exp.name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Set output paths
    exp = exp.model_copy(
        update={
            "training": exp.training.model_copy(
                update={
                    "model_out": run_dir / "model.pth",
                    "history_out": run_dir / "history.parquet",
                }
            )
        }
    )

    # Save resolved config for reproducibility
    save_config(exp, run_dir / "config.yaml")

    # Load dataset and train
    click.echo(f"Training '{exp.name}' → {run_dir}")
    dataset = ImageFitting(
        filename=exp.data.filename,
        sidelength=exp.data.sidelength,
        pixels_per_iter=exp.data.pixels_per_iter,
        weighted_selection=exp.data.weighted_selection,
        x0=exp.data.x0,
        y0=exp.data.y0,
    )

    result = train(exp.name, exp.model, exp.training, dataset)

    best_loss_val, best_step = _best_loss(result)
    click.echo(
        f"Done. Final loss: {_final_loss(result):.6f}, best loss: {best_loss_val:.6f} (step {best_step})"
    )
    click.echo(f"Model: {result.model_path}")
    click.echo(f"History: {result.history_path}")


@cli.command("tune")
@click.argument("config", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output-dir", type=click.Path(path_type=Path), default="runs")
@click.option(
    "--device", type=click.Choice(["auto", "cuda", "mps", "cpu"]), default="auto"
)
@click.option("--slurm", "use_slurm", is_flag=True, help="Submit as a SLURM job via submitit")
@click.option("--slurm-local", "use_slurm_local", is_flag=True, help="Test submitit locally (no SLURM needed)")
def tune_cmd(config: Path, output_dir: Path, device: str | None, use_slurm: bool, use_slurm_local: bool) -> None:
    """Run a hyperparameter sweep from a YAML config."""
    exp = load_config(config)

    if exp.tune is None:
        raise click.ClickException("Config must have a 'tune' section for tuning.")

    if use_slurm or use_slurm_local:
        from radiosiren.slurm import submit_tune

        slurm = exp.slurm or SlurmConfig()
        job_id = submit_tune(config, output_dir, device, slurm, local=use_slurm_local, name=exp.name)
        click.echo(f"Submitted {'local' if use_slurm_local else 'SLURM'} job {job_id}")
        return

    tune = exp.tune

    exp = exp.model_copy(update={"model": _resolve_device(exp.model, device)})
    if tune.strategy == "grid":
        combos = generate_grid(tune.search)
    else:

        combos = generate_random(tune.search, tune.n_trials, tune.seed)

    n_runs = len(combos)
    click.echo(f"Sweep '{exp.name}': {n_runs} runs ({tune.strategy})")

    # Set up output directory
    sweep_dir = output_dir / exp.name
    sweep_dir.mkdir(parents=True, exist_ok=True)

    # Save base config
    save_config(exp, sweep_dir / "config.yaml")

    # Load dataset once
    click.echo("Loading dataset...")
    dataset = ImageFitting(
        filename=exp.data.filename,
        sidelength=exp.data.sidelength,
        pixels_per_iter=exp.data.pixels_per_iter,
        weighted_selection=exp.data.weighted_selection,
        x0=exp.data.x0,
        y0=exp.data.y0,
    )

    # Get base config as dict for override application
    base_dict = exp.model_dump(mode="json")

    # Track results for summary
    summary_rows: list[dict[str, object]] = []
    param_keys = sorted(tune.search.keys())

    for i, combo in enumerate(combos):
        run_dir = sweep_dir / f"run_{i:03d}"
        run_dir.mkdir(parents=True, exist_ok=True)

        # Apply overrides to get run-specific config
        run_dict = apply_overrides(base_dict, combo)
        run_exp = ExperimentConfig.model_validate(run_dict)

        # Set output paths for this run
        run_exp = run_exp.model_copy(
            update={
                "training": run_exp.training.model_copy(
                    update={
                        "model_out": run_dir / "model.pth",
                        "history_out": run_dir / "history.parquet",
                    }
                )
            }
        )

        save_config(run_exp, run_dir / "config.yaml")

        run_label = ", ".join(f"{k}={combo[k]}" for k in param_keys if k in combo)
        click.echo(f"\n[{i + 1}/{n_runs}] {run_label}")

        result = train(
            f"{exp.name}/run_{i:03d}", run_exp.model, run_exp.training, dataset
        )

        final_loss = _final_loss(result)
        best_loss_val, best_step = _best_loss(result)

        row: dict[str, object] = {"run_id": f"run_{i:03d}"}
        for k in param_keys:
            row[k] = combo.get(k)
        row["final_loss"] = final_loss
        row["best_loss"] = best_loss_val
        row["best_step"] = best_step
        summary_rows.append(row)

        # Free GPU memory between runs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Write summary
    summary = pd.DataFrame(summary_rows)
    summary_path = sweep_dir / "summary.parquet"
    summary.to_parquet(summary_path, index=False)

    click.echo(f"\nSummary written to {summary_path}")

    # Print best run (by best loss achieved, not final loss)
    best_idx = summary["best_loss"].idxmin()
    best = summary.loc[best_idx]
    click.echo(
        f"Best run: {best['run_id']} "
        f"(best_loss={best['best_loss']:.6f} at step {best['best_step']:.0f}, "
        f"final_loss={best['final_loss']:.6f})"
    )
