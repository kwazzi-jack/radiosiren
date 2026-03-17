from pathlib import Path

import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots
import torch
from matplotlib import ticker

from radiosiren.diffops import laplace

plt.style.use(("ieee", "no-latex"))


def plot_tu_vs_nt_loss(
    tu_history: pd.DataFrame,
    nt_history: pd.DataFrame,
    *,
    title: str = "SIREN Training History:\nWith-Tuning vs Without-Tuning Omega",
    save_path: str | Path = "siren-tu-vs-nt-loss-history.png",
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(10, 5), dpi=150)
    fig.suptitle(title)

    ax.plot(tu_history["step"], tu_history["loss"], linewidth=1.8, label="With Tuning")
    ax.plot(nt_history["step"], nt_history["loss"], linewidth=1.8, linestyle="--", label="Without Tuning")

    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())
    ax.legend(framealpha=0.3)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def plot_reconstruction(
    model: torch.nn.Module,
    all_coords: torch.Tensor,
    all_pixels: torch.Tensor,
    sidelength: int,
    history: pd.DataFrame,
    *,
    device: str | torch.device = "cuda",
    batch_size: int = 2048,
    save_path: str | Path | None = None,
) -> None:
    """Plot original vs reconstructed image, gradient, laplacian, residual, and loss."""
    model.eval()
    num_pixels = sidelength**2

    full_model_output = torch.empty_like(all_pixels)
    full_grad_output = torch.zeros(all_pixels.shape[0], 2, device=all_pixels.device)
    full_laplace_output = torch.empty_like(all_pixels)

    num_batches = (num_pixels + batch_size - 1) // batch_size

    for i in range(num_batches):
        start = i * batch_size
        end = min((i + 1) * batch_size, num_pixels)

        batch_coords = (
            all_coords[start:end, :]
            .to(device)
            .float()
            .clone()
            .detach()
            .requires_grad_(True)
        )
        model_output, model_coords = model(batch_coords)

        img_grad = torch.autograd.grad(
            model_output,
            model_coords,
            grad_outputs=torch.ones_like(model_output),
            create_graph=True,
            allow_unused=True,
        )[0]
        img_laplacian = laplace(model_output, model_coords)

        full_model_output[start:end, :] = model_output.detach()
        full_grad_output[start:end, :] = img_grad.detach()
        full_laplace_output[start:end, :] = img_laplacian.detach()

    steps = history["step"]
    losses = history["loss"]

    vmin = all_pixels.min().item()
    vmax = all_pixels.max().item()

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), dpi=150)
    axes = axes.flatten()

    c0 = axes[0].imshow(
        all_pixels.cpu().view(sidelength, sidelength).detach().numpy(),
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
    )
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    c1 = axes[1].imshow(
        full_model_output.cpu().view(sidelength, sidelength).detach().numpy(),
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
    )
    axes[1].set_title("Reconstructed Image")
    axes[1].axis("off")

    grad_magnitude = (
        full_grad_output.norm(dim=-1)
        .cpu()
        .view(sidelength, sidelength)
        .detach()
        .numpy()
    )
    c2 = axes[2].imshow(grad_magnitude, cmap="magma")
    axes[2].set_title("Gradient Magnitude")
    axes[2].axis("off")

    laplacian_output = (
        full_laplace_output.cpu().view(sidelength, sidelength).detach().numpy()
    )
    c3 = axes[3].imshow(
        laplacian_output, cmap="seismic", norm=colors.CenteredNorm(halfrange=100)
    )
    axes[3].set_title("Laplacian")
    axes[3].axis("off")

    residual = (
        (all_pixels - full_model_output)
        .cpu()
        .view(sidelength, sidelength)
        .detach()
        .numpy()
    )
    c4 = axes[4].imshow(residual, cmap="seismic", norm=colors.CenteredNorm())
    axes[4].set_title("Residual Error")
    axes[4].axis("off")

    axes[5].plot(steps, losses)
    axes[5].set_title("Training Loss")
    axes[5].set_xlabel("Step")
    axes[5].set_ylabel("MSE Loss")

    plt.colorbar(c0, ax=axes[0], shrink=0.5)
    plt.colorbar(c1, ax=axes[1], shrink=0.5)
    plt.colorbar(c2, ax=axes[2], shrink=0.5)
    plt.colorbar(c3, ax=axes[3], shrink=0.5)
    plt.colorbar(c4, ax=axes[4], shrink=0.5)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path)
    plt.show()
