import sys
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from PIL import Image
from pydantic import BaseModel, field_validator
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Normalize, Resize, ToTensor


class DataConfig(BaseModel):
    filename: Path
    sidelength: int = -1  # -1 = full image
    pixels_per_iter: int = -1  # -1 = all non-NaN pixels
    weighted_selection: bool = False
    x0: int | None = None  # crop origin row (top-left)
    y0: int | None = None  # crop origin column (top-left)

    @field_validator("sidelength")
    @classmethod
    def _check_sidelength(cls, v: int) -> int:
        if v != -1 and v < 2:
            raise ValueError("sidelength must be -1 (full image) or >= 2")
        return v

    @field_validator("pixels_per_iter")
    @classmethod
    def _check_pixels_per_iter(cls, v: int) -> int:
        if v != -1 and v < 1:
            raise ValueError("pixels_per_iter must be -1 (all pixels) or >= 1")
        return v


def get_meerkat_image(
    filename: str | Path,
    sidelength: int,
    x0: int | None = None,
    y0: int | None = None,
) -> tuple[torch.Tensor, int]:
    """Load and preprocess a FITS image crop.

    Returns the transformed image tensor and the resolved sidelength.
    """
    with fits.open(filename) as hdul:
        x_dim, y_dim = hdul[0].data.shape  # pyright: ignore[reportAttributeAccessIssue]

        # Resolve sidelength=-1 to full image
        if sidelength == -1:
            sidelength = min(x_dim, y_dim)

        if x0 is not None and y0 is not None:
            # Explicit origin: crop from (x0, y0) with size sidelength
            x_min, y_min = x0, y0
            x_max, y_max = x0 + sidelength, y0 + sidelength
            # Clamp to image bounds
            x_max = min(x_max, x_dim)
            y_max = min(y_max, y_dim)
        else:
            # Default: center on (6000, 5000)
            dim_max = min(x_dim, y_dim)
            x_min, y_min = int(6000 - sidelength / 2), int(5000 - sidelength / 2)
            x_max, y_max = int(6000 + sidelength / 2), int(5000 + sidelength / 2)
            if x_max > dim_max:
                dx = x_max - dim_max
                x_max = dim_max
                x_min = max(0, x_min - dx)
            if y_max > dim_max:
                dy = y_max - dim_max
                y_max = dim_max
                y_min = max(0, y_min - dy)

        print(f"Reading FITS {filename} x:{x_min}-{x_max}, y:{y_min}-{y_max}")
        data = (
            hdul[0]
            .data[  # pyright: ignore[reportAttributeAccessIssue]
                x_min:x_max, y_min:y_max
            ]
            .astype(np.float32)
        )

    data = data - np.nanmin(data)
    data += 1e-5
    data = np.log(data)
    data = data - np.nanmin(data)
    data = data / np.nanmax(data)
    img = Image.fromarray(data)
    del data
    transform = Compose(
        [
            Resize(sidelength),
            ToTensor(),
            Normalize(torch.Tensor([0.5]), torch.Tensor([0.5])),
        ]
    )

    return transform(img), sidelength  # type: ignore


def generate_coordinate_grid(sidelength: int, dim: int = 2) -> torch.Tensor:
    """Generates a flattened grid of (x,y,...) coordinates in a range of -1 to 1."""
    tensors = tuple(dim * [torch.linspace(-1, 1, steps=sidelength)])
    mgrid = torch.stack(torch.meshgrid(*tensors, indexing="ij"), dim=-1)
    mgrid = mgrid.reshape(-1, dim)
    return mgrid


class ImageFitting(Dataset):
    def __init__(
        self,
        filename: str | Path,
        sidelength: int,
        pixels_per_iter: int = 256**2,
        weighted_selection: bool = False,
        x0: int | None = None,
        y0: int | None = None,
    ):
        super().__init__()

        img, sidelength = get_meerkat_image(filename, sidelength, x0=x0, y0=y0)
        self.sidelength = sidelength

        self.pixels = img.permute(1, 2, 0).view(-1, 1)
        self.coords = generate_coordinate_grid(sidelength, 2)

        # Remove NaNs so that network doesn't see them during training
        NaN_mask = ~torch.isnan(self.pixels.reshape(-1))
        N_Nans = torch.sum(~NaN_mask)
        if N_Nans > 0:
            print(
                "Removing {0} pixels with NaN values from training, {1:.2f}% of all pixels".format(
                    N_Nans, N_Nans / sidelength**2 * 100
                )
            )
            if N_Nans == sidelength**2:
                print("All pixels are Nans... exiting.")
                sys.exit()
        self.pixels_noNan = self.pixels[NaN_mask]
        self.coords_noNan = self.coords[NaN_mask, :]
        self.N_noNan_pixels = self.pixels_noNan.shape[0]

        # Resolve pixels_per_iter=-1 to all non-NaN pixels
        if pixels_per_iter == -1:
            pixels_per_iter = self.N_noNan_pixels
        self.N_pixels_per_iter = pixels_per_iter

        print(
            "Network will see {0} pixels during training, {1:.2f}% of non-NaN pixels".format(
                self.N_pixels_per_iter, self.N_pixels_per_iter / self.N_noNan_pixels * 100
            )
        )

        if weighted_selection:
            self.P = 1 + self.pixels_noNan.reshape(-1).numpy()
            self.P /= np.sum(self.P)
        else:
            self.P = None

    def __len__(self):
        return 1

    def get_coords(self):
        return self.coords

    def get_pixels(self):
        return self.pixels

    def __getitem__(self, idx):
        if idx > 0:
            raise IndexError
        idx = np.random.choice(
            self.N_noNan_pixels, self.N_pixels_per_iter, replace=False, p=self.P
        )
        pixels = self.pixels_noNan[idx, :]
        coords = self.coords_noNan[idx, :]
        return coords, pixels
