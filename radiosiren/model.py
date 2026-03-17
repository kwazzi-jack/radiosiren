from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch as tc
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from torch import nn

from radiosiren.configs import derive_data_type, derive_device_type

SirenInput = NDArray[np.floating]
SirenOutput = NDArray[np.floating]
ActivationMap = dict[str, tc.Tensor]


class SirenConfig(BaseModel):
    in_features: int = Field(ge=1)
    out_features: int = Field(ge=1)
    hidden_features: int = Field(ge=1)
    number_hidden_layers: int = Field(ge=1)
    use_bias: bool
    outermost_linear: bool
    first_omega_value: float = Field(gt=0.0)
    hidden_omega_value: float = Field(gt=0.0)
    omega_scaler: Literal["exp_log", "softplus"] = "exp_log"
    device_type: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    data_type: Literal["fp32", "fp16", "bf16"] = "fp32"


class SineLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        omega_value: float,
        omega_scaler: Literal["exp_log", "softplus"],
        is_first: bool,
        use_bias: bool,
        device: tc.device,
        data_type: tc.dtype,
    ) -> None:
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.is_first = is_first

        # Choose parameterization
        if omega_scaler == "exp_log":
            omega_init = tc.log(tc.tensor(omega_value, device=device, dtype=data_type))
            self.omega_transform = tc.exp

        elif omega_scaler == "softplus":
            omega_init = tc.log(
                tc.expm1(tc.tensor(omega_value, device=device, dtype=data_type))
            )
            self.omega_transform = nn.functional.softplus

        else:
            raise ValueError(f"Unknown omega scaler {omega_scaler!r}")

        # Single trainable parameter
        self.omega = nn.Parameter(omega_init)

        # Linear layer
        self.linear = nn.Linear(
            in_features=self.in_features,
            out_features=self.out_features,
            bias=use_bias,
            device=device,
            dtype=data_type,
        )

        # Weight init uses *initial omega value*
        self._init_weights(omega_value)

    @property
    def positive_omega(self) -> tc.Tensor:
        return self.omega_transform(self.omega)

    def _init_weights(self, omega_value: float) -> None:
        with tc.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 1 / self.in_features)
            else:
                bound = np.sqrt(6 / self.in_features) / omega_value
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, input: tc.Tensor) -> tc.Tensor:
        return tc.sin(self.positive_omega * self.linear(input))

    def forward_with_intermediate(
        self, input: tc.Tensor
    ) -> tuple[tc.Tensor, tc.Tensor]:
        intermediate = self.positive_omega * self.linear(input)
        return tc.sin(intermediate), intermediate


class Siren(nn.Module):
    def __init__(self, config: SirenConfig):
        super().__init__()

        # Save config
        self.config = config

        # Derive device and datatype
        self.device = derive_device_type(config.device_type)
        self.data_type = derive_data_type(config.data_type).as_torch()

        layers = []
        layers.append(
            SineLayer(
                in_features=config.in_features,
                out_features=config.hidden_features,
                omega_value=config.first_omega_value,
                omega_scaler=config.omega_scaler,
                is_first=True,
                use_bias=config.use_bias,
                device=self.device,
                data_type=self.data_type,
            )
        )

        for _ in range(config.number_hidden_layers):
            layers.append(
                SineLayer(
                    in_features=config.hidden_features,
                    out_features=config.hidden_features,
                    omega_value=config.hidden_omega_value,
                    omega_scaler=config.omega_scaler,
                    is_first=False,
                    use_bias=config.use_bias,
                    device=self.device,
                    data_type=self.data_type,
                )
            )

        if config.outermost_linear:
            final_linear = nn.Linear(
                config.hidden_features,
                config.out_features,
                device=self.device,
                dtype=self.data_type,
            )
            with tc.no_grad():
                final_linear.weight.uniform_(
                    -np.sqrt(6 / config.hidden_features) / config.hidden_omega_value,
                    np.sqrt(6 / config.hidden_features) / config.hidden_omega_value,
                )
            layers.append(final_linear)
        else:
            layers.append(
                SineLayer(
                    in_features=config.hidden_features,
                    out_features=config.out_features,
                    omega_value=config.hidden_omega_value,
                    omega_scaler=config.omega_scaler,
                    is_first=False,
                    use_bias=config.use_bias,
                    device=self.device,
                    data_type=self.data_type,
                )
            )

        self.net = nn.Sequential(*layers)

    @property
    def omegas(self) -> list[tc.Tensor]:
        return [
            layer.positive_omega
            for layer in self.net.modules()
            if isinstance(layer, SineLayer)
        ]

    @property
    def omegas_plain(self) -> list[float]:
        return [
            layer.omega.item()
            for layer in self.net.modules()
            if isinstance(layer, SineLayer)
        ]

    def forward(
        self, coords: tc.Tensor, require_grad: bool = False
    ) -> tuple[tc.Tensor, tc.Tensor]:
        if require_grad:
            coords = coords.clone().detach().requires_grad_(True)
        output = self.net(coords)
        return output, coords

    def forward_with_activations(
        self, coords: tc.Tensor, require_grad: bool = False, retain_grad: bool = False
    ) -> ActivationMap:

        if require_grad:
            x = coords.clone().detach().requires_grad_(True)
        else:
            x = coords

        activations: ActivationMap = {"input": x}

        for idx, layer in enumerate(self.net):
            layer_name = f"{type(layer).__name__}_{idx}"

            if isinstance(layer, SineLayer):
                x, pre_activation = layer.forward_with_intermediate(x)
                activations[f"{layer_name}.pre"] = pre_activation
            else:
                x = layer(x)

            if retain_grad:
                x.retain_grad()

            activations[f"{layer_name}.out"] = x

        return activations

    @staticmethod
    def parse_model_file_path(path: str | Path) -> Path:
        if not isinstance(path, (str, Path)):
            raise TypeError(
                f"Invalid model path type {type(path).__name__}. Expected str or Path"
            )

        if isinstance(path, str) and len(path) == 0:
            raise ValueError("Model path must be non-empty")

        if isinstance(path, str):
            parsed_path = Path(path).resolve()
        else:
            parsed_path = path.resolve()

        if not parsed_path.parent.exists():
            raise FileNotFoundError(f"Directory '{parsed_path.parent}' does not exist")

        return parsed_path

    def save(self, path: str | Path, overwrite: bool = False) -> None:
        # Parse model file path
        parsed_path = Siren.parse_model_file_path(path)

        if parsed_path.exists() and not overwrite:
            raise FileExistsError(
                f"File exists at '{parsed_path}'. Rerun with 'overwrite=True' to overwrite"
            )

        # Delete any file that is there
        if parsed_path.exists():
            parsed_path.unlink()

        # Save config and state
        tc.save(
            {"config": self.config.model_dump(), "state_dict": self.state_dict()},
            parsed_path,
        )

    @classmethod
    def load(
        cls, path: str | Path, *, map_location: str | tc.device | None = None
    ) -> "Siren":
        # Parse model file path
        parsed_path = Siren.parse_model_file_path(path)

        if not parsed_path.exists():
            raise FileNotFoundError(f"File '{parsed_path}' does not exist")

        # Load checkpoint from path
        checkpoint = tc.load(path, map_location=map_location)

        # Get contents
        config = SirenConfig(**checkpoint["config"])
        model = cls(config)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        # Return loaded model (in eval mode)
        return model

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        optimizer: tc.optim.Optimizer | None = None,
        step: int | None = None,
        **extra: Any,
    ) -> None:
        # Parse model file path
        parsed_path = Siren.parse_model_file_path(path)

        if parsed_path.exists():
            raise FileExistsError(
                f"File exists at '{parsed_path}'. Move/delete and then rerun"
            )

        # Delete any file that is there
        if parsed_path.exists():
            parsed_path.unlink()

        # Populate checkpoint dictionary
        payload: dict[str, Any] = {
            "config": self.config.model_dump(),
            "state_dict": self.state_dict(),
        }

        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()

        if step is not None:
            payload["step"] = step

        if len(extra) != 0:
            payload["extra"] = extra

        # Save config and state
        tc.save(payload, parsed_path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        *,
        optimizer: tc.optim.Optimizer | None = None,
        map_location: str | tc.device | None = None,
    ) -> tuple["Siren", dict[str, Any]]:

        # Parse model file path
        parsed_path = Siren.parse_model_file_path(path)

        if not parsed_path.exists():
            raise FileNotFoundError(f"File '{parsed_path}' does not exist")

        # Load checkpoint from path
        checkpoint = tc.load(path, map_location=map_location)

        # Quick check
        if optimizer is not None and "optimizer" not in checkpoint:
            raise KeyError(f"'optimizer' not found in model file: '{parsed_path}'")

        # Get contents
        config = SirenConfig(**checkpoint["config"])
        model = cls(config)
        model.load_state_dict(checkpoint["state_dict"])

        if optimizer is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])

        # Return in train mode (default)
        return model, checkpoint

    def summary(self) -> dict[str, Any]:
        return {
            "num_layers": sum(1 for _ in self.net),
            "num_sine_layers": sum(isinstance(m, SineLayer) for m in self.modules()),
            "omega_stats": {
                "min": min(o.item() for o in self.omegas),
                "max": max(o.item() for o in self.omegas),
                "mean": float(tc.stack(self.omegas).mean()),
            },
            "num_parameters": sum(p.numel() for p in self.parameters()),
        }

    def as_numpy_function(
        self,
        *,
        require_grad: bool = False,
        copy_input: bool = False,
    ) -> Callable[[np.ndarray], np.ndarray | tuple[np.ndarray, np.ndarray]]:

        self.eval()

        device = self.device
        dtype = self.data_type

        def to_tensor(x_np: np.ndarray) -> tc.Tensor:
            if not isinstance(x_np, np.ndarray):
                raise TypeError(f"Expected np.ndarray, got {type(x_np).__name__}")

            x = tc.from_numpy(x_np)
            if copy_input:
                x = x.clone()

            return x.to(device=device, dtype=dtype)

        if require_grad:

            @tc.enable_grad()
            def func_with_grad(x_np: np.ndarray):
                x = to_tensor(x_np)
                x.requires_grad_(True)

                y, coords = self(x, require_grad=True)

                grads = tc.autograd.grad(
                    outputs=y,
                    inputs=coords,
                    grad_outputs=tc.ones_like(y),
                    create_graph=False,
                    retain_graph=False,
                )[0]

                return (
                    y.detach().cpu().numpy(),
                    grads.detach().cpu().numpy(),
                )

            return func_with_grad

        else:

            @tc.no_grad()
            def func_no_grad(x_np: np.ndarray):
                x = to_tensor(x_np)
                y, _ = self(x, require_grad=False)
                return y.cpu().numpy()

            return func_no_grad
