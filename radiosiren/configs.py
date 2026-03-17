from __future__ import annotations

from enum import Enum, auto
from typing import Literal

import numpy as np
import torch as tc

DeviceType = Literal["cpu", "cuda", "mps", "auto"]


# Keep this order!
_AVAILABLE_DEVICES: dict[str, bool] = {}
_AVAILABLE_DEVICES["cuda"] = tc.cuda.is_available()
_AVAILABLE_DEVICES["mps"] = tc.mps.is_available()
_AVAILABLE_DEVICES["cpu"] = tc.cpu.is_available()


class DataType(Enum):
    FP32 = auto()
    FP16 = auto()
    BF16 = auto()

    @classmethod
    def from_str(cls, value: str) -> "DataType":
        if not isinstance(value, str):
            raise TypeError(f"Invalid input type: {type(value).__name__} != str")
        if not value.strip():
            raise ValueError("Expected non-empty value input")

        key = value.strip().upper()

        try:
            return cls[key]
        except KeyError:
            raise ValueError(f"Unknown enum member {value!r}") from None

    def as_torch(self) -> tc.dtype:
        match self:
            case DataType.FP32:
                return tc.float32
            case DataType.FP16:
                return tc.float16
            case DataType.BF16:
                return tc.bfloat16

    def as_numpy(self) -> type[np.floating]:
        match self:
            case DataType.FP32:
                return np.float32
            case DataType.FP16 | DataType.BF16:
                return np.float16


def _auto_derive_device_type() -> tc.device:
    for name, is_available in _AVAILABLE_DEVICES.items():
        if is_available:
            return tc.device(name)

    raise OSError("Cannot find compatible device")


def _direct_derive_device_type(device: DeviceType) -> tc.device:
    if device not in _AVAILABLE_DEVICES:
        raise ValueError(
            f"Unknown device type {device!r}. "
            "Expected " + ", ".join(map(repr, _AVAILABLE_DEVICES.keys()))
        )

    if not _AVAILABLE_DEVICES[device]:
        raise OSError(f"Requested device type {device!r} is not available")

    return tc.device(device)


def derive_device_type(device: DeviceType = "auto") -> tc.device:
    if device == "auto":
        return _auto_derive_device_type()
    else:
        return _direct_derive_device_type(device)


def derive_data_type(dtype: str) -> DataType:
    return DataType.from_str(dtype)
