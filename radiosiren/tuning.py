"""Grid and random search utilities for hyperparameter tuning."""

import itertools
import math
import random
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator


SearchSpec = list[Any] | dict[str, list[float | int]]


def _expand_spec(spec: SearchSpec) -> list[Any]:
    """Expand a search spec into an explicit list of values.

    Accepts either:
    - A plain list: returned as-is.
    - A dict with exactly one generator key:
        - ``{"range": [start, stop]}`` or ``{"range": [start, stop, step]}``
          Integer range (like Python's ``range``).
        - ``{"linspace": [start, stop, count]}``
          Linearly spaced floats (like ``numpy.linspace``).
        - ``{"logspace": [start, stop, count]}``
          Log-spaced floats from *start* to *stop* (NOT powers of 10).
    """
    if isinstance(spec, list):
        return spec

    if not isinstance(spec, dict) or len(spec) != 1:
        raise ValueError(
            f"Search spec must be a list or a dict with one generator key, got {spec!r}"
        )

    key, args = next(iter(spec.items()))

    if key == "range":
        if len(args) not in (2, 3):
            raise ValueError(f"range expects [start, stop] or [start, stop, step], got {args!r}")
        return list(range(*[int(a) for a in args]))

    if key == "linspace":
        if len(args) != 3:
            raise ValueError(f"linspace expects [start, stop, count], got {args!r}")
        start, stop, count = args
        return np.linspace(float(start), float(stop), int(count)).tolist()

    if key == "logspace":
        if len(args) != 3:
            raise ValueError(f"logspace expects [start, stop, count], got {args!r}")
        start, stop, count = float(args[0]), float(args[1]), int(args[2])
        if start <= 0 or stop <= 0:
            raise ValueError(f"logspace start and stop must be positive, got {start}, {stop}")
        log_start, log_stop = math.log10(start), math.log10(stop)
        return np.logspace(log_start, log_stop, count).tolist()

    raise ValueError(f"Unknown generator key {key!r}. Expected 'range', 'linspace', or 'logspace'.")


class TuneConfig(BaseModel):
    strategy: Literal["grid", "random"] = "grid"
    n_trials: int = Field(ge=1, default=20)
    seed: int | None = None
    search: dict[str, SearchSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _expand_search_specs(self) -> "TuneConfig":
        self.search = {k: _expand_spec(v) for k, v in self.search.items()}
        return self


def generate_grid(search: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Return the cartesian product of all search values."""
    if not search:
        return [{}]
    keys = list(search.keys())
    values = [search[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def generate_random(
    search: dict[str, list[Any]], n_trials: int, seed: int | None = None
) -> list[dict[str, Any]]:
    """Sample n_trials random combinations from the search space."""
    rng = random.Random(seed)
    keys = list(search.keys())
    values = [search[k] for k in keys]
    combos: list[dict[str, Any]] = []
    for _ in range(n_trials):
        combo = {k: rng.choice(v) for k, v in zip(keys, values)}
        combos.append(combo)
    return combos


def apply_overrides(config_dict: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply dotted-key overrides to a nested config dict.

    E.g. ``{"model.hidden_features": 128}`` sets
    ``config_dict["model"]["hidden_features"] = 128``.
    """
    result = _deep_copy_dict(config_dict)
    for dotted_key, value in overrides.items():
        parts = dotted_key.split(".")
        target = result
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = value
    return result


def _deep_copy_dict(d: dict[str, Any]) -> dict[str, Any]:
    """Simple recursive dict copy (no need for copy.deepcopy overhead)."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = _deep_copy_dict(v)
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v
    return out
