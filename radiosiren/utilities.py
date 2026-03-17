from typing import Literal, SupportsFloat

import numpy as np


def precision_format(
    value: SupportsFloat, n: int = 2, option: Literal["f", "g", "e"] = "f"
) -> str:
    """Format a scalar to n significant digits.

    Args:
        value (SupportsFloat): Numeric scalar to format (must support float conversion).
        n (int): Number of significant digits (must be >= 1).
        option (Literal["f", "g", "e"]): Format type: 'f' for fixed-point, 'g' for general, 'e' for exponential.

    Returns:
        String representation rounded to n significant figures.
    """
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be an integer >= 1, got {n!r}")

    # np.generic.item() avoids a potential precision-losing __float__
    # on extended-precision types (np.float128, np.longdouble)
    if isinstance(value, np.generic):
        value_float = float(value.item())
    else:
        # Covers int, float, and any SupportsFloat (including pandas scalars)
        value_float = float(value)

    return format(value_float, f".{n}{option}")


def sanitize_name(text: str) -> str:
    return " ".join(map(str.title, text.split("_")))


def unsanitize_name(text: str) -> str:
    return "_".join(map(str.lower, text.split(" ")))
