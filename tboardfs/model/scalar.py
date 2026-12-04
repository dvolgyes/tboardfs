from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Scalar:
    """Scalar value and its NumPy dtype.

    :ivar value: scalar value
    :ivar dtype: NumPy dtype for the scalar
    :ivar narrow: TensorProto dtype of a narrow float source, such as
        bfloat16, whose value comes as float32; 0 for other sources
    """

    value: Any
    dtype: np.dtype
    narrow: int = 0
