"""Malformed tensor contents and plugin metadata contents for crafted event files."""

import math
from types import MappingProxyType

from scripts.protowire import Wire

DT_FLOAT, DT_DOUBLE, DT_INT32, DT_UINT8 = 1, 2, 3, 4
DT_STRING, DT_COMPLEX64, DT_INT64, DT_BOOL = 7, 8, 9, 10
DT_BFLOAT16, DT_HALF, DT_UINT64, DT_FLOAT8 = 14, 19, 23, 24

TENSORS = MappingProxyType(
    {
        "float-no-values": (DT_FLOAT, (2, 2), b""),
        "float-too-few": (DT_FLOAT, (3,), Wire.packed(5, "f", [1.0])),
        "float-too-many": (DT_FLOAT, (), Wire.packed(5, "f", [1.0, 2.0, 3.0])),
        "content-short": (DT_FLOAT, (2, 2), Wire.blob(4, b"\x01\x02\x03")),
        "content-and-values": (
            DT_FLOAT,
            (2,),
            Wire.blob(4, b"\x00" * 8) + Wire.packed(5, "f", [1, 2]),
        ),
        "dim-negative": (DT_FLOAT, (-1,), Wire.packed(5, "f", [1.0])),
        "dim-overflow": (DT_FLOAT, (1 << 62, 4), Wire.packed(5, "f", [1.0])),
        "dim-huge": (DT_FLOAT, (1 << 40,), b""),
        "dim-zero": (DT_FLOAT, (3, 0), Wire.packed(5, "f", [1.0])),
        "unknown-rank": (
            DT_FLOAT,
            (),
            Wire.blob(2, Wire.uint(3, 1)) + Wire.packed(5, "f", [1.0]),
        ),
        "dtype-invalid": (0, (2,), Wire.packed(5, "f", [1, 2])),
        "dtype-unknown": (99, (2,), Wire.blob(4, b"\x00" * 8)),
        "dtype-negative": (-1, (1,), Wire.blob(4, b"\x00" * 4)),
        "half-in-float": (DT_HALF, (2,), Wire.packed(5, "f", [1.0, 2.0])),
        "half-values": (DT_HALF, (2,), Wire.packed(13, "varint", [0x3C00, 0x1FFFF])),
        "bfloat16-content": (DT_BFLOAT16, (3,), Wire.blob(4, b"\x80\x3f\xc0\x7f")),
        "float8-values": (DT_FLOAT8, (2,), Wire.packed(18, "varint", [1, 300])),
        "complex-odd": (DT_COMPLEX64, (2,), Wire.packed(9, "f", [1.0, 2.0, 3.0])),
        "bool-two": (DT_BOOL, (2,), Wire.packed(11, "varint", [2, 1])),
        "uint64-max": (DT_UINT64, (1,), Wire.packed(17, "varint", [(1 << 64) - 1])),
        "uint8-in-int-val": (DT_UINT8, (2,), Wire.packed(7, "varint", [-1, 1000])),
        "int32-in-int64-val": (DT_INT32, (1,), Wire.packed(10, "varint", [1 << 40])),
        "double-nan": (
            DT_DOUBLE,
            (3,),
            Wire.packed(6, "d", [math.nan, math.inf, -0.0]),
        ),
        "string-too-few": (DT_STRING, (3,), Wire.strings("a", "b")),
        "string-binary": (
            DT_STRING,
            (2,),
            Wire.strings(b"\xff\xfe", b"\x89PNG\r\n\x1a\n"),
        ),
        "string-in-float": (DT_FLOAT, (1,), Wire.strings("1.0")),
        "string-scalar-many": (DT_STRING, (), Wire.strings("x", "y")),
        "string-png": (DT_STRING, (3,), Wire.strings("1", "1", Wire.png())),
        "string-png-bad-size": (DT_STRING, (3,), Wire.strings("x", "-1", Wire.png())),
        "string-wav": (DT_STRING, (1, 2), Wire.strings(Wire.wav(), "label")),
        "string-json-odd": (
            DT_STRING,
            (),
            Wire.strings('{"a": NaN, "b": 1e999, "c": "\\ud800"}'),
        ),
        "resource-handle": (
            20,
            (1,),
            Wire.blob(14, Wire.blob(1, "dev") + Wire.uint(3, 5)),
        ),
        "variant-empty": (21, (1,), Wire.blob(15, b"")),
        "histogram-rows-short": (
            DT_DOUBLE,
            (3, 2),
            Wire.packed(6, "d", [0, 1, 2, 3, 4, 5]),
        ),
        "histogram-rows": (
            DT_DOUBLE,
            (2, 3),
            Wire.packed(6, "d", [0, 1, 2, 1, math.nan, -3]),
        ),
        "rank-three": (
            DT_FLOAT,
            (2, 2, 3),
            Wire.packed(5, "f", [float(n) for n in range(12)]),
        ),
        "pr-curve-rows": (
            DT_FLOAT,
            (6, 3),
            Wire.packed(5, "f", [float(n) for n in range(18)]),
        ),
        "pr-curve-short": (DT_FLOAT, (5, 3), Wire.packed(5, "f", [1.0] * 15)),
    }
)
PLUGIN_CONTENTS = MappingProxyType(
    {
        "none": b"",
        "garbage": b"\xff\xff\xff",
        "hparams-start": Wire.blob(
            3, Wire.blob(1, Wire.blob(1, "lr") + Wire.blob(2, Wire.f64(2, math.nan)))
        ),
        "hparams-experiment": Wire.blob(
            2, Wire.blob(4, Wire.blob(1, Wire.blob(1, "a")) + Wire.uint(2, 99))
        ),
        "pr-thresholds": Wire.uint(1, 1 << 40),
        "mesh": Wire.uint(2, 99)
        + Wire.packed(5, "varint", [-1, 3])
        + Wire.blob(3, "../m"),
        "layout": Wire.blob(
            1,
            Wire.blob(1, "c")
            + Wire.blob(2, Wire.blob(1, "t") + Wire.blob(2, Wire.blob(1, "["))),
        ),
        "text-markdown": Wire.uint(1, 7),
    }
)
