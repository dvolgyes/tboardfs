"""Write event files whose records are malformed protobuf or wrong TensorBoard events.

Each case is one event file: a header record, a valid scalar, then the crafted
records. The records are raw protobuf wire bytes, so they can carry encodings
that a protobuf library never writes. The Python tests and the Rust fuzz
harness read the same files from ``tests/data/crafted-events``.
"""

import argparse
import math
from collections.abc import Iterator
from pathlib import Path

from scripts.crafted_payloads import (
    DT_FLOAT,
    DT_INT64,
    DT_STRING,
    PLUGIN_CONTENTS,
    TENSORS,
)
from scripts.protowire import EGROUP, I32, LEN, SGROUP, VARINT, Wire

PLUGINS = (
    "scalars", "histograms", "images", "audio", "text", "pr_curves", "mesh",
    "hparams", "custom_scalars", "tensors", "videos", "graph_keras_model",
    "graph_run_metadata", "graph_run_metadata_graph", "graph_tagged_run_metadata",
    "projector", "profile", "other/plugin", "",
)  # fmt: skip
DIRECTORY = Path(__file__).resolve().parents[1] / "tests/data/crafted-events"

Cases = Iterator[tuple[str, list[bytes]]]


class _Cases:
    """Groups of crafted cases; each yields file names and their records."""

    @staticmethod
    def wire() -> Cases:
        """Records that break protobuf wire rules, or use rare valid encodings."""
        loss = Wire.value("loss", Wire.f32(2, 1.0))
        yield (
            "step-as-bytes",
            [Wire.f64(1, 2.0) + Wire.blob(2, b"\x01") + Wire.summary(loss)],
        )
        yield (
            "wall-time-as-varint",
            [Wire.uint(1, 5) + Wire.uint(2, 1) + Wire.summary(loss)],
        )
        yield "summary-as-varint", [Wire.event(Wire.uint(5, 1))]
        yield "summary-as-fixed32", [Wire.event(Wire.key(5, I32) + b"\x00\x00\x00\x00")]
        yield (
            "tag-as-varint",
            [Wire.event(Wire.summary(Wire.uint(1, 7) + Wire.f32(2, 1.0)))],
        )
        yield (
            "simple-value-as-double",
            [Wire.event(Wire.summary(Wire.value("loss", Wire.f64(2, 1.0))))],
        )
        yield (
            "simple-value-as-varint",
            [Wire.event(Wire.summary(Wire.value("loss", Wire.uint(2, 1))))],
        )
        yield (
            "dtype-as-bytes",
            [
                Wire.event(
                    Wire.summary(Wire.value("t", Wire.blob(8, Wire.blob(1, b"\x01"))))
                )
            ],
        )
        yield (
            "float-packed-odd-length",
            [
                Wire.event(
                    Wire.summary(
                        Wire.value(
                            "t", Wire.tensor(DT_FLOAT, (2,), Wire.blob(5, b"\x00" * 5))
                        )
                    )
                )
            ],
        )
        yield (
            "float-unpacked",
            [
                Wire.event(
                    Wire.summary(
                        Wire.value(
                            "t",
                            Wire.tensor(
                                DT_FLOAT, (2,), Wire.f32(5, 1.0), Wire.f32(5, 2.0)
                            ),
                        )
                    )
                )
            ],
        )
        yield (
            "float-packed-and-unpacked",
            [
                Wire.event(
                    Wire.summary(
                        Wire.value(
                            "t",
                            Wire.tensor(
                                DT_FLOAT,
                                (3,),
                                Wire.packed(5, "f", [1.0, 2.0]),
                                Wire.f32(5, 3.0),
                            ),
                        )
                    )
                )
            ],
        )
        yield (
            "int64-packed-unterminated",
            [
                Wire.event(
                    Wire.summary(
                        Wire.value(
                            "t", Wire.tensor(DT_INT64, (2,), Wire.blob(10, b"\x01\x80"))
                        )
                    )
                )
            ],
        )
        yield (
            "varint-eleven-bytes",
            [Wire.f64(1, 2.0) + Wire.key(2, VARINT) + b"\xff" * 10 + b"\x01"],
        )
        yield (
            "varint-ten-bytes",
            [Wire.f64(1, 2.0) + Wire.uint(2, (1 << 64) - 1) + Wire.summary(loss)],
        )
        yield (
            "varint-padded",
            [
                Wire.f64(1, 2.0)
                + Wire.key(2, VARINT)
                + b"\x81\x80\x00"
                + Wire.summary(loss)
            ],
        )
        yield (
            "length-beyond-record",
            [Wire.event(Wire.key(5, LEN) + Wire.varint(1000) + b"\x0a\x00")],
        )
        yield (
            "length-beyond-parent",
            [
                Wire.event(
                    Wire.blob(
                        5, Wire.key(1, LEN) + Wire.varint(50) + Wire.blob(1, "loss")
                    )
                )
            ],
        )
        yield "length-ten-bytes", [Wire.event(Wire.key(5, LEN) + Wire.varint(-1))]
        yield "field-number-zero", [Wire.event(Wire.summary(loss), Wire.uint(0, 1))]
        yield (
            "field-number-max",
            [Wire.event(Wire.summary(loss), Wire.uint((1 << 29) - 1, 1))],
        )
        yield (
            "field-number-over-max",
            [Wire.event(Wire.summary(loss), Wire.uint(1 << 29, 1))],
        )
        yield "wire-type-6", [Wire.event(Wire.summary(loss), Wire.key(20, 6) + b"\x00")]
        yield "wire-type-7", [Wire.event(Wire.summary(loss), Wire.key(20, 7) + b"\x00")]
        yield (
            "group-unknown",
            [
                Wire.event(
                    Wire.summary(loss),
                    Wire.key(20, SGROUP) + Wire.uint(1, 1) + Wire.key(20, EGROUP),
                )
            ],
        )
        yield (
            "group-end-unmatched",
            [Wire.event(Wire.summary(loss), Wire.key(20, EGROUP))],
        )
        yield (
            "group-end-mismatched",
            [
                Wire.event(
                    Wire.summary(loss), Wire.key(20, SGROUP) + Wire.key(21, EGROUP)
                )
            ],
        )
        yield (
            "group-unterminated",
            [Wire.event(Wire.summary(loss), Wire.key(20, SGROUP) + Wire.uint(1, 1))],
        )
        for depth in (32, 99, 100, 101, 1000):
            groups = Wire.key(20, SGROUP) * depth + Wire.key(20, EGROUP) * depth
            yield f"group-depth-{depth}", [Wire.event(Wire.summary(loss), groups)]
            inner = Wire.uint(1, DT_FLOAT) + Wire.shape() + Wire.f32(5, 1.0)
            for _ in range(depth):
                inner = Wire.uint(1, 21) + Wire.blob(15, Wire.blob(3, inner))
            yield (
                f"variant-depth-{depth}",
                [Wire.event(Wire.summary(Wire.value("v", Wire.blob(8, inner))))],
            )
        for name, raw in (
            ("invalid", b"\xff"),
            ("overlong", b"\xc0\x80"),
            ("surrogate", b"\xed\xa0\x80"),
            ("truncated", b"lo\xe2\x82"),
            ("nul", b"lo\x00ss"),
        ):
            yield (
                f"utf8-{name}-tag",
                [Wire.event(Wire.summary(Wire.value(raw, Wire.f32(2, 1.0))))],
            )
            yield (
                f"utf8-{name}-plugin",
                [
                    Wire.event(
                        Wire.summary(
                            Wire.value(
                                "t",
                                Wire.metadata(raw),
                                Wire.tensor(DT_FLOAT, (), Wire.f32(5, 1.0)),
                            )
                        )
                    )
                ],
            )
            yield f"utf8-{name}-file-version", [Wire.event(Wire.blob(3, raw))]
        yield "duplicate-step", [Wire.event(Wire.summary(loss), Wire.uint(2, 9))]
        yield (
            "duplicate-summary",
            [
                Wire.event(
                    Wire.summary(loss), Wire.summary(Wire.value("lr", Wire.f32(2, 0.5)))
                )
            ],
        )
        yield (
            "oneof-summary-then-version",
            [Wire.event(Wire.summary(loss), Wire.blob(3, "brain.Event:2"))],
        )
        yield (
            "oneof-version-then-summary",
            [Wire.event(Wire.blob(3, "brain.Event:2"), Wire.summary(loss))],
        )
        yield (
            "oneof-simple-then-tensor",
            [
                Wire.event(
                    Wire.summary(
                        Wire.value(
                            "t",
                            Wire.f32(2, 1.0),
                            Wire.tensor(DT_FLOAT, (2,), Wire.packed(5, "f", [1, 2])),
                        )
                    )
                )
            ],
        )
        yield (
            "oneof-tensor-then-simple",
            [
                Wire.event(
                    Wire.summary(
                        Wire.value(
                            "t",
                            Wire.tensor(DT_FLOAT, (2,), Wire.packed(5, "f", [1, 2])),
                            Wire.f32(2, 1.0),
                        )
                    )
                )
            ],
        )
        yield (
            "duplicate-metadata-merge",
            [
                Wire.event(
                    Wire.summary(
                        Wire.value(
                            "t",
                            Wire.metadata("scalars"),
                            Wire.metadata("histograms"),
                            Wire.tensor(DT_FLOAT, (), Wire.f32(5, 1.0)),
                        )
                    )
                )
            ],
        )
        yield (
            "duplicate-tensor-merge",
            [
                Wire.event(
                    Wire.summary(
                        Wire.value(
                            "t",
                            Wire.tensor(DT_FLOAT, (2,)),
                            Wire.blob(8, Wire.packed(5, "f", [1.0, 2.0])),
                        )
                    )
                )
            ],
        )
        yield "empty-record", [b""]
        yield (
            "only-unknown-fields",
            [Wire.uint(30, 1) + Wire.blob(31, b"abc") + Wire.f64(32, 1.0)],
        )
        yield "empty-value", [Wire.event(Wire.summary(b""))]
        yield (
            "trailing-garbage-in-value",
            [Wire.event(Wire.summary(Wire.value("loss", Wire.f32(2, 1.0)) + b"\xff"))],
        )
        yield (
            "summary-many-empty-values",
            [Wire.event(Wire.blob(5, Wire.blob(1, b"") * 2000))],
        )

    @staticmethod
    def event_fields() -> Cases:
        """Valid protobuf with unusual Event fields."""
        loss = Wire.value("loss", Wire.f32(2, 1.0))
        for name, step in (
            ("negative", -1),
            ("max", (1 << 63) - 1),
            ("min", -(1 << 63)),
        ):
            yield f"step-{name}", [Wire.event(Wire.summary(loss), step=step)]
        for name, time in (
            ("nan", math.nan),
            ("inf", math.inf),
            ("minus-inf", -math.inf),
            ("negative", -5.0),
            ("huge", 1e300),
            ("subnormal", 5e-324),
        ):
            yield f"wall-time-{name}", [Wire.event(Wire.summary(loss), wall_time=time)]
        yield (
            "steps-backwards",
            [Wire.scalar("loss", float(s), step=s) for s in (5, 4, 3, 2, 1)],
        )
        yield (
            "steps-repeated",
            [Wire.scalar("loss", float(n), step=3) for n in range(4)],
        )
        for name, version in (
            ("old", "brain.Event:1"),
            ("future", "brain.Event:99"),
            ("empty", ""),
            ("garbage", "not a version"),
        ):
            yield (
                f"file-version-{name}",
                [Wire.event(Wire.blob(3, version)), Wire.scalar("loss", 1.0, step=2)],
            )
        yield "graph-def-garbage", [Wire.event(Wire.blob(4, b"\xff\x00garbage"))]
        yield "graph-def-empty", [Wire.event(Wire.blob(4, b""))]
        yield "meta-graph-def-garbage", [Wire.event(Wire.blob(9, b"\x0a\xff\xff"))]
        yield (
            "log-message-odd-level",
            [Wire.event(Wire.blob(6, Wire.uint(1, 999) + Wire.blob(2, "hello")))],
        )
        yield (
            "session-log-odd-status",
            [Wire.event(Wire.blob(7, Wire.uint(1, 77) + Wire.blob(3, "?")))],
        )
        yield (
            "session-log-restart",
            [
                *(Wire.scalar("loss", float(s), step=s) for s in range(1, 6)),
                Wire.event(Wire.blob(7, Wire.uint(1, 1)), step=2),
                *(Wire.scalar("loss", -float(s), step=s) for s in range(2, 4)),
            ],
        )
        yield (
            "session-log-restart-at-negative-step",
            [
                Wire.scalar("loss", 1.0, step=3),
                Wire.event(Wire.blob(7, Wire.uint(1, 1)), step=-5),
            ],
        )
        yield (
            "session-log-checkpoint-path",
            [Wire.event(Wire.blob(7, Wire.uint(1, 3) + Wire.blob(2, "../../x")))],
        )
        for name, tag in (("empty", ""), ("traversal", "../x"), ("slash", "a/b")):
            yield (
                f"tagged-run-metadata-{name}-tag",
                [Wire.event(Wire.blob(8, Wire.blob(1, tag) + Wire.blob(2, b"\xff")))],
            )
        yield "source-metadata-garbage", [Wire.event(Wire.blob(10, b"\xff\xff"))]
        yield "header-missing", [Wire.scalar("loss", 1.0)]
        yield (
            "header-repeated",
            [Wire.header(), Wire.header(), Wire.scalar("loss", 1.0)],
        )

    @staticmethod
    def tags() -> Cases:
        """Tags that are awkward as file and directory names."""
        for name, tag in (
            ("empty", ""),
            ("slash", "/"),
            ("double-slash", "a//b"),
            ("trailing-slash", "a/"),
            ("dot", "."),
            ("dotdot", ".."),
            ("traversal", "../../etc/passwd"),
            ("inner-dotdot", "a/../b"),
            ("nul", "a\x00b"),
            ("newline", "a\nb"),
            ("long", "a" * 4096),
            ("long-component", "b" * 300 + "/c"),
            ("deep", "/".join("d" * 300)),
            ("rtl", chr(0x202E) + "evil"),
            ("emoji", chr(0x1F600) + "/" + chr(0xE9)),
            ("percent", "a%2Fb"),
            ("reserved-raw", "raw"),
            ("reserved-scalars", "scalars"),
        ):
            yield (
                f"tag-{name}",
                [Wire.event(Wire.summary(Wire.value(tag, Wire.f32(2, 1.0))))],
            )
        yield (
            "tag-case-collision",
            [
                Wire.event(
                    Wire.summary(
                        Wire.value("Loss", Wire.f32(2, 1.0)),
                        Wire.value("loss", Wire.f32(2, 2.0)),
                    )
                )
            ],
        )
        yield (
            "tag-slash-collision",
            [
                Wire.event(
                    Wire.summary(
                        Wire.value("a/b", Wire.f32(2, 1.0)),
                        Wire.value("a%2Fb", Wire.f32(2, 2.0)),
                    )
                )
            ],
        )
        yield (
            "tag-file-dir-collision",
            [
                Wire.event(
                    Wire.summary(
                        Wire.value("a", Wire.f32(2, 1.0)),
                        Wire.value("a/b", Wire.f32(2, 2.0)),
                    )
                )
            ],
        )
        yield (
            "tag-many",
            [
                Wire.event(
                    Wire.summary(
                        *(Wire.value(f"t{n}", Wire.f32(2, n)) for n in range(500))
                    )
                )
            ],
        )

    @staticmethod
    def legacy() -> Cases:
        """Legacy summary values with wrong or extreme contents."""
        for name, number in (("nan", math.nan), ("inf", math.inf), ("max", 3.4e38)):
            yield (
                f"simple-{name}",
                [Wire.event(Wire.summary(Wire.value("loss", Wire.f32(2, number))))],
            )
        yield "value-without-content", [Wire.event(Wire.summary(Wire.value("t")))]
        yield "value-node-name-only", [Wire.event(Wire.summary(Wire.blob(7, "node")))]
        yield (
            "old-style-histogram",
            [Wire.event(Wire.summary(Wire.value("h", Wire.blob(3, b"\xff"))))],
        )
        histograms = {
            "lengths-differ": Wire.packed(6, "d", [1, 2, 3])
            + Wire.packed(7, "d", [1, 2]),
            "empty": b"",
            "limits-descending": Wire.packed(6, "d", [3, 2, 1])
            + Wire.packed(7, "d", [1, 1, 1]),
            "nan": Wire.f64(1, math.nan)
            + Wire.packed(6, "d", [math.nan])
            + Wire.packed(7, "d", [math.nan]),
            "negative-counts": Wire.packed(6, "d", [1, 2])
            + Wire.packed(7, "d", [-1, -5]),
            "inf-limit": Wire.packed(6, "d", [-math.inf, math.inf])
            + Wire.packed(7, "d", [1, 1]),
            "many-buckets": Wire.packed(6, "d", list(range(5000)))
            + Wire.packed(7, "d", [1] * 5000),
        }
        for name, body in histograms.items():
            yield (
                f"histo-{name}",
                [Wire.event(Wire.summary(Wire.value("h", Wire.blob(5, body))))],
            )
        image = Wire.png()
        images = {
            "garbage": Wire.uint(1, 1)
            + Wire.uint(2, 1)
            + Wire.blob(4, b"\xff\xd8garbage"),
            "empty": Wire.blob(4, b""),
            "negative-size": Wire.uint(1, -1) + Wire.uint(2, -1) + Wire.blob(4, image),
            "huge-size": Wire.uint(1, 1 << 40)
            + Wire.uint(2, 1 << 40)
            + Wire.uint(3, 99)
            + Wire.blob(4, image),
            "truncated-png": Wire.blob(4, image[:20]),
            "gif": Wire.blob(4, b"GIF89a\x01\x00"),
        }
        for name, body in images.items():
            yield (
                f"image-{name}",
                [Wire.event(Wire.summary(Wire.value("i", Wire.blob(4, body))))],
            )
        sound = Wire.wav()
        audios = {
            "garbage": Wire.f32(1, 8000)
            + Wire.blob(4, b"RIFFxxxx")
            + Wire.blob(5, "audio/wav"),
            "zero-rate": Wire.f32(1, 0) + Wire.blob(4, sound),
            "nan-rate": Wire.f32(1, math.nan) + Wire.blob(4, sound),
            "channels-huge": Wire.uint(2, 1 << 40)
            + Wire.uint(3, -1)
            + Wire.blob(4, sound),
            "truncated-wav": Wire.blob(4, sound[:30]) + Wire.blob(5, "audio/wav"),
            "odd-content-type": Wire.blob(4, sound) + Wire.blob(5, "../x"),
        }
        for name, body in audios.items():
            yield (
                f"audio-{name}",
                [Wire.event(Wire.summary(Wire.value("a", Wire.blob(6, body))))],
            )

    @staticmethod
    def tensors() -> Cases:
        """Tensors with wrong shapes, dtypes or contents, under every plugin."""
        for plugin in PLUGINS:
            label = plugin.replace("/", "-") or "none"
            for name, (dtype, dims, body) in TENSORS.items():
                meta = Wire.metadata(plugin) if plugin else b""
                record = Wire.event(
                    Wire.summary(Wire.value("t", meta, Wire.tensor(dtype, dims, body)))
                )
                yield f"tensor-{label}-{name}", [record]
            for name, content in PLUGIN_CONTENTS.items():
                meta = Wire.metadata(plugin, content=content)
                body = Wire.tensor(DT_STRING, (), Wire.strings(b"x"))
                yield (
                    f"plugin-{label}-{name}",
                    [Wire.event(Wire.summary(Wire.value("t", meta, body)))],
                )
        deep = Wire.tensor(DT_STRING, (), Wire.strings("[" * 50_000 + "]" * 50_000))
        for plugin in ("graph_keras_model", "text", "hparams", "custom_scalars", ""):
            meta = Wire.metadata(plugin) if plugin else b""
            yield (
                f"json-deep-{plugin or 'none'}",
                [Wire.event(Wire.summary(Wire.value("t", meta, deep)))],
            )
        for data_class in (0, 1, 2, 3, 99, -1):
            meta = Wire.metadata("other", Wire.uint(4, data_class))
            record = Wire.event(
                Wire.summary(
                    Wire.value(
                        "t",
                        meta,
                        Wire.tensor(DT_FLOAT, (2,), Wire.packed(5, "f", [1, 2])),
                    )
                )
            )
            yield f"data-class-{data_class}", [record]
        yield (
            "display-name-only",
            [
                Wire.event(
                    Wire.summary(Wire.value("t", Wire.blob(9, Wire.blob(2, "../x"))))
                )
            ],
        )

    @staticmethod
    def series() -> Cases:
        """Tags whose kind, dtype or shape changes between records."""
        floats = Wire.tensor(DT_FLOAT, (), Wire.f32(5, 1.0))
        text = Wire.tensor(DT_STRING, (), Wire.strings("x"))
        yield (
            "series-plugin-changes",
            [
                Wire.event(
                    Wire.summary(Wire.value("x", Wire.metadata("scalars"), floats)),
                    step=1,
                ),
                Wire.event(
                    Wire.summary(Wire.value("x", Wire.metadata("histograms"), floats)),
                    step=2,
                ),
            ],
        )
        yield (
            "series-dtype-changes",
            [
                Wire.event(
                    Wire.summary(Wire.value("x", Wire.metadata("scalars"), floats)),
                    step=1,
                ),
                Wire.event(Wire.summary(Wire.value("x", text)), step=2),
            ],
        )
        yield (
            "series-shape-changes",
            [
                Wire.event(
                    Wire.summary(
                        Wire.value(
                            "x",
                            Wire.tensor(DT_FLOAT, (2,), Wire.packed(5, "f", [1, 2])),
                        )
                    ),
                    step=1,
                ),
                Wire.event(
                    Wire.summary(
                        Wire.value(
                            "x",
                            Wire.tensor(DT_FLOAT, (3,), Wire.packed(5, "f", [1, 2, 3])),
                        )
                    ),
                    step=2,
                ),
            ],
        )
        yield (
            "series-simple-then-tensor",
            [
                Wire.scalar("x", 1.0, step=1),
                Wire.event(
                    Wire.summary(Wire.value("x", Wire.metadata("scalars"), floats)),
                    step=2,
                ),
            ],
        )
        yield (
            "series-simple-then-image",
            [
                Wire.scalar("x", 1.0, step=1),
                Wire.event(
                    Wire.summary(
                        Wire.value("x", Wire.blob(4, Wire.blob(4, Wire.png())))
                    ),
                    step=2,
                ),
            ],
        )
        yield (
            "series-metadata-late",
            [
                Wire.event(Wire.summary(Wire.value("x", floats)), step=1),
                Wire.event(
                    Wire.summary(Wire.value("x", Wire.metadata("text"), text)), step=2
                ),
            ],
        )
        yield (
            "series-text-then-scalar",
            [
                Wire.event(
                    Wire.summary(Wire.value("x", Wire.metadata("text"), text)), step=1
                ),
                Wire.event(
                    Wire.summary(Wire.value("x", Wire.metadata("scalars"), floats)),
                    step=2,
                ),
            ],
        )
        yield (
            "series-image-then-audio",
            [
                Wire.event(
                    Wire.summary(
                        Wire.value("x", Wire.blob(4, Wire.blob(4, Wire.png())))
                    ),
                    step=1,
                ),
                Wire.event(
                    Wire.summary(
                        Wire.value("x", Wire.blob(6, Wire.blob(4, Wire.wav())))
                    ),
                    step=2,
                ),
            ],
        )


def cases() -> dict[str, bytes]:
    """Return every case as an event file, keyed by its file name."""
    groups = (
        ("wire", _Cases.wire),
        ("event", _Cases.event_fields),
        ("tag", _Cases.tags),
        ("legacy", _Cases.legacy),
        ("tensor", _Cases.tensors),
        ("series", _Cases.series),
    )
    files: dict[str, bytes] = {}
    for group, build in groups:
        for case, records in build():
            name = case if case.startswith(group) else f"{group}-{case}"
            if name in files:
                raise ValueError(f"duplicate crafted case {name}")
            files[name] = Wire.event_file(records)
    return files


def _main() -> None:
    """Write every case into an empty or missing directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DIRECTORY)
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(f"{directory} is not empty")
    for name, data in cases().items():
        (directory / name).write_bytes(data)


if __name__ == "__main__":
    _main()
