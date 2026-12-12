import base64
import math
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from importlib import import_module
from io import BytesIO
from typing import Any

import meteorjson
import numpy as np

from tboardfs.decode import _Decode
from tboardfs.float_text import HALF, shortest
from tboardfs.histogram_compress import NORMAL_HISTOGRAM_BPS, compress_histogram
from tboardfs.model import EventFileCache

_HISTOGRAM_PERCENTILES = tuple(point / 100 for point in NORMAL_HISTOGRAM_BPS)
_NARROW_COLUMNS = frozenset({"value", "bucket_left", "bucket_right", "count"})

# Two-space indents, keys such as numbers as text, a final newline, and
# NumPy arrays that json_value lets through.
_JSON_OPTIONS = (
    meteorjson.OPT_INDENT_2
    | meteorjson.OPT_NON_STR_KEYS
    | meteorjson.OPT_APPEND_NEWLINE
    | meteorjson.OPT_SERIALIZE_NUMPY
)
# Native number types that meteorjson writes as the same value, much faster than
# NumPy text. meteorjson writes float16 with float32 digits, and booleans as JSON.
_METEORJSON_NUMBERS = frozenset(
    np.dtype(name)
    for name in (
        "float64",
        "float32",
        "int64",
        "int32",
        "int16",
        "int8",
        "uint64",
        "uint32",
        "uint16",
        "uint8",
    )
)
# The native types that meteorjson writes as JSON lists of their values.
_JSON_NUMBERS = _METEORJSON_NUMBERS | {np.dtype("float16"), np.dtype("bool")}


def export_table(series: dict[str, np.ndarray], fmt: str) -> bytes:
    """Render a scalar or histogram table in a requested file format."""
    return _TableExport.render(series, fmt)


class _TableExport:
    """Render column-oriented arrays to supported table formats."""

    @staticmethod
    def render(series: dict[str, np.ndarray], fmt: str) -> bytes:
        """Render a scalar or histogram table in a requested file format."""
        fmt = fmt.lower()
        series = _TableExport.narrow_digits(series, fmt)
        series = _TableExport.fill_missing_values(series)
        if fmt == "json":
            return _TableExport.json(series)
        if fmt == "npz":
            handle = BytesIO()
            np.savez(handle, allow_pickle=True, **series)
            return handle.getvalue()

        separators = {"tsv": "\t", "csv": ","}
        if fmt not in separators:
            raise ValueError(f"unsupported tabular export format: {fmt}")
        text = _TableExport.number_text(series, separators[fmt])
        if text is not None:
            return text
        render: Callable[[dict[str, np.ndarray], str], bytes] = import_module(
            "tboardfs.table_csv"
        ).render
        return render(series, separators[fmt])

    @staticmethod
    def narrow_digits(series: dict[str, np.ndarray], fmt: str) -> dict[str, np.ndarray]:
        """Drop the narrow mark of table rows, and give text their own digits.

        A scalar or histogram row of a narrower float source, such as bfloat16
        or float32, holds its exact values in a wider column. In text, each
        value becomes the shortest decimal of its source format, in the type
        of the column, so that it prints with those digits. NPZ keeps the
        exact values.
        """
        narrow = series.get("_narrow")
        if narrow is None:
            return series
        series = {name: values for name, values in series.items() if name != "_narrow"}
        if fmt == "npz" or not narrow.any():
            return series
        for name in _NARROW_COLUMNS.intersection(series):
            values = series[name].copy()
            for code in np.unique(narrow[narrow != 0]).tolist():
                rows = narrow == code
                source = np.float16 if code == HALF else np.float32
                digits = shortest(values[rows].astype(source), narrow=code)
                values[rows] = digits.astype(values.dtype)
            series[name] = values
        return series

    @staticmethod
    def number_text(series: dict[str, np.ndarray], sep: str) -> bytes | None:
        """Return a table of number columns as text, or None.

        The table has the values that pandas writes, without the cost of a
        dataframe. A table with other columns, or with a column name that
        pandas quotes, gives None.
        """
        if not series or any(
            values.ndim != 1 or values.dtype.kind not in "biuf"
            for values in series.values()
        ):
            return None
        if any(set(name) & {sep, '"', "\n", "\r"} for name in series):
            return None
        columns = [_TableExport.number_cells(values) for values in series.values()]
        row = sep.join(["%s"] * len(columns))
        lines = [sep.join(series), *(row % cells for cells in zip(*columns))]
        return ("\n".join(lines) + "\n").encode()

    @staticmethod
    def json(series: dict[str, np.ndarray]) -> bytes:
        """Render a table as strict JSON rows."""
        text = _TableExport.number_json(series)
        if text is not None:
            return text
        columns = [_TableExport.json_column(values) for values in series.values()]
        rows = [dict(zip(series, cells, strict=True)) for cells in zip(*columns)]
        return meteorjson.dumps(rows, option=_JSON_OPTIONS)

    @staticmethod
    def number_json(series: dict[str, np.ndarray]) -> bytes | None:
        """Return a table of number columns as JSON rows, or None.

        The bytes are those that meteorjson writes for a list of row objects, but
        the text is built from the text of each column: an object for each
        row costs more than the rest of the work. A table with other columns
        gives None.
        """
        if any(
            values.ndim != 1 or values.dtype not in _JSON_NUMBERS
            for values in series.values()
        ):
            return None
        columns = [_TableExport.json_cells(values) for values in series.values()]
        rows = min(map(len, columns), default=0)
        if not rows:
            return b"[]\n"
        # Each row is "  {", then '    "name": cell' for each column, then
        # "  }"; slice assignment puts the constant text beside the cells.
        width = 2 * len(columns)
        parts = [""] * (rows * width)
        for index, (name, cells) in enumerate(zip(series, columns, strict=True)):
            start = "  {\n    " if index == 0 else ",\n    "
            parts[2 * index :: width] = [
                start + meteorjson.dumps(name).decode() + ": "
            ] * rows
            parts[2 * index + 1 :: width] = cells[:rows]
        parts[width - 1 :: width] = [cell + "\n  },\n" for cell in columns[-1][:rows]]
        parts[0] = "[\n" + parts[0]
        parts[-1] = columns[-1][rows - 1] + "\n  }\n]\n"
        return "".join(parts).encode()

    @staticmethod
    def json_cells(values: np.ndarray) -> list[str]:
        """Return the JSON text of each number in a column, as json_column gives it.

        A float has the shortest digits of its own type. NaN, a missing value,
        stays null; an infinity becomes its text.
        """
        if values.dtype.kind != "f":
            return _TableExport.meteorjson_cells(values)
        cells = _TableExport.meteorjson_cells(shortest(values))
        for index in np.flatnonzero(np.isinf(values)).tolist():
            cells[index] = '"Infinity"' if values[index] > 0 else '"-Infinity"'
        return cells

    @staticmethod
    def meteorjson_cells(values: np.ndarray) -> list[str]:
        """Return the meteorjson text of each value of a 1-D number array.

        meteorjson writes NaN and the infinities as null.
        """
        if not len(values):
            return []
        text = meteorjson.dumps(
            np.ascontiguousarray(values), option=meteorjson.OPT_SERIALIZE_NUMPY
        )
        return text[1:-1].decode().split(",")

    @staticmethod
    def json_column(values: np.ndarray) -> list[object]:
        """Return the JSON cells of one column; real numbers convert at once."""
        if values.ndim != 1 or values.dtype.kind not in "biuf":
            return [_TableExport.json_safe(value) for value in values]
        cells: list[object] = shortest(values).tolist()
        if values.dtype.kind == "f":
            for index in np.flatnonzero(~np.isfinite(values)):
                cells[index] = _TableExport.json_safe(cells[index])
        return cells

    @staticmethod
    def number_cells(values: np.ndarray) -> list[str]:
        """Return the text of each number in a column.

        A float can be spelled in another way than pandas spells it, such as
        1e-5 for 1e-05, but it reads back as the same value. NaN and the
        infinities are spelled as pandas spells them.
        """
        if values.dtype not in _METEORJSON_NUMBERS:
            return list(values.astype(str))
        cells = _TableExport.meteorjson_cells(values)
        for index in np.flatnonzero(~np.isfinite(values)).tolist():
            cells[index] = str(values[index])
        return cells

    @staticmethod
    def json_document(data: object) -> bytes:
        """Render any virtual JSON document as strict JSON.

        NaN and infinities use the protobuf JSON spelling ("NaN", "Infinity",
        "-Infinity"). Bytes that are UTF-8 become text; other bytes become
        ``{"base64": ...}``. Text is UTF-8.
        """
        value = _TableExport.json_value(data, "NaN")
        return meteorjson.dumps(value, option=_JSON_OPTIONS)

    @staticmethod
    def json_array(values: np.ndarray) -> np.ndarray | None:
        """Return an array that meteorjson writes as the list of its values, or None.

        meteorjson writes an array much faster than the list of its values. A
        narrow float becomes the float64 values of its shortest digits, as
        meteorjson spells float32 numbers in another style than float64. An
        array with NaN or an infinity gives None, as it needs their spelling.
        """
        if values.ndim == 0 or values.dtype not in _JSON_NUMBERS:
            return None
        if values.dtype.kind == "f" and values.size:
            if not np.isfinite(values).all():
                return None
            values = shortest(values)
        return np.ascontiguousarray(values)

    @staticmethod
    def json_value(value: object, nan: str | None) -> object:
        """Convert a value and its items to strict JSON types.

        Args:
            value: NumPy, bytes, container or plain value
            nan: replacement for NaN; tables use null for a missing value

        A complex number becomes its [real, imag] pair.
        """
        if isinstance(value, np.ndarray):
            array = _TableExport.json_array(value)
            if array is not None:
                return array
            value = shortest(value).tolist()
        elif isinstance(value, np.generic):
            value = shortest(np.asarray(value)).item()
        if isinstance(value, complex):
            value = [value.real, value.imag]
        if isinstance(value, float) and not math.isfinite(value):
            if math.isnan(value):
                return nan
            return "Infinity" if value > 0 else "-Infinity"
        if isinstance(value, bytes):
            try:
                return value.decode("utf-8")
            except UnicodeDecodeError:
                return {"base64": base64.b64encode(value).decode("ascii")}
        if isinstance(value, Mapping):
            return {
                key: _TableExport.json_value(item, nan) for key, item in value.items()
            }
        if isinstance(value, list | tuple):
            return [_TableExport.json_value(item, nan) for item in value]
        return value

    @staticmethod
    def json_safe(value: object) -> object:
        """Return a table cell as JSON; NaN, a missing value, becomes null."""
        return _TableExport.json_value(value, None)

    @staticmethod
    def fill_missing_values(series: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Pad shorter columns and missing object values with NaN for export."""
        length = max((len(values) for values in series.values()), default=0)
        return {
            column: _TableExport.fill_missing_column(values, length)
            for column, values in series.items()
        }

    @staticmethod
    def fill_missing_column(values: np.ndarray, length: int) -> np.ndarray:
        """Return one export column with explicit NaN placeholders."""
        if len(values) == length and not _TableExport.contains_none(values):
            return values
        if np.issubdtype(values.dtype, np.number):
            filled = np.full(length, np.nan, dtype=np.float64)
            filled[: len(values)] = values
            return filled
        filled = np.full(length, np.nan, dtype=object)
        filled[: len(values)] = values.astype(object, copy=False)
        return np.asarray(
            [np.nan if value is None else value for value in filled], dtype=object
        )

    @staticmethod
    def contains_none(values: np.ndarray) -> bool:
        """Return true when an array contains Python None values."""
        if values.dtype != object:
            return False
        return any(value is None for value in values)


@dataclass(slots=True)
class _ScalarRows:
    """Collect a tag's scalar columns until the file pass finishes."""

    epoch: list[Any] = field(default_factory=list)
    step: list[int] = field(default_factory=list)
    wall_time: list[float] = field(default_factory=list)
    relative_time: list[float] = field(default_factory=list)
    value: list[Any] = field(default_factory=list)
    narrow: list[int] = field(default_factory=list)
    dtype: np.dtype | None = None

    def arrays(self) -> dict[str, np.ndarray]:
        """Convert the collected columns to NumPy arrays."""
        return {
            "_inherits_epoch": _TableRows.missing_epochs(self.epoch),
            "epoch": np.asarray(self.epoch, dtype=np.float64),
            "step": np.asarray(self.step, dtype=np.int64),
            "wall_time": np.asarray(self.wall_time, dtype=np.float64),
            "relative_time": np.asarray(self.relative_time, dtype=np.float64),
            "value": np.asarray(self.value, dtype=self.dtype),
            "_narrow": np.asarray(self.narrow, dtype=np.uint8),
        }


class _TableRows:
    """Convert mutable parse rows to NumPy-backed table columns."""

    @staticmethod
    def arrays_from_histogram_rows(
        rows_by_tag: dict[str, dict[str, list[Any]]],
    ) -> dict[str, dict[str, np.ndarray]]:
        """Convert mutable histogram rows to NumPy column arrays."""
        return {
            tag: {
                "_inherits_epoch": _TableRows.missing_epochs(rows["epoch"]),
                "_start": np.asarray(rows["_start"], dtype=bool),
                "step": np.asarray(
                    rows["step"],
                    dtype=np.int64 if _Decode.all_ints(rows["step"]) else np.float64,
                ),
                "epoch": np.asarray(rows["epoch"], dtype=np.float64),
                "wall_time": np.asarray(rows["wall_time"], dtype=np.float64),
                "relative_time": np.asarray(rows["relative_time"], dtype=np.float64),
                "bucket_left": np.asarray(rows["bucket_left"], dtype=np.float64),
                "bucket_right": np.asarray(rows["bucket_right"], dtype=np.float64),
                "count": np.asarray(rows["count"], dtype=np.float64),
                "_narrow": np.asarray(rows["_narrow"], dtype=np.uint8),
            }
            for tag, rows in rows_by_tag.items()
        }

    @staticmethod
    def missing_epochs(values: list[Any]) -> np.ndarray:
        """Identify rows preceding the first epoch, distinct from logged NaN."""
        return np.fromiter(
            (value is None for value in values), dtype=bool, count=len(values)
        )

    @staticmethod
    def empty_histogram_rows() -> dict[str, list[Any]]:
        """Create mutable storage for histogram table rows."""
        return {
            "_start": [],
            "step": [],
            "epoch": [],
            "wall_time": [],
            "relative_time": [],
            "bucket_left": [],
            "bucket_right": [],
            "count": [],
            "_narrow": [],
        }


class _TableMerge:
    """Merge per-file table columns and derive distribution rows."""

    @staticmethod
    def merge_series(
        items: Iterable[Mapping[str, Mapping[str, np.ndarray]]],
    ) -> dict[str, dict[str, np.ndarray]]:
        """Merge per-file series in caller-provided order."""
        merged: dict[str, dict[str, list[np.ndarray]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for item in items:
            for tag, series in item.items():
                for column, values in series.items():
                    merged[tag][column].append(values)
        return {
            tag: {
                column: values[0] if len(values) == 1 else np.concatenate(values)
                for column, values in columns.items()
            }
            for tag, columns in merged.items()
        }

    @staticmethod
    def append_series(
        base: Mapping[str, Mapping[str, np.ndarray]],
        new: Mapping[str, Mapping[str, np.ndarray]],
    ) -> dict[str, dict[str, np.ndarray]]:
        """Append rows of ``new`` to ``base`` with the dtypes of one parse.

        A parse keeps a column dtype only when all rows agree, else float64.
        """
        merged = {tag: dict(series) for tag, series in base.items()}
        for tag, series in new.items():
            old = merged.setdefault(tag, {})
            for column, values in series.items():
                if column not in old:
                    old[column] = values
                    continue
                dtype = (
                    old[column].dtype
                    if old[column].dtype == values.dtype
                    else np.dtype("float64")
                )
                old[column] = np.concatenate((old[column], values)).astype(
                    dtype, copy=False
                )
        return merged

    @staticmethod
    def merge_run_tables(
        caches: Iterable[EventFileCache],
        *,
        histograms: bool = False,
        tags: set[str] | None = None,
    ) -> dict[str, dict[str, np.ndarray]]:
        """Merge indexed columns without the parser's internal carry flags."""
        return _TableMerge.merge_series(
            _TableMerge._run_pieces(caches, histograms, tags)
        )

    @staticmethod
    def _run_pieces(
        caches: Iterable[EventFileCache], histograms: bool, tags: set[str] | None
    ) -> Iterable[Mapping[str, Mapping[str, np.ndarray]]]:
        """Yield each file's selected export columns."""
        for cache in caches:
            tables = cache.histograms if histograms else cache.scalars
            yield {
                tag: {
                    name: values
                    for name, values in columns.items()
                    if name != "_inherits_epoch"
                }
                for tag, columns in tables.items()
                if tags is None or tag in tags
            }

    @staticmethod
    def sort_scalars(
        tables: dict[str, dict[str, np.ndarray]],
    ) -> dict[str, dict[str, np.ndarray]]:
        """Sort scalar rows by step without changing the order of ties."""
        sorted_tables = {}
        for tag, series in tables.items():
            steps = series["step"]
            if np.any(steps[1:] < steps[:-1]):
                order = np.argsort(steps, kind="stable")
                sorted_tables[tag] = {
                    column: values[order] for column, values in series.items()
                }
            else:
                sorted_tables[tag] = series
        return sorted_tables

    @staticmethod
    def merge_mtimes(
        items: Iterable[Mapping[str, float]], *, tags: Collection[str] | None = None
    ) -> dict[str, float]:
        """Merge per-file mtimes by keeping the most recent value."""
        merged: dict[str, float] = {}
        for item in items:
            pairs = (
                item.items()
                if tags is None
                else ((tag, item[tag]) for tag in tags if tag in item)
            )
            for tag, mtime in pairs:
                merged[tag] = max(merged.get(tag, mtime), mtime)
        return merged

    @staticmethod
    def distribution_from_histogram(
        series: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Derive TensorBoard distribution rows from histogram buckets.

        Each observation starts at a marked bucket. Percentiles are in percent.
        Metadata dtypes are inferred from the selected bucket scalars.
        """
        bounds = _TableMerge.event_bounds(series)
        if not bounds:
            return {}
        buckets = np.column_stack(
            [
                np.asarray(series.get(column, []), dtype=np.float64)
                for column in ("bucket_left", "bucket_right", "count")
            ]
        )
        starts = [start for start, _ in bounds]
        width = len(NORMAL_HISTOGRAM_BPS)
        values = [
            value
            for start, stop in bounds
            for value in compress_histogram(buckets[start:stop])
        ]
        metadata: dict[str, np.ndarray] = {}
        for name in ("step", "epoch", "wall_time", "relative_time"):
            if name == "epoch" and name not in series:
                metadata[name] = np.full(len(values), np.nan)
            else:
                column = series[name]
                metadata[name] = np.asarray([column[start] for start in starts]).repeat(
                    width, axis=0
                )
        return {
            **metadata,
            "percentile": np.tile(_HISTOGRAM_PERCENTILES, len(bounds)),
            "value": np.asarray(values),
        }

    @staticmethod
    def event_bounds(series: dict[str, np.ndarray]) -> list[tuple[int, int]]:
        """Return the bucket range of each indexed histogram observation."""
        size = len(series["step"])
        starts = np.flatnonzero(series["_start"]).tolist()
        if not starts:
            return []
        return list(zip(starts, [*starts[1:], size], strict=True))

    @staticmethod
    def split_steps(
        series: dict[str, np.ndarray],
    ) -> list[tuple[Any, dict[str, np.ndarray]]]:
        """Return each distinct step in order, with its rows in their order.

        All NaN steps are one step.
        """
        steps, inverse = np.unique(series["step"], return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        counts = np.bincount(inverse, minlength=len(steps))
        ends = np.cumsum(counts)
        return [
            (
                step,
                {
                    column: values[order[end - count : end]]
                    for column, values in series.items()
                },
            )
            for step, count, end in zip(steps.tolist(), counts, ends, strict=True)
        ]
