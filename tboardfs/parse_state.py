"""Mutable state that one event file parse carries from record to record."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from tboardfs.media_index import _MediaIndex
from tboardfs.tables import _ScalarRows, _TableRows


@dataclass(slots=True)
class _ClockDependencies:
    """Record which inherited clock seeds were used or replaced."""

    first_time: float | None
    epoch: object
    reads_first_time: bool = False
    writes_first_time: bool = False
    epoch_prefixes: tuple[dict[str, int], dict[str, int]] | None = None


@dataclass
class _ParseState:
    """The table rows and the clock of one event file parse.

    :ivar scalar_rows: scalar columns by tag
    :ivar histogram_rows: histogram bucket columns by tag
    :ivar first_time: wall time of the first event with values
    :ivar epoch: the newest value of the epoch scalar
    """

    scalar_rows: dict[str, _ScalarRows] = field(
        default_factory=lambda: defaultdict(_ScalarRows)
    )
    histogram_rows: dict[str, dict[str, list[Any]]] = field(
        default_factory=lambda: defaultdict(_TableRows.empty_histogram_rows)
    )
    first_time: float | None = None
    epoch: object = None
    media: _MediaIndex = field(default_factory=_MediaIndex)
    clock: _ClockDependencies | None = None
    deferred_tensor_content: list[tuple[int, int, int, int]] | None = None
    retain_tensor_extents: bool = False
    checkpoint: Callable[[], bool] | None = None
