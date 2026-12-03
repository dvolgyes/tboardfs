from dataclasses import dataclass
from pathlib import Path

from tboardfs.model.indexed_blob import _IndexedBlobEntry


@dataclass
class BinaryEntry(_IndexedBlobEntry):
    """Index entry for a lazily extracted binary summary payload.

    :ivar source_path: source event file
    :ivar tag: TensorBoard summary tag
    :ivar kind: virtual tab for the binary payload
    :ivar step: TensorBoard step
    :ivar wall_time: event wall time
    :ivar extension: detected file extension
    :ivar part: string_val index of a TF2 media item, or None for the value blob
    :ivar suffix: file-name suffix after the step, for one of several items
    """

    source_path: Path  # ty: ignore[invalid-dataclass-field-order]
    tag: str  # ty: ignore[invalid-dataclass-field-order]
    kind: str  # ty: ignore[invalid-dataclass-field-order]
    step: int | float  # ty: ignore[invalid-dataclass-field-order]
    wall_time: float  # ty: ignore[invalid-dataclass-field-order]
    extension: str  # ty: ignore[invalid-dataclass-field-order]
    value_ordinal: int  # ty: ignore[invalid-dataclass-field-order]
    part: int | None = None
    suffix: str = ""
