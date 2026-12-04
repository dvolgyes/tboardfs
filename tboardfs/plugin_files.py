from collections.abc import Callable
from functools import partial
from typing import Literal

import numpy as np

from tboardfs.array_json import array_to_json
from tboardfs.constants import DT_STRING
from tboardfs.custom_scalars import custom_scalar_layout_json
from tboardfs.float_text import BFLOAT16, shortest
from tboardfs.hparams import hparams_json
from tboardfs.leaf_spec import LeafSpec
from tboardfs.mesh import mesh_nodes
from tboardfs.minifloat import MINIFLOATS
from tboardfs.model import JsonEntry
from tboardfs.paths import _Paths
from tboardfs.run_files import RunFiles
from tboardfs.skip_failure import skip_failure
from tboardfs.tensor import _TensorDType, tensor_to_array

# Row order of the pr_curves tensor, from the TensorBoard pr_curve plugin.
PR_CURVE_ROWS = (
    "true_positives",
    "false_positives",
    "true_negatives",
    "false_negatives",
    "precision",
    "recall",
)


def add_typed_plugin_files(
    files: RunFiles,
    entries: list[JsonEntry],
    scalars: dict[str, dict[str, np.ndarray]],
    step_digits: int,
    *,
    pr_curve_npy: bool,
) -> set[int]:
    """Add typed plugin files and return consumed entry identities."""
    consumed: set[int] = set()
    skip_failure(
        "the hparams file",
        partial(_TypedPluginFiles.add_hparams, files, entries, scalars, consumed),
    )
    skip_failure(
        "the custom scalars layout",
        partial(_TypedPluginFiles.add_custom_scalars, files, entries, consumed),
    )
    skip_failure(
        "the mesh files",
        partial(_TypedPluginFiles.add_meshes, files, entries, step_digits, consumed),
    )
    builders: dict[str, Callable[[RunFiles, JsonEntry, int], set[int]]] = {
        "pr_curves": partial(_TypedPluginFiles.add_pr_curve, npy=pr_curve_npy),
        "tensors": _TypedPluginFiles.add_tensor,
    }
    for entry in entries:
        marker = id(entry)
        if marker in consumed:
            continue
        builder = builders.get(entry.tab)
        if builder is not None:
            consumed.update(
                skip_failure(
                    f"{entry.tab} record {entry.tag!r} at step {entry.step}",
                    partial(builder, files, entry, step_digits),
                )
                or set()
            )
        elif entry.tab == "meshes" or entry.tab == "videos":
            consumed.add(marker)
    return consumed


class _TypedPluginFiles:
    """Add typed plugin records to the virtual tree."""

    @staticmethod
    def add_hparams(
        files: RunFiles,
        entries: list[JsonEntry],
        scalars: dict[str, dict[str, np.ndarray]],
        consumed: set[int],
    ) -> None:
        """Add a merged hparams summary file."""
        hparams = [entry for entry in entries if entry.tab == "hparams"]
        if not hparams:
            return
        files.add_fixed(
            ("hparams", "hparams.json"),
            LeafSpec(
                "json",
                max(e.wall_time for e in hparams),
                "data",
                hparams_json(hparams, scalars),
            ),
        )
        consumed.update(id(entry) for entry in hparams)

    @staticmethod
    def add_custom_scalars(
        files: RunFiles, entries: list[JsonEntry], consumed: set[int]
    ) -> None:
        """Add a merged custom scalar layout file."""
        layouts = [entry for entry in entries if entry.tab == "custom_scalars"]
        if not layouts:
            return
        files.add_fixed(
            ("custom_scalars", "layout.json"),
            LeafSpec(
                "json",
                max(e.wall_time for e in layouts),
                "data",
                custom_scalar_layout_json(layouts),
            ),
        )
        consumed.update(id(entry) for entry in layouts)

    @staticmethod
    def add_pr_curve(
        files: RunFiles, entry: JsonEntry, step_digits: int, *, npy: bool
    ) -> set[int]:
        """Add PR curve tables and, when enabled, the NPY tensor."""
        tensor = entry.payload.get("tensor") or {}
        data = tensor_to_array(tensor)
        if data is None or data.size == 0:
            return set()
        step = _Paths.step_name(entry.step, step_digits)
        dtype = tensor.get("dtype")
        narrow = dtype == BFLOAT16 or dtype in MINIFLOATS
        values = shortest(data, narrow=dtype) if narrow else data
        table = _TypedPluginFiles.pr_curve_table(values)
        for fmt in ("json", "tsv"):
            files.add(
                ("pr_curves",),
                entry.tag,
                f"{step}.{fmt}",
                LeafSpec("table", entry.wall_time, "series", table, format=fmt),
                step=entry.step,
            )
        if npy:
            files.add(
                ("pr_curves",),
                entry.tag,
                f"{step}.npy",
                LeafSpec("npy", entry.wall_time, "data", data),
                step=entry.step,
            )
        return {id(entry)}

    @staticmethod
    def add_tensor(files: RunFiles, entry: JsonEntry, step_digits: int) -> set[int]:
        """Add JSON and NPY views for one tensor record."""
        key: Literal["data", "tensor_entry"] = "data"
        data: np.ndarray | JsonEntry
        json_data: object
        tensor = entry.payload.get("tensor") or {}
        if entry.tensor_source is not None:
            key = "tensor_entry"
            data = json_data = entry
        elif tensor.get("dtype") == DT_STRING:
            preview = _TensorDType.string_preview(tensor)
            if preview is None:
                return set()
            cells, dtype = preview
            json_data = array_to_json(cells, dtype=dtype)
            data = cells.astype(dtype)
        else:
            array = tensor_to_array(tensor, copy_content=False)
            if array is None:
                return set()
            data = array
            json_data = _TensorDType.json(tensor, array)
        step = _Paths.step_name(entry.step, step_digits)
        files.add(
            ("tensors",),
            entry.tag,
            f"{step}.json",
            LeafSpec("json", entry.wall_time, key, json_data),
            step=entry.step,
        )
        files.add(
            ("tensors",),
            entry.tag,
            f"{step}.npy",
            LeafSpec("npy", entry.wall_time, key, data),
            step=entry.step,
        )
        return {id(entry)}

    @staticmethod
    def add_meshes(
        files: RunFiles,
        entries: list[JsonEntry],
        step_digits: int,
        consumed: set[int],
    ) -> None:
        """Add grouped mesh component archives."""
        nodes, used = mesh_nodes(entries, step_digits)
        for tag, name, node, step in nodes:
            files.add(("meshes",), tag, name, node, step=step)
        consumed.update(used)

    @staticmethod
    def pr_curve_table(data: np.ndarray) -> dict[str, np.ndarray]:
        """Return one row per threshold, or generic columns for another shape.

        A [6, N] tensor has the rows of PR_CURVE_ROWS. TensorBoard spaces the
        N thresholds evenly in [0, 1].
        """
        if data.ndim != 2 or data.shape[0] != len(PR_CURVE_ROWS):
            return _TypedPluginFiles.array_table(data)
        table = {"threshold": np.linspace(0.0, 1.0, data.shape[1])}
        table.update(zip(PR_CURVE_ROWS, data, strict=True))
        return table

    @staticmethod
    def array_table(data: np.ndarray) -> dict[str, np.ndarray]:
        """Return a column-oriented table from a tensor array."""
        values = (
            data.reshape((-1, data.shape[-1]))
            if data.ndim > 1
            else data.reshape((-1, 1))
        )
        return {f"value_{index}": values[:, index] for index in range(values.shape[1])}
