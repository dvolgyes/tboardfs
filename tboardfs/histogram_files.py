"""Add the per-step histogram and distribution files of a run."""

from functools import partial
from typing import Any

from tboardfs._step_npz import StepArchives
from tboardfs.epochs import _Epochs
from tboardfs.leaf_spec import LeafSpec
from tboardfs.model import EventFileCache
from tboardfs.paths import _Paths
from tboardfs.run_files import RunFiles
from tboardfs.skip_failure import skip_failure
from tboardfs.step_export import StepColumns
from tboardfs.tables import _TableExport, _TableMerge


def add_histogram_files(
    files: RunFiles,
    caches: list[EventFileCache],
    epochs: _Epochs,
    scalar_formats: tuple[str, ...],
    step_digits: int,
    *,
    tags: set[str] | None = None,
) -> bool:
    """Add the requested tags and report whether all producers succeeded."""
    histograms = epochs.align(
        _TableMerge.merge_run_tables(caches, histograms=True, tags=tags)
    )
    mtimes = _TableMerge.merge_mtimes(
        (cache.histogram_mtimes for cache in caches), tags=tags
    )
    complete = True
    archives = StepArchives()
    for tag, series in histograms.items():
        built = skip_failure(
            f"histogram {tag!r}",
            partial(
                _HistogramFiles.add_tag_files,
                files,
                {"tag": tag, "series": series, "mtime": mtimes.get(tag, 0.0)},
                scalar_formats,
                step_digits,
                archives,
            ),
        )
        complete = bool(built) and complete
    return complete


class _HistogramFiles:
    """Add per-step histogram and distribution files."""

    @staticmethod
    def add_tag_files(
        files: RunFiles,
        item: dict[str, Any],
        scalar_formats: tuple[str, ...],
        step_digits: int,
        archives: StepArchives,
    ) -> bool:
        """Add the histogram and distribution tables of one tag."""
        tag, series, mtime = item["tag"], item["series"], item["mtime"]
        for step, step_series in _TableMerge.split_steps(series):
            distribution = _TableMerge.distribution_from_histogram(step_series)
            del step_series["_start"]
            exact = StepColumns(
                _TableExport.narrow_digits(step_series, "npz"), archives
            )
            text = StepColumns(
                _TableExport.narrow_digits(step_series, "json"), archives
            )
            distribution_columns = StepColumns(distribution, archives)
            for fmt in scalar_formats:
                _HistogramFiles.add_step_table(
                    files,
                    {
                        "tab": "histograms",
                        "tag": tag,
                        "step": step,
                        "series": exact if fmt == "npz" else text,
                        "fmt": fmt,
                        "mtime": mtime,
                    },
                    step_digits,
                )
                _HistogramFiles.add_step_table(
                    files,
                    {
                        "tab": "distributions",
                        "tag": tag,
                        "step": step,
                        "series": distribution_columns,
                        "fmt": fmt,
                        "mtime": mtime,
                    },
                    step_digits,
                )
        return True

    @staticmethod
    def add_step_table(files: RunFiles, item: dict[str, Any], step_digits: int) -> None:
        """Add one per-step tabular file."""
        files.add(
            (item["tab"],),
            item["tag"],
            f"{_Paths.step_name(item['step'], step_digits)}.{item['fmt']}",
            LeafSpec(
                "table", item["mtime"], "series", item["series"], format=item["fmt"]
            ),
            step=item["step"],
        )
