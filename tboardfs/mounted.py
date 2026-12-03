"""mfusepy operations for direct file I/O and typed directory listings."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from stat import S_IFDIR, S_IFREG
from threading import Event, Thread
from typing import Any, Protocol

from mfusepy import Operations

from tboardfs.constants import TENSORBOARD_EVENT_GLOB
from tboardfs.event_source import EventSource
from tboardfs.file_status import FileIdentity
from tboardfs.filesystem import TensorBoardFS
from tboardfs.leaf_spec import LeafSpec
from tboardfs.mount_index import _IndexOptions, _RunData
from tboardfs.paths import _Paths
from tboardfs.raw_frames import _RawFrameChildren
from tboardfs.run_listing import RunListing

_WarmCandidate = tuple[int, Path, tuple[int | None, ...]]


@dataclass
class _WarmState:
    """Memoized carry and source outcomes for one speculative sweep."""

    metadata_after: dict[Path, dict[str, dict[str, Any]]] = field(default_factory=dict)
    known_indexes: set[Path] = field(default_factory=set)
    unavailable_indexes: set[Path] = field(default_factory=set)
    blocked_runs: set[Path] = field(default_factory=set)


class _FileInfo(Protocol):
    """The ``fuse_file_info`` fields that the operations use."""

    flags: int
    fh: int
    direct_io: int


class MountedTensorBoardFS(TensorBoardFS, Operations):  # type: ignore[misc]
    """TensorBoardFS operations for a FUSE mount made with ``raw_fi=True``.

    The kernel page cache and its cached file size are shared by every
    handle of a file, so with a growing run they mix bytes of two versions.
    Each open file therefore uses direct I/O: the kernel sends every read
    to the bytes kept for that handle and does not stop at a cached size.
    File info arguments are ``fuse_file_info`` structures, or ``None`` when
    the kernel has no open handle.
    """

    _warm_stop: Event | None = None
    _warm_started: bool = False

    def _start_index_warmup(self) -> None:
        """Start one speculative worker without delaying FUSE initialization."""
        if self._warm_started:
            return
        self._warm_started = True
        self._warm_stop = Event()
        Thread(
            target=self._warm_index,
            name="tboardfs-index-warmup",
            daemon=True,
        ).start()

    def _warm_index(self) -> None:
        """Sweep sources newest-first when persistent caching is usable."""
        options = self._state.index
        disk = options.disk
        disk_usable = disk is not None and disk.usable
        stop = self._warm_stop
        candidates: list[_WarmCandidate] = []
        latest: _WarmCandidate | None = None
        for directory, entries in _Paths.mount_walk(self.source, self._allowed):
            if stop is not None and stop.is_set():
                return
            for entry in entries:
                if stop is not None and stop.is_set():
                    return
                if not fnmatchcase(entry.name, TENSORBOARD_EVENT_GLOB):
                    continue
                path = directory / entry.name
                try:
                    status = EventSource.stat(
                        path, mountpoint=options.mountpoint, storage=options.storage
                    )
                except OSError:
                    continue
                candidate = (
                    status.st_mtime_ns,
                    path,
                    FileIdentity.fingerprint(status),
                )
                if disk_usable:
                    candidates.append(candidate)
                elif latest is None or candidate[:2] > latest[:2]:
                    latest = candidate
        if disk_usable:
            candidates.sort(key=lambda item: (-item[0], item[1]))
            self._warm_cached_indexes(candidates, options, stop)
        elif latest is not None and (stop is None or not stop.is_set()):
            _RunData.warm(
                latest[1],
                options,
                log=self.log_to_screen,
                stop=stop,
                publish_pending=True,
            )

    def _warm_cached_indexes(
        self,
        candidates: list[_WarmCandidate],
        options: _IndexOptions,
        stop: Event | None,
    ) -> None:
        """Walk persistent candidates while carrying run-local metadata."""
        disk = options.disk
        if disk is None:
            return
        by_parent: dict[Path, list[_WarmCandidate]] = {}
        for candidate in candidates:
            by_parent.setdefault(candidate[1].parent, []).append(candidate)
        for run_sources in by_parent.values():
            run_sources.sort(key=lambda item: item[1])
        state = _WarmState()
        checkpoint: Callable[[], bool] = lambda: (
            options.priority.speculative_checkpoint(stop=stop)
        )
        for candidate in candidates:
            if not checkpoint():
                return
            self._warm_cached_source(
                candidate,
                by_parent[candidate[1].parent],
                options,
                stop,
                checkpoint,
                state,
            )

    def _warm_cached_source(
        self,
        candidate: _WarmCandidate,
        run_sources: list[_WarmCandidate],
        options: _IndexOptions,
        stop: Event | None,
        checkpoint: Callable[[], bool],
        state: _WarmState,
    ) -> None:
        """Warm one candidate after deriving its exact same-run carry."""
        _, path, expected = candidate
        parent = path.parent
        if parent in state.blocked_runs:
            return
        prefix = [item for item in run_sources if item[1] < path]
        metadata: dict[str, dict[str, Any]] = {}
        try:
            for _, previous, _ in prefix:
                if previous in state.metadata_after:
                    metadata = state.metadata_after[previous]
                    continue
                disk = options.disk
                if disk is None:
                    return
                hit = disk.candidates([previous], 1, checkpoint=checkpoint).get(
                    previous
                )
                cache = disk.load(hit, previous, metadata) if hit is not None else None
                if cache is not None:
                    metadata = cache.progress.effective_metadata
                    state.known_indexes.add(previous)
                else:
                    if hit is not None:
                        state.unavailable_indexes.add(previous)
                    metadata = _RunData.parse_metadata(
                        previous, metadata, options, checkpoint=checkpoint
                    )
                state.metadata_after[previous] = metadata
        except (OSError, ValueError, InterruptedError):
            state.blocked_runs.add(parent)
            return
        if path in state.known_indexes or path in state.unavailable_indexes:
            return
        _RunData.warm(
            path,
            options,
            log=self.log_to_screen,
            stop=stop,
            initial_metadata=metadata,
            validate_context=lambda: self._warm_context_matches(
                path, expected, prefix, options
            ),
        )

    @staticmethod
    def _warm_context_matches(
        path: Path,
        expected: tuple[int | None, ...],
        prefix: list[_WarmCandidate],
        options: _IndexOptions,
    ) -> bool:
        """Require the exact source and same-run lexical prefix snapshots."""
        for _, previous, fingerprint in prefix:
            try:
                current = EventSource.stat(
                    previous,
                    mountpoint=options.mountpoint,
                    storage=options.storage,
                )
            except OSError:
                return False
            if FileIdentity.fingerprint(current) != fingerprint:
                return False
        try:
            current = EventSource.stat(
                path, mountpoint=options.mountpoint, storage=options.storage
            )
        except OSError:
            return False
        return FileIdentity.fingerprint(current) == expected

    def destroy(self, path: str) -> None:
        """Stop background work without delaying unmount for parsing or I/O."""
        del path
        if self._warm_stop is not None:
            self._warm_stop.set()
        self._state.index.priority.stop()

    def open(self, path: str, info: _FileInfo) -> int:  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        """Open a virtual file with direct I/O."""
        with self._state.index.priority.foreground():
            info.fh = super().open(path, info.flags)
        info.direct_io = 1
        return 0

    def release(self, path: str, info: _FileInfo) -> int:  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        """Free the bytes kept for the handle in the file info."""
        return super().release(path, info.fh)

    def getattr(  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self, path: str, *file_handles: _FileInfo | None
    ) -> dict[str, Any]:
        """Return stat data for a path or for the handle in the file info."""
        return super().getattr(path, *self._handles(file_handles))

    def readdir(  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self, path: str, *file_handles: object
    ) -> Iterator[tuple[str, int, int]]:
        """Return type hints with offset zero so libfuse paginates the listing."""
        del file_handles
        directory, names = self._listed_directory(path)
        children = directory["children"]

        yield ".", S_IFDIR, 0
        yield "..", S_IFDIR, 0
        if isinstance(children, _RawFrameChildren):
            for name in names:
                yield name, S_IFREG, 0
            return
        entries = children.entries if isinstance(children, RunListing) else children
        for name in names:
            mode = S_IFDIR if LeafSpec.kind_of(entries[name]) == "dir" else S_IFREG
            yield name, mode, 0

    def read(  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self, path: str, size: int, offset: int, *file_handles: _FileInfo | None
    ) -> bytes:
        """Read a byte range through the handle in the file info."""
        with self._state.index.priority.foreground():
            return super().read(path, size, offset, *self._handles(file_handles))

    @staticmethod
    def _handles(file_infos: tuple[_FileInfo | None, ...]) -> tuple[object, ...]:
        return tuple(None if info is None else info.fh for info in file_infos)
