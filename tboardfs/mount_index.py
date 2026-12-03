"""Refresh the active run and reuse complete persisted event indexes."""

import math
import os
from collections.abc import Callable, Generator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from stat import S_ISREG
from threading import Condition, Event
from typing import Any, TypedDict, cast

from loguru import logger

from tboardfs._directory import _PlainDirectory
from tboardfs.constants import DEFAULT_INDEX_WORKERS, DEFAULT_SOURCE_CHECK_SECONDS
from tboardfs.disk_index import DiskIndex, _IndexHit
from tboardfs.event_source import EventSource
from tboardfs.file_status import FileIdentity
from tboardfs.indexer import _MALFORMED_RECORD_ERRORS, _EventIndexer
from tboardfs.model import EventFileCache, RunCache
from tboardfs.proto_schema import _ProtoParser
from tboardfs.tensor_summary import TAGGED_RUN_METADATA
from tboardfs.tfrecord import _iter_tfrecords

_DEFAULT_DISK_INDEX_SIZE_MB = 2048


def _disk_index_directory(source: Path, mountpoint: Path | None) -> Path | None:
    """Reject unsafe cache paths before FUSE can hide any part of the path."""
    try:
        xdg = Path(os.environ.get("XDG_CACHE_HOME", ""))
        base = xdg if xdg.is_absolute() else Path.home() / ".cache"
        directory = base / "tboardfs" / "indexes-v1"
        if (
            not directory.is_absolute()
            or ".." in directory.parts
            or _has_symlink(directory)
        ):
            logger.warning("unsafe persistent index directory {}", directory)
            return None
        roots = (source.resolve(), mountpoint)
    except (OSError, RuntimeError) as error:
        logger.warning("cannot resolve persistent index directory: {}", error)
        return None
    for root in roots:
        if root is not None and (
            directory.is_relative_to(root) or root.is_relative_to(directory)
        ):
            logger.warning("persistent index directory {} overlaps {}", directory, root)
            return None
    return directory


def _has_symlink(directory: Path) -> bool:
    return any(parent.is_symlink() for parent in reversed(directory.parents)) or (
        directory.is_symlink()
    )


class MountIndexKeywords(TypedDict, total=False):
    """Optional indexing settings for the mount constructor."""

    index_workers: int
    disk_index: bool
    disk_index_size_mb: int
    source_check_seconds: float


class _ParsePriority:
    """Pause speculative parsing at record boundaries for foreground work."""

    _condition: Condition
    _foreground: int
    _stopping: bool

    def __init__(self) -> None:
        self._condition = Condition()
        self._foreground = 0
        self._stopping = False

    @contextmanager
    def foreground(self) -> Generator[None]:
        """Give foreground parsing and reads priority over speculative work."""
        with self._condition:
            self._foreground += 1
            self._condition.notify_all()
        try:
            yield
        finally:
            with self._condition:
                self._foreground -= 1
                self._condition.notify_all()

    def speculative_checkpoint(self, *, stop: Event | None = None) -> bool:
        """Wait while foreground work is active, unless shutdown was requested."""
        with self._condition:
            while self._foreground and not self._stopping:
                if stop is not None and stop.is_set():
                    return False
                self._condition.wait(0.05)
            return not self._stopping and not (stop is not None and stop.is_set())

    def stop(self) -> None:
        """Wake speculative work so it exits without waiting for parsing."""
        with self._condition:
            self._stopping = True
            self._condition.notify_all()


@dataclass(slots=True)
class _WarmIndexSlot:
    """Share only a completed speculative cache with its matching refresh."""

    pending: tuple[Path, Future[EventFileCache | None]] | None = None

    def take(self, path: Path) -> EventFileCache | None:
        """Consume a finished cache without waiting for speculative work."""
        pending = self.pending
        if pending is None or pending[0] != path or not pending[1].done():
            return None
        self.pending = None
        return pending[1].result()


@dataclass(frozen=True, slots=True)
class _IndexOptions:
    """Event-source lookup, worker limits, persistence, and optional warmup."""

    mountpoint: Path | None
    workers: int
    parallel_min_bytes: int
    disk: DiskIndex | None = None
    storage: Path | None = None
    source_check_seconds: float = DEFAULT_SOURCE_CHECK_SECONDS
    priority: _ParsePriority = field(default_factory=_ParsePriority, compare=False)
    warmup: _WarmIndexSlot = field(default_factory=_WarmIndexSlot, compare=False)

    @classmethod
    def create(
        cls,
        source: Path,
        mountpoint: str | Path | None,
        parallel_min_bytes: int,
        *,
        index_workers: int = DEFAULT_INDEX_WORKERS,
        disk_index: bool = False,
        disk_index_size_mb: int = _DEFAULT_DISK_INDEX_SIZE_MB,
        source_check_seconds: float = DEFAULT_SOURCE_CHECK_SECONDS,
    ) -> "_IndexOptions":
        """Build a passive service only when the caller opts into safe storage."""
        if not math.isfinite(source_check_seconds) or source_check_seconds < 0:
            raise ValueError("source_check_seconds must be finite and nonnegative")
        if index_workers < 1:
            raise ValueError("index_workers must be positive")
        if not isinstance(disk_index, bool):
            raise TypeError("disk_index must be a bool")
        if type(disk_index_size_mb) is not int or disk_index_size_mb < 1:
            raise ValueError("disk_index_size_mb must be a positive integer")
        mounted_at = Path(mountpoint).resolve() if mountpoint is not None else None
        storage = _disk_index_directory(source, mounted_at) if disk_index else None
        disk = (
            DiskIndex(storage, limit=disk_index_size_mb << 20, mountpoint=mounted_at)
            if storage is not None
            else None
        )
        return cls(
            mounted_at,
            index_workers,
            parallel_min_bytes,
            disk,
            storage,
            source_check_seconds,
        )

    def directory_time(self, directory: Path) -> float:
        """Read a backing directory's timestamp without scanning its entries."""
        try:
            return EventSource.directory_stat(
                directory, mountpoint=self.mountpoint, storage=self.storage
            ).st_mtime
        except OSError:
            return 0.0

    def candidates(self, paths: list[Path], run: RunCache) -> dict[Path, _IndexHit]:
        """Check only the not-yet-indexed files of this run."""
        if self.disk is None:
            return {}
        cold = [path for path in paths if path not in run.files]
        return self.disk.candidates(cold, self.workers) if cold else {}


type _SiblingFiles = tuple[tuple[bytes, tuple[int | None, ...]], ...]


@dataclass(frozen=True, slots=True)
class _SiblingSnapshot:
    """Compare the last indexed siblings without reconstructing the update plan."""

    parent: _PlainDirectory
    files: _SiblingFiles
    paths: frozenset[Path]

    @classmethod
    def capture(
        cls, run: RunCache, options: _IndexOptions
    ) -> "_SiblingSnapshot | None":
        """Keep checked fingerprints only for immediate siblings of one guarded parent."""
        if options.mountpoint is None or len(run.files) < 2:
            return None
        parent = next(iter(run.files)).parent
        roots = (options.mountpoint, options.storage)
        directory = _PlainDirectory.prepare(
            parent, tuple(str(root) for root in roots if root is not None)
        )
        if directory is None:
            return None
        files = []
        for path, cache in run.files.items():
            if path.parent != parent or path in roots or path.name in ("", ".", ".."):
                return None
            files.append((os.fsencode(path.name), cache.progress.checked_status))
        return cls(directory, tuple(files), frozenset(run.files))

    def matches(self) -> bool:
        """Check fresh no-follow status; defer any uncertain or changed source."""
        fd = self.parent.open()
        if fd is None:
            return False
        try:
            for name, expected in self.files:
                status = os.lstat(name, dir_fd=fd)
                if (
                    not S_ISREG(status.st_mode)
                    or FileIdentity.fingerprint(status) != expected
                ):
                    return False
        except OSError:
            return False
        finally:
            os.close(fd)
        return True


class _RunData:
    """Refresh event-file caches and collect run entries."""

    @staticmethod
    def refresh_event_files(
        run: RunCache,
        files: list[Path],
        *,
        force: bool,
        log: Callable[[str, object], None] | None,
        options: _IndexOptions,
    ) -> tuple[bool, EventFileCache | None]:
        """Report a change and the base index if exactly one source resumed."""
        parent = files[0].parent if len(files) > 1 and run.files and not force else None
        with EventSource._sibling_stat(
            parent,
            mountpoint=options.mountpoint,
            storage=options.storage if options.mountpoint is not None else None,
        ) as stat:
            return _RunData._refresh_sources(
                run, files, force=force, log=log, options=options, stat=stat
            )

    @staticmethod
    def _refresh_sources(
        run: RunCache,
        files: list[Path],
        *,
        force: bool,
        log: Callable[[str, object], None] | None,
        options: _IndexOptions,
        stat: Callable[[Path], os.stat_result],
    ) -> tuple[bool, EventFileCache | None]:
        """Apply status changes and carry metadata in source order."""
        changed = False
        base = None
        carry: dict[str, dict[str, Any]] = {}
        hits = options.candidates(files, run)
        retained = 0
        for source_path in sorted(files):
            old = run.files.get(source_path)
            reparse = force or (
                old is not None and old.progress.initial_metadata != carry
            )
            try:
                if old is None:
                    current = _RunData._cold_source(
                        source_path, carry, options, stat, log, hits.get(source_path)
                    )
                elif (
                    FileIdentity.fingerprint(stat(source_path))
                    != (old.progress.checked_status)
                    or reparse
                ):
                    current = _RunData._update_source(
                        source_path,
                        old=old,
                        force=reparse,
                        log=log,
                        initial_metadata=carry,
                        options=options,
                        hit=None,
                    )
                else:
                    current = old
                if current is not old:
                    run.files[source_path] = current
                    base = old if not changed and current.progress.resumed else None
                    changed = True
            except OSError as error:
                if not isinstance(error, FileNotFoundError):
                    logger.warning("cannot read event file {}: {}", source_path, error)
                if run.files.pop(source_path, None) is not None:
                    changed, base = True, None
                continue
            carry = current.progress.effective_metadata
            retained += 1
        if retained != len(run.files):
            for deleted in set(run.files) - set(files):
                if log is not None:
                    log("event file removed {}", deleted)
                del run.files[deleted]
                changed, base = True, None
        return changed, base

    @staticmethod
    def _cold_source(
        path: Path,
        metadata: dict[str, dict[str, Any]],
        options: _IndexOptions,
        stat: Callable[[Path], os.stat_result],
        log: Callable[[str, object], None] | None,
        hit: _IndexHit | None,
    ) -> EventFileCache:
        warmed = options.warmup.take(path)
        if warmed is not None and (
            warmed.progress.initial_metadata != metadata
            or warmed.progress.checked_status != FileIdentity.fingerprint(stat(path))
        ):
            warmed = None
        return _RunData._update_source(
            path,
            old=None,
            force=False,
            log=log,
            initial_metadata=metadata,
            options=options,
            hit=hit,
            warmed=warmed,
        )

    @staticmethod
    def parse_metadata(
        path: Path,
        initial_metadata: dict[str, dict[str, Any]],
        options: _IndexOptions,
        *,
        checkpoint: Callable[[], bool],
    ) -> dict[str, dict[str, Any]]:
        """Read only carry metadata needed to establish the next shard."""
        metadata = dict(initial_metadata)
        with EventSource.open(
            path, mountpoint=options.mountpoint, storage=options.storage
        ) as handle:
            status = os.fstat(handle.fileno())
            for record in _iter_tfrecords(handle):
                if not checkpoint():
                    raise InterruptedError("speculative metadata scan stopped")
                try:
                    message = cast(Any, _ProtoParser.event(record.payload))
                    kind = message.WhichOneof("what")
                    if kind == "summary":
                        for value in message.summary.value:
                            if value.HasField("metadata") and value.metadata.HasField(
                                "plugin_data"
                            ):
                                plugin_data = value.metadata.plugin_data
                                metadata[value.tag] = {
                                    "plugin_name": plugin_data.plugin_name,
                                    "plugin_content": plugin_data.content,
                                }
                    elif kind == "tagged_run_metadata":
                        metadata[message.tagged_run_metadata.tag] = {
                            "plugin_name": TAGGED_RUN_METADATA,
                            "plugin_content": b"",
                        }
                except _MALFORMED_RECORD_ERRORS:
                    continue
            if FileIdentity.fingerprint(
                os.fstat(handle.fileno())
            ) != FileIdentity.fingerprint(status) or FileIdentity.fingerprint(
                EventSource.stat(
                    path, mountpoint=options.mountpoint, storage=options.storage
                )
            ) != FileIdentity.fingerprint(status):
                raise OSError(f"event file changed during metadata scan: {path}")
        return metadata

    @staticmethod
    def warm(
        path: Path,
        options: _IndexOptions,
        *,
        log: bool,
        stop: Event | None = None,
        initial_metadata: dict[str, dict[str, Any]] | None = None,
        publish_pending: bool = False,
        validate_context: Callable[[], bool] | None = None,
    ) -> None:
        """Index one source speculatively without publishing it to a run."""
        pending: Future[EventFileCache | None] | None = None
        if publish_pending:
            pending = Future()
            options.warmup.pending = (path, pending)
        checkpoint: Callable[[], bool] = lambda: (
            options.priority.speculative_checkpoint(stop=stop)
        )
        cache: EventFileCache | None = None
        hit: _IndexHit | None = None
        metadata = initial_metadata if initial_metadata is not None else {}
        try:
            if checkpoint() and options.disk is not None:
                hits = options.disk.candidates([path], 1, checkpoint=checkpoint)
                hit = hits.get(path)
                if hit is not None:
                    cache = options.disk.load(hit, path, metadata)
            if cache is None and checkpoint():
                if log:
                    logger.info("parsing {}", path)
                cache = _RunData.parse_event_file(
                    path,
                    old=None,
                    initial_metadata=metadata,
                    options=options,
                    force=False,
                    checkpoint=checkpoint,
                )

            if (
                cache is not None
                and checkpoint()
                and (validate_context is None or validate_context())
                and options.disk is not None
                and cache.progress.provenance.cacheable
                and cache.progress.processed_pos == cache.progress.last_checked_size
            ):
                options.disk.save(
                    cache,
                    hit,
                    speculative=True,
                    checkpoint=checkpoint,
                    publish_guard=validate_context,
                )
        except (OSError, InterruptedError) as error:
            if not isinstance(error, InterruptedError | FileNotFoundError):
                logger.warning("cannot warm event file {}: {}", path, error)
        finally:
            if pending is not None:
                pending.set_result(cache)

    @staticmethod
    def _update_source(
        source_path: Path,
        *,
        old: EventFileCache | None,
        force: bool,
        log: Callable[[str, object], None] | None,
        initial_metadata: dict[str, dict[str, Any]],
        options: _IndexOptions,
        hit: _IndexHit | None,
        warmed: EventFileCache | None = None,
    ) -> EventFileCache:
        """Load or parse an index after detecting a new or changed source."""
        disk = options.disk if old is None else None
        cache = warmed
        if cache is None and disk is not None and hit is not None:
            cache = disk.load(hit, source_path, initial_metadata)
            if cache is not None:
                return cache
        if cache is None:
            if log is not None:
                log("parsing {}", source_path)
            cache = _RunData.parse_event_file(
                source_path,
                old=old,
                initial_metadata=initial_metadata,
                options=options,
                force=force,
            )
        if (
            disk is not None
            and cache.progress.provenance.cacheable
            and cache.progress.processed_pos == cache.progress.last_checked_size
        ):
            disk.save(cache, hit)
        return cache

    @staticmethod
    def parse_event_file(
        path: Path,
        *,
        old: EventFileCache | None,
        initial_metadata: dict[str, dict[str, Any]],
        options: _IndexOptions,
        force: bool,
        checkpoint: Callable[[], bool] | None = None,
    ) -> EventFileCache:
        """Select the complete cold parser, with the live serial parser as fallback."""
        if (
            checkpoint is None
            and old is None
            and options.workers > 1
            and EventSource.stat(path, mountpoint=options.mountpoint).st_size
            >= options.parallel_min_bytes
        ):
            parallel = import_module("tboardfs.parallel_index")
            cache: EventFileCache | None = parallel.parallel_index(
                path,
                options.workers,
                initial_metadata=initial_metadata,
                mountpoint=options.mountpoint,
            )
            if cache is not None:
                return cache
        return _EventIndexer.parse_event_file(
            path,
            ignore_truncated=True,
            base_cache=None if force else old,
            initial_metadata=initial_metadata,
            mountpoint=options.mountpoint,
            storage=options.storage,
            retain_tensor_extents=old is None and options.disk is not None,
            checkpoint=checkpoint,
        )
