"""The mfusepy mount adapter maps raw FUSE file info onto TensorBoardFS handles."""

import json
import os
from ctypes import memset, pointer, sizeof
from errno import ENOENT, ENOTDIR
from importlib.resources import files
from pathlib import Path
from stat import S_IFDIR, S_IFMT, S_IFREG, S_ISREG
from threading import Event, Thread, current_thread
from types import SimpleNamespace

import mfusepy
import pytest
from test_incremental_parse import _frame
from test_open_handles import LOSS, _append
from test_payload_spans import _PNG as PNG
from test_tf2_summaries import _images

from tboardfs.constants import DEFAULT_SOURCE_CHECK_SECONDS
from tboardfs.file_attributes import _FileAttributes
from tboardfs.index_catalog import CacheCatalog
from tboardfs.index_policy import IndexPolicy
from tboardfs.mount_binding import MountBinding
from tboardfs.mount_index import _RunData
from tboardfs.mounted import MountedTensorBoardFS


def _mounted(
    tmp_path: Path, *, source_check_seconds: float = DEFAULT_SOURCE_CHECK_SECONDS
) -> tuple[MountedTensorBoardFS, Path]:
    event = tmp_path / "events.out.tfevents"
    _append(event, 0, 1)
    fs = MountedTensorBoardFS(
        tmp_path, refresh_age_seconds=0, source_check_seconds=source_check_seconds
    )
    return fs, event


def _binding(fs: MountedTensorBoardFS, monkeypatch: pytest.MonkeyPatch) -> MountBinding:
    """Initialize the real adapter without entering the kernel mount loop."""

    def init(
        binding: mfusepy.FUSE,
        operations: MountedTensorBoardFS,
        _mountpoint: str,
        **options: bool,
    ) -> None:
        binding.operations = operations
        binding.encoding = "utf-8"
        binding.errors = "strict"
        binding.raw_fi = options["raw_fi"]
        binding.use_ns = False

    monkeypatch.setattr(mfusepy.FUSE, "__init__", init)
    return MountBinding(fs, "/unused", raw_fi=True)


def _stat(
    binding: MountBinding, path: str, info: mfusepy.fuse_file_info | None = None
) -> mfusepy.c_stat:
    actual, expected = mfusepy.c_stat(), mfusepy.c_stat()
    actual_ptr, expected_ptr = pointer(actual), pointer(expected)
    info_ptr = pointer(info) if info is not None else None
    encoded = path.encode()
    memset(actual_ptr, 0xFF, sizeof(actual))
    assert binding.fgetattr(encoded, actual_ptr, info_ptr) == 0
    assert mfusepy.FUSE.fgetattr(binding, encoded, expected_ptr, info_ptr) == 0
    assert bytes(actual) == bytes(expected)
    return actual


def test_getattr_repopulates_stat_from_resolved_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Equal sizes and whole seconds cannot hide mode, owner or mtime changes."""
    fs, _ = _mounted(tmp_path)
    binding = _binding(fs, monkeypatch)
    directory = _FileAttributes(True, 0, 100.125, (1001, 1002))
    empty = directory._replace(directory=False)
    file = empty._replace(size=513)
    other_owner = file._replace(owner=(1003, 1004))
    later = file._replace(mtime=100.625)
    attrs = {LOSS: directory}

    def resolve(path: str, _file_handles: tuple[object, ...]) -> _FileAttributes:
        if path not in attrs:
            raise FileNotFoundError(ENOENT, "No such virtual file", path)
        return attrs[path]

    monkeypatch.setattr(fs, "_attributes", resolve)
    for current in (directory, empty, file, other_owner, later, directory, file):
        attrs[LOSS] = current
        result = _stat(binding, LOSS)
        assert S_IFMT(result.st_mode) == (S_IFDIR if current.directory else S_IFREG)
        assert result.st_size == current.size
        assert (result.st_uid, result.st_gid) == current.owner
        if hasattr(result, "st_blocks"):
            assert result.st_blocks == (current.size + 511) // 512
        if hasattr(result, "st_mtimespec"):
            assert result.st_mtimespec.tv_nsec == int((current.mtime % 1) * 10**9)

    del attrs[LOSS]
    with pytest.raises(OSError) as raised:
        binding.fgetattr(LOSS.encode(), pointer(mfusepy.c_stat()), None)
    assert raised.value.errno == ENOENT


def test_getattr_keeps_old_handle_after_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fs, event = _mounted(tmp_path, source_check_seconds=0)
    binding = _binding(fs, monkeypatch)
    info = mfusepy.fuse_file_info()
    assert fs.open(LOSS, info) == 0
    original = _stat(binding, LOSS, info)
    assert _stat(binding, LOSS).st_size == original.st_size

    _append(event, 2)

    current = _stat(binding, LOSS)
    assert current.st_size > original.st_size
    pinned = _stat(binding, LOSS, info)
    assert pinned.st_size == len(fs.read(LOSS, 1 << 20, 0, info))
    assert bytes(pinned) == bytes(original)
    assert fs.release(LOSS, info) == 0


def test_open_uses_direct_io_and_keeps_a_version(tmp_path: Path) -> None:
    """The kernel must not cache pages or sizes across file versions."""
    fs, event = _mounted(tmp_path, source_check_seconds=0)
    info = SimpleNamespace(flags=0, fh=0, direct_io=0)

    assert fs.open(LOSS, info) == 0
    _append(event, 2)

    assert info.direct_io == 1
    data = fs.read(LOSS, 1 << 20, 0, info)
    assert len(json.loads(data)) == 2
    assert fs.getattr(LOSS, info)["st_size"] == len(data)
    assert fs.getattr(LOSS, None)["st_size"] > len(data)


def test_release_frees_the_version_of_the_file_info(tmp_path: Path) -> None:
    """After release the same file info number reads the current version."""
    fs, event = _mounted(tmp_path, source_check_seconds=0)
    info = SimpleNamespace(flags=0, fh=0, direct_io=0)
    fs.open(LOSS, info)
    _append(event, 2)

    fs.release(LOSS, info)

    assert len(json.loads(fs.read(LOSS, 1 << 20, 0, info))) == 3


def test_directory_hints_report_virtual_types_and_keep_listing_errors(
    tmp_path: Path,
) -> None:
    fs, _ = _mounted(tmp_path)
    assert ("scalars", S_IFDIR, 0) in fs.readdir("/", 0)
    assert list(fs.readdir("/scalars", 0)) == [
        (".", S_IFDIR, 0),
        ("..", S_IFDIR, 0),
        ("loss.json", S_IFREG, 0),
        ("loss.tsv", S_IFREG, 0),
    ]
    for path, code in ((LOSS, ENOTDIR), ("/missing", ENOENT)):
        with pytest.raises(OSError) as raised:
            list(fs.readdir(path, 0))
        assert raised.value.errno == code


def test_mount_root_exposes_llms_guide_as_a_regular_file(tmp_path: Path) -> None:
    fs, _ = _mounted(tmp_path)
    expected = files("tboardfs").joinpath("llms.txt").read_bytes()
    info = SimpleNamespace(flags=0, fh=0, direct_io=0)

    assert ("llms.txt", S_IFREG, 0) in fs.readdir("/", 0)
    assert S_ISREG(fs.getattr("/llms.txt")["st_mode"])
    assert fs.open("/llms.txt", info) == 0
    assert fs.read("/llms.txt", len(expected), 0, info) == expected
    fs.release("/llms.txt", info)


def test_root_run_name_cannot_hide_llms_guide(tmp_path: Path) -> None:
    source = tmp_path / "logs"
    event = source / "llms.txt" / "events.out.tfevents"
    event.parent.mkdir(parents=True)
    _append(event, 0)
    _append(source / "events.out.tfevents.root", 1)
    _append(source / "events.out.tfevents", 0)
    fs = MountedTensorBoardFS(source, refresh_age_seconds=0, source_check_seconds=0)

    assert ("llms.txt", S_IFREG, 0) in fs.readdir("/", 0)
    assert ("llms.txt~2", S_IFDIR, 0) in fs.readdir("/", 0)
    path = f"/llms.txt~2{LOSS}"
    assert len(json.loads(fs.read(path, 1 << 20, 0))) == 1

    _append(event, 2)

    assert len(json.loads(fs.read(path, 1 << 20, 0))) == 2
    assert ("llms.txt", S_IFREG, 0) in fs.readdir("/", 0)


def test_llms_guide_survives_incremental_run_updates(tmp_path: Path) -> None:
    source = tmp_path / "logs"
    event = source / "experiment" / "events.out.tfevents"
    event.parent.mkdir(parents=True)
    _append(event, 0)
    fs = MountedTensorBoardFS(source, refresh_age_seconds=0, source_check_seconds=0)
    path = f"/experiment{LOSS}"

    assert len(json.loads(fs.read(path, 1 << 20, 0))) == 1
    _append(event, 2)
    assert len(json.loads(fs.read(path, 1 << 20, 0))) == 2
    assert ("llms.txt", S_IFREG, 0) not in fs.readdir("/", 0)
    assert ("llms.txt", S_IFREG, 0) in fs.readdir("/experiment", 0)


def test_mount_init_returns_while_newest_event_is_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    run_dir = source / "group" / "run"
    run_dir.mkdir(parents=True)
    older = source / "events.out.tfevents.older"
    newest = run_dir / "events.out.tfevents.newest"
    _append(older, 1)
    _append(newest, 2)
    older_ns = 1_000_000_000
    newest_ns = 2_000_000_000

    os.utime(older, ns=(older_ns, older_ns))
    os.utime(newest, ns=(newest_ns, newest_ns))
    mountpoint = tmp_path / "mount"
    mountpoint.mkdir()
    blocked = mountpoint / "events.out.tfevents.blocked"
    _append(blocked, 3)
    (source / blocked.name).symlink_to(blocked)

    entered_parser = Event()
    release_parser = Event()
    warmup_finished = Event()
    parsed: list[Path] = []
    foreground: list[Path] = []
    parse = _RunData.parse_event_file

    def gated_parse(path: Path, **kwargs: object):
        if current_thread().name == "tboardfs-index-warmup":
            parsed.append(path)
            entered_parser.set()
            assert release_parser.wait(5)
        else:
            foreground.append(path)
        return parse(path, **kwargs)

    monkeypatch.setattr(_RunData, "parse_event_file", staticmethod(gated_parse))
    ready = Event()

    def binding_init(
        binding: mfusepy.FUSE,
        operations: MountedTensorBoardFS,
        _mountpoint: str,
        **_options: object,
    ) -> None:
        binding.operations = operations
        binding._init(None, None)
        ready.set()

    monkeypatch.setattr(mfusepy.FUSE, "__init__", binding_init)
    fs = MountedTensorBoardFS(source, mountpoint=mountpoint, refresh_age_seconds=0)
    custom_init: list[str] = []
    fs.init = custom_init.append

    def finish_warmup(self: MountedTensorBoardFS) -> None:
        try:
            original_warm_index(self)
        finally:
            warmup_finished.set()

    original_warm_index = MountedTensorBoardFS._warm_index
    monkeypatch.setattr(MountedTensorBoardFS, "_warm_index", finish_warmup)
    try:
        MountBinding(
            fs,
            str(mountpoint),
            foreground=True,
            ro=True,
            raw_fi=True,
            attr_timeout=0,
        )
        assert ready.is_set()
        assert custom_init == ["/"]
        assert entered_parser.wait(2)
        rows = json.loads(fs.read("/group/run/scalars/loss.json", 4096, 0))
        assert [(row["step"], row["wall_time"]) for row in rows] == [(2, 102.0)]
        assert parsed == [newest]
        assert newest in foreground
        assert warmup_finished.is_set() is False
    finally:
        release_parser.set()

    assert warmup_finished.wait(5)
    rows = json.loads(fs.read("/group/run/scalars/loss.json", 4096, 0))
    assert [(row["step"], row["wall_time"]) for row in rows] == [(2, 102.0)]
    rows = json.loads(fs.read("/scalars/loss.json", 4096, 0))
    assert [row["step"] for row in rows] == [1]
    assert parsed == [newest]


def test_mount_does_not_start_warmup_when_operations_init_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fs = MountedTensorBoardFS(tmp_path)
    failure = RuntimeError("operation init failed")
    warmups: list[bool] = []

    def init_operations(_path: str) -> None:
        raise failure

    def binding_init(
        binding: mfusepy.FUSE,
        operations: MountedTensorBoardFS,
        _mountpoint: str,
        **_options: object,
    ) -> None:
        binding.operations = operations
        binding._init(None, None)

    monkeypatch.setattr(fs, "init", init_operations)
    monkeypatch.setattr(fs, "_start_index_warmup", lambda: warmups.append(True))
    monkeypatch.setattr(mfusepy.FUSE, "__init__", binding_init)

    with pytest.raises(RuntimeError) as raised:
        MountBinding(fs, "/unused", raw_fi=True)

    assert raised.value is failure
    assert warmups == []


def test_disk_warmup_sweeps_globally_while_foreground_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "runs"
    storage = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(storage))
    newest = source / "z" / "events.out.tfevents.newest"
    first_tie = source / "a" / "events.out.tfevents.first"
    second_tie = source / "b" / "events.out.tfevents.second"
    older = source / "older" / "events.out.tfevents.older"
    foreground = source / "read" / "events.out.tfevents.read"
    ordered = [newest, first_tie, second_tie, older, foreground]
    for path, mtime in zip(ordered, [4, 3, 3, 2, 1], strict=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_frame(_images(1, PNG)))
        os.utime(path, ns=(mtime, mtime))

    catalog = CacheCatalog(storage / "tboardfs" / "indexes-v1", 1 << 20)
    policy = IndexPolicy.capture()
    assert policy is not None
    entered, release, finished = Event(), Event(), Event()
    parsed: list[Path] = []
    completed: list[Path] = []
    expected: list[bytes] = []
    parse = _RunData.parse_event_file

    def record(path: Path):
        return catalog.find(path, path.stat().st_size, policy.id)

    def gated_parse(path: Path, **kwargs: object):
        if current_thread().name == "tboardfs-index-warmup":
            if parsed and record(parsed[-1]) is not None:
                completed.append(parsed[-1])
            parsed.append(path)
            if path == newest:
                entered.set()
                assert release.wait(10)
        return parse(path, **kwargs)

    fs = MountedTensorBoardFS(source, disk_index=True, index_workers=1)
    warm = fs._warm_index

    def finish_warmup() -> None:
        try:
            warm()
        finally:
            finished.set()

    monkeypatch.setattr(_RunData, "parse_event_file", staticmethod(gated_parse))
    monkeypatch.setattr(fs, "_warm_index", finish_warmup)
    fs._start_index_warmup()
    reader = Thread(
        target=lambda: expected.append(fs.read("/read/images/img/000001.png", 4096, 0)),
        daemon=True,
    )
    try:
        assert entered.wait(5)
        reader.start()
        reader.join(5)
        assert expected == [PNG]
        assert not finished.is_set()
        foreground_record = record(foreground)
        assert foreground_record is not None
        assert record(newest) is None
    finally:
        release.set()

    assert finished.wait(5)
    assert parsed == ordered[:-1]
    assert completed == ordered[:-2]
    assert all(record(path) is not None for path in ordered)
    assert record(foreground) == foreground_record
    assert fs.read("/z/images/img/000001.png", 4096, 0) == PNG


def test_disk_warmup_uses_exact_inherited_metadata_and_preserves_foreground(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    storage = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(storage))
    definition = source / "events.out.tfevents.1"
    dependent = source / "events.out.tfevents.2"
    definition.write_bytes(_frame(_images(1, PNG)))
    value = _images(2, PNG)
    value.summary.value[0].ClearField("metadata")
    dependent.write_bytes(_frame(value))
    os.utime(definition, ns=(1, 1))
    os.utime(dependent, ns=(2, 2))

    fs = MountedTensorBoardFS(source, disk_index=True, index_workers=1)
    entered, release, finished = Event(), Event(), Event()
    parsed_initial: list[dict[str, dict[str, object]]] = []
    parse = _RunData.parse_event_file
    disk = fs._state.index.disk
    assert disk is not None
    save = disk.save

    def gated_parse(path: Path, **kwargs: object):
        cache = parse(path, **kwargs)
        if current_thread().name == "tboardfs-index-warmup" and path == dependent:
            parsed_initial.append(kwargs["initial_metadata"])  # type: ignore[arg-type]
            entered.set()
            assert release.wait(10)
        return cache

    def gated_save(cache, hit, **kwargs: object) -> None:
        if kwargs.get("speculative"):
            entered.set()
            assert release.wait(10)
        save(cache, hit, **kwargs)

    warm = fs._warm_index

    def finish_warmup() -> None:
        try:
            warm()
        finally:
            finished.set()

    monkeypatch.setattr(_RunData, "parse_event_file", staticmethod(gated_parse))
    monkeypatch.setattr(disk, "save", gated_save)
    monkeypatch.setattr(fs, "_warm_index", finish_warmup)
    fs._start_index_warmup()
    try:
        assert entered.wait(5)
        assert fs.read("/images/img/000002.png", 4096, 0) == PNG
        expected_metadata = _RunData.parse_metadata(
            definition, {}, fs._state.index, checkpoint=lambda: True
        )
        assert parsed_initial == [expected_metadata]
    finally:
        release.set()

    assert finished.wait(5)
    hit = disk.candidates([dependent], 1).get(dependent)
    assert hit is not None
    assert disk.load(hit, dependent, {}) is None
    cached = disk.load(hit, dependent, expected_metadata)
    assert cached is not None
    assert cached.progress.initial_metadata == expected_metadata
    assert fs.read("/images/img/000002.png", 4096, 0) == PNG


def test_disk_warmup_skips_shards_after_corrupt_metadata_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    storage = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(storage))
    corrupt = source / "events.out.tfevents.1"
    dependent = source / "events.out.tfevents.2"
    corrupt.write_bytes(b"\x01\x02")
    dependent.write_bytes(_frame(_images(2, PNG)))
    os.utime(corrupt, ns=(1, 1))
    os.utime(dependent, ns=(2, 2))
    fs = MountedTensorBoardFS(source, disk_index=True, index_workers=1)
    finished = Event()
    warm = fs._warm_index

    def finish_warmup() -> None:
        try:
            warm()
        finally:
            finished.set()

    monkeypatch.setattr(fs, "_warm_index", finish_warmup)
    fs._start_index_warmup()
    assert finished.wait(5)
    catalog = CacheCatalog(storage / "tboardfs" / "indexes-v1", 1 << 20)
    policy = IndexPolicy.capture()
    assert policy is not None
    assert catalog.find(dependent, dependent.stat().st_size, policy.id) is None


def test_unmount_does_not_wait_for_a_blocked_warmup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    event = tmp_path / "events.out.tfevents"
    _append(event, 1)
    fs = MountedTensorBoardFS(tmp_path)
    entered, release, finished, destroyed = Event(), Event(), Event(), Event()
    parse = _RunData.parse_event_file

    def gated_parse(path: Path, **kwargs: object):
        entered.set()
        assert release.wait(10)
        return parse(path, **kwargs)

    warm = fs._warm_index

    def finish_warmup() -> None:
        try:
            warm()
        finally:
            finished.set()

    monkeypatch.setattr(_RunData, "parse_event_file", staticmethod(gated_parse))
    monkeypatch.setattr(fs, "_warm_index", finish_warmup)
    fs._start_index_warmup()
    assert entered.wait(5)
    Thread(target=lambda: (fs.destroy("/"), destroyed.set()), daemon=True).start()
    try:
        assert destroyed.wait(1)
    finally:
        release.set()
    assert finished.wait(5)
