"""Project ordinary source files and read them through guarded descriptors."""

import os
from collections.abc import Iterable
from errno import ENOENT
from fnmatch import fnmatchcase
from pathlib import Path
from stat import S_ISLNK, S_ISREG
from typing import Any

from tboardfs.constants import TENSORBOARD_EVENT_GLOB
from tboardfs.errors import fuse_error
from tboardfs.file_times import FileTimes
from tboardfs.paths import NAME_MAP, _DirectoryNode, _Paths
from tboardfs.run_places import RunPlaces


class _SourceFile:
    """Pin one ordinary file for range reads, including across atomic replacement."""

    fd: int

    def __init__(self, fd: int) -> None:
        self.fd = fd

    @classmethod
    def open(
        cls, path: Path, mountpoint: Path | None, storage: Path | None
    ) -> "_SourceFile":
        """Verify the source inode before opening it for read access."""
        path = path.absolute()
        if ".." in path.parts or any(
            root is not None and path.is_relative_to(root)
            for root in (mountpoint, storage)
        ):
            raise fuse_error(ENOENT)
        try:
            pinned = cls._pin(path)
            try:
                if not S_ISREG(os.fstat(pinned).st_mode):
                    raise fuse_error(ENOENT)
                return cls(
                    os.open(f"/proc/self/fd/{pinned}", os.O_RDONLY | os.O_CLOEXEC)
                )
            finally:
                os.close(pinned)
        except OSError as error:
            raise fuse_error(error.errno or ENOENT) from error

    @staticmethod
    def _pin(path: Path) -> int:
        flags = os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC
        parent = os.open("/", flags | os.O_DIRECTORY)
        try:
            for component in path.parts[1:-1]:
                child = os.open(component, flags | os.O_DIRECTORY, dir_fd=parent)
                os.close(parent)
                parent = child
            return os.open(path.name, flags, dir_fd=parent)
        finally:
            os.close(parent)

    @property
    def size(self) -> int:
        """Return the current length of the open file."""
        return os.fstat(self.fd).st_size

    def read(self, size: int, offset: int) -> bytes:
        """Read up to size bytes from offset without moving a shared cursor."""
        return os.pread(self.fd, size, offset)

    def close(self) -> None:
        """Release the open file descriptor."""
        os.close(self.fd)


class _Passthrough:
    """Select ordinary files and give generated entries priority over them."""

    @classmethod
    def collect(
        cls, directory: Path, entries: Iterable[os.DirEntry[str]]
    ) -> dict[str, dict[str, Any]]:
        """Collect file metadata without opening any file for data access."""
        files: dict[str, dict[str, Any]] = {}
        plain = None
        for entry in entries:
            if not cls._ordinary(entry):
                continue
            if plain is None:
                plain = cls._plain(directory)
            if not plain:
                break
            try:
                status = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if S_ISREG(status.st_mode):
                files[entry.name] = {
                    "type": "source",
                    "path": Path(entry.path),
                    "size": status.st_size,
                    "mtime": status.st_mtime,
                }
        return files

    @classmethod
    def contains_file(cls, listings: list[list[os.DirEntry[str]]]) -> bool:
        """Identify an existing file that makes a source branch visible."""
        return any(
            any(cls._ordinary(entry) for entry in listing)
            and cls._plain(Path(listing[0].path).parent)
            for listing in listings
        )

    @staticmethod
    def include(
        virtual: dict[str, Any] | None, files: dict[str, dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Build one directory without changing a shared run snapshot."""
        if not files:
            return virtual
        node = _DirectoryNode()
        if virtual is not None:
            node["children"] = virtual["children"].copy()
        children = node["children"]
        names: dict[str, str] = {}
        for name, file in sorted(files.items()):
            abbreviated: dict[str, str] = {}
            base = _Paths.safe_component(name, name_map=abbreviated)
            actual = RunPlaces.free_name(base, node)
            children[actual] = file
            if base in abbreviated:
                names[actual] = name
        if names:
            existing = children.get(NAME_MAP, {}).get("data", {})
            children[NAME_MAP] = {"type": "name_map", "data": existing | names}
        FileTimes.stamp_dirs(node)
        return node

    @staticmethod
    def _ordinary(entry: os.DirEntry[str]) -> bool:
        try:
            return not fnmatchcase(
                entry.name, TENSORBOARD_EVENT_GLOB
            ) and entry.is_file(follow_symlinks=False)
        except OSError:
            return False

    @staticmethod
    def _plain(directory: Path) -> bool:
        path = Path("/")
        try:
            for component in directory.absolute().parts[1:]:
                path /= component
                if S_ISLNK(path.lstat().st_mode):
                    return False
        except OSError:
            return False
        return True
