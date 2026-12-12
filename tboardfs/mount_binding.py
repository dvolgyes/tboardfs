"""Encode TensorBoardFS stat attributes for the mfusepy mount."""

import ctypes
from collections.abc import Callable
from functools import lru_cache

import mfusepy

from tboardfs.file_attributes import _FileAttributes
from tboardfs.mounted import MountedTensorBoardFS


class MountBinding(mfusepy.FUSE):  # type: ignore[misc]
    """Encode stat results and start indexing after FUSE initialization."""

    operations: MountedTensorBoardFS
    _stat_cache: Callable[[_FileAttributes, bool], ctypes.Structure]

    def __init__(
        self,
        operations: MountedTensorBoardFS,
        mountpoint: str,
        *args: object,
        **kwargs: object,
    ) -> None:
        self._stat_cache = lru_cache(maxsize=256)(self._encode_stat)
        super().__init__(operations, mountpoint, *args, **kwargs)  # ty: ignore[invalid-argument-type]

    def _init(
        self,
        conn: mfusepy.FuseConnInfoPointer | None,
        config: mfusepy.FuseConfigPointer | None,
    ) -> None:
        super()._init(conn, config)
        self.operations._start_index_warmup()

    @staticmethod
    def _encode_stat(attrs: _FileAttributes, use_ns: bool) -> ctypes.Structure:
        st: ctypes.Structure = mfusepy.c_stat()
        mfusepy.set_st_attrs(st, attrs.as_dict(), use_ns=use_ns)
        return st

    def _resolve_stat(
        self, path: bytes | None, fip: mfusepy.fuse_fi_p | None
    ) -> ctypes.Structure:
        decoded = None if path is None else path.decode(self.encoding, self.errors)
        handles = (fip.contents.fh,) if fip else ()
        return self._stat_cache(
            self.operations._attributes(decoded, handles), self.use_ns
        )

    def fgetattr(
        self, path: bytes | None, buf: mfusepy.c_stat_p, fip: mfusepy.fuse_fi_p | None
    ) -> int:
        """Resolve and encode fresh attributes, leaving a zeroed buffer on error."""
        try:
            st = self._resolve_stat(path, fip)
        except BaseException:
            buf[0] = mfusepy.c_stat()
            raise
        buf[0] = st
        return 0
