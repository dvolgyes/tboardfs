#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["tboardfs"]
#
# [tool.uv.sources]
# tboardfs = { path = ".." }
# ///
"""Generate the Rust Event and RunMetadata descriptor sets from the vendored protobufs."""

import sys
from pathlib import Path

from google.protobuf.descriptor import FileDescriptor
from google.protobuf.descriptor_pb2 import FileDescriptorSet

from tboardfs.proto._messages import EVENT, RUN_METADATA


def descriptor_bytes(root: FileDescriptor) -> bytes:
    """Collect the file's transitive dependencies in dependency order."""
    result = FileDescriptorSet()
    seen: set[str] = set()

    def add(file: FileDescriptor) -> None:
        """Append dependencies before the file that imports them."""
        if file.name not in seen:
            seen.add(file.name)
            for dependency in file.dependencies:
                add(dependency)
            file.CopyToProto(result.file.add())

    add(root)
    return bytes(result.SerializeToString(deterministic=True))


if __name__ == "__main__":
    output = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parents[1] / "rust/src"
    )
    for name, message in (("event", EVENT), ("run_metadata", RUN_METADATA)):
        path = output / f"{name}_descriptor.bin"
        path.write_bytes(descriptor_bytes(message.DESCRIPTOR.file))
