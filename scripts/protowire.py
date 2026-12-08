"""Encode raw protobuf wire bytes and TFRecord frames for crafted event files."""

import io
import struct
import wave
import zlib

from tboardfs.crc32c import masked_crc32c

VARINT, I64, LEN, SGROUP, EGROUP, I32 = range(6)


class Wire:
    """Protobuf encoders that can also write encodings a protobuf library never writes."""

    @staticmethod
    def varint(value: int) -> bytes:
        """Encode a varint; a negative value takes ten bytes, as in protobuf."""
        value = value % (1 << 64) if value < 0 else value
        out = bytearray()
        while value >= 0x80:
            out.append(value & 0x7F | 0x80)
            value >>= 7
        out.append(value)
        return bytes(out)

    @staticmethod
    def key(number: int, wire: int) -> bytes:
        """Encode a field key from its number and wire type."""
        return Wire.varint(number << 3 | wire)

    @staticmethod
    def uint(number: int, value: int) -> bytes:
        """Encode a varint field."""
        return Wire.key(number, VARINT) + Wire.varint(value)

    @staticmethod
    def blob(number: int, data: bytes | str) -> bytes:
        """Encode a length-delimited field; text is UTF-8."""
        data = data.encode() if isinstance(data, str) else data
        return Wire.key(number, LEN) + Wire.varint(len(data)) + data

    @staticmethod
    def f64(number: int, value: float) -> bytes:
        """Encode a little-endian double field."""
        return Wire.key(number, I64) + struct.pack("<d", value)

    @staticmethod
    def f32(number: int, value: float) -> bytes:
        """Encode a little-endian float field."""
        return Wire.key(number, I32) + struct.pack("<f", value)

    @staticmethod
    def packed(number: int, form: str, values: list[float] | list[int]) -> bytes:
        """Encode a packed repeated field with a struct format, or ``varint``."""
        if form == "varint":
            return Wire.blob(number, b"".join(Wire.varint(int(v)) for v in values))
        return Wire.blob(number, struct.pack(f"<{len(values)}{form}", *values))

    @staticmethod
    def event(*parts: bytes, step: int = 1, wall_time: float = 2.0) -> bytes:
        """Encode an Event with a wall time, a step and the given fields."""
        return Wire.f64(1, wall_time) + Wire.uint(2, step) + b"".join(parts)

    @staticmethod
    def summary(*values: bytes) -> bytes:
        """Encode the Event summary field with the given values."""
        return Wire.blob(5, b"".join(Wire.blob(1, v) for v in values))

    @staticmethod
    def value(tag: bytes | str, *parts: bytes) -> bytes:
        """Encode a Summary.Value with a tag and the given fields."""
        return Wire.blob(1, tag) + b"".join(parts)

    @staticmethod
    def metadata(plugin: bytes | str, *parts: bytes, content: bytes = b"") -> bytes:
        """Encode SummaryMetadata with plugin data and the given fields."""
        plugin_data = Wire.blob(1, plugin) + Wire.blob(2, content)
        return Wire.blob(9, Wire.blob(1, plugin_data) + b"".join(parts))

    @staticmethod
    def shape(*dims: int) -> bytes:
        """Encode a TensorShapeProto field with the given dimension sizes."""
        return Wire.blob(2, b"".join(Wire.blob(2, Wire.uint(1, d)) for d in dims))

    @staticmethod
    def tensor(dtype: int, dims: tuple[int, ...], *parts: bytes) -> bytes:
        """Encode the Summary.Value tensor field with a dtype, a shape and contents."""
        return Wire.blob(8, Wire.uint(1, dtype) + Wire.shape(*dims) + b"".join(parts))

    @staticmethod
    def strings(*items: bytes | str) -> bytes:
        """Encode TensorProto string values."""
        return b"".join(Wire.blob(8, item) for item in items)

    @staticmethod
    def scalar(tag: str, number: float, *, step: int = 1) -> bytes:
        """Encode an Event with one legacy simple value."""
        return Wire.event(Wire.summary(Wire.value(tag, Wire.f32(2, number))), step=step)

    @staticmethod
    def frame(payload: bytes) -> bytes:
        """Frame one TFRecord with masked CRC32C checksums."""
        length = struct.pack("<Q", len(payload))
        return (
            length
            + struct.pack("<I", masked_crc32c(length))
            + payload
            + struct.pack("<I", masked_crc32c(payload))
        )

    @staticmethod
    def header() -> bytes:
        """Encode the file version Event that starts an event file."""
        return Wire.f64(1, 1.0) + Wire.blob(3, "brain.Event:2")

    @staticmethod
    def event_file(records: list[bytes]) -> bytes:
        """Frame a header, an anchor scalar at step 0, and the records."""
        anchor = Wire.scalar("anchor", 1.25, step=0)
        return b"".join(Wire.frame(r) for r in (Wire.header(), anchor, *records))

    @staticmethod
    def png() -> bytes:
        """Encode a valid one-pixel PNG image."""
        header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
        pixels = zlib.compress(b"\x00\xff\x00\x00")
        chunks = ((b"IHDR", header), (b"IDAT", pixels), (b"IEND", b""))
        return b"\x89PNG\r\n\x1a\n" + b"".join(
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
            for kind, data in chunks
        )

    @staticmethod
    def wav() -> bytes:
        """Encode a valid mono 16-bit WAV clip of four frames."""
        stream = io.BytesIO()
        with wave.open(stream, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(8000)
            writer.writeframes(b"\x00\x01" * 4)
        return stream.getvalue()
