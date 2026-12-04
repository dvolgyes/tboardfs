"""Framing failure raised by the TFRecord reader."""


class TFRecordError(ValueError):
    """A TFRecord cannot be framed.

    Attributes:
        corrupt: True for a checksum mismatch or excessive frame size;
            false when the last record is only incomplete.
        reason: what is wrong, without the file or offset; WARNING.txt shows it
    """

    corrupt: bool
    reason: str

    def __init__(self, message: str, *, corrupt: bool, reason: str = "") -> None:
        super().__init__(message)
        self.corrupt = corrupt
        self.reason = reason or message
