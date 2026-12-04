"""Corrupt data that stopped the scan of an event file."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Damage:
    """Corrupt data that stopped the scan of an event file.

    :ivar offset: first corrupt byte; every byte before it was indexed
    :ivar reason: what was wrong with the data at that offset
    """

    offset: int
    reason: str
