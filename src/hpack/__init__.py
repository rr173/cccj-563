"""
HTTP/2 header encoding for Python.
"""

from __future__ import annotations

from .archive import (
    DIGEST_ALGORITHM,
    ArchiveClosedError,
    ArchiveCorruptedError,
    ArchiveDecodeError,
    ArchiveError,
    ArchiveLockedError,
    BlockRecord,
    HeaderArchive,
    HeaderArchiveSnapshot,
    Marker,
    MarkerConflictError,
    MarkerExistsError,
    MarkerNotFoundError,
    SnapshotOutOfRangeError,
    SupplementBlock,
    SupplementConflictError,
    SupplementDecodeError,
    SupplementPreview,
)
from .exceptions import HPACKDecodingError, HPACKError, InvalidTableIndex, InvalidTableIndexError, InvalidTableSizeError, OversizedHeaderListError
from .hpack import Decoder, Encoder
from .stream import StreamingHeaderError, StreamingHeaderExporter
from .struct import HeaderTuple, NeverIndexedHeaderTuple

__all__ = [
    "DIGEST_ALGORITHM",
    "ArchiveClosedError",
    "ArchiveCorruptedError",
    "ArchiveDecodeError",
    "ArchiveError",
    "ArchiveLockedError",
    "BlockRecord",
    "Decoder",
    "Encoder",
    "HPACKDecodingError",
    "HPACKError",
    "HeaderArchive",
    "HeaderArchiveSnapshot",
    "HeaderTuple",
    "InvalidTableIndex",
    "InvalidTableIndexError",
    "InvalidTableSizeError",
    "Marker",
    "MarkerConflictError",
    "MarkerExistsError",
    "MarkerNotFoundError",
    "NeverIndexedHeaderTuple",
    "OversizedHeaderListError",
    "SnapshotOutOfRangeError",
    "StreamingHeaderError",
    "StreamingHeaderExporter",
    "SupplementBlock",
    "SupplementConflictError",
    "SupplementDecodeError",
    "SupplementPreview",
]

__version__ = "4.3.0+dev"
