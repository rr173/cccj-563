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
from .capture import (
    BlockInterpretation,
    BlockRejectedError,
    CaptureError,
    CaptureSession,
    InterpretationGroup,
    InterpretedField,
    NoCompatiblePrefixesError,
    PrefixDecodeError,
    UnknownBlockError,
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
    "BlockInterpretation",
    "BlockRecord",
    "BlockRejectedError",
    "CaptureError",
    "CaptureSession",
    "Decoder",
    "Encoder",
    "HPACKDecodingError",
    "HPACKError",
    "HeaderArchive",
    "HeaderArchiveSnapshot",
    "HeaderTuple",
    "InterpretationGroup",
    "InterpretedField",
    "InvalidTableIndex",
    "InvalidTableIndexError",
    "InvalidTableSizeError",
    "Marker",
    "MarkerConflictError",
    "MarkerExistsError",
    "MarkerNotFoundError",
    "NeverIndexedHeaderTuple",
    "NoCompatiblePrefixesError",
    "OversizedHeaderListError",
    "PrefixDecodeError",
    "SnapshotOutOfRangeError",
    "StreamingHeaderError",
    "StreamingHeaderExporter",
    "SupplementBlock",
    "SupplementConflictError",
    "SupplementDecodeError",
    "SupplementPreview",
    "UnknownBlockError",
]

__version__ = "4.3.0+dev"
