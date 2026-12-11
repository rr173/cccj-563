"""
Persistent, single-connection HPACK header block archives.

An :class:`HeaderArchive` stores the compressed header blocks of one HTTP/2
connection as a durable, append-only sequence keyed by monotonically increasing
sequence numbers.  Every successfully appended block is decoded with a
:class:`~hpack.Decoder` whose HPACK dynamic table state is persisted alongside
the decoded header fields, so the archive can be closed and reopened (even in a
new process) and decoding continues with the same connection compression
context.

Tail corrections
----------------
A confirmed tail can be replaced by a reviewed supplement without losing the
original history:

* :meth:`HeaderArchive.create_marker` pins a named point at the then confirmed
  tail, including a full copy of the HPACK dynamic-table state at that point.
* :meth:`HeaderArchive.preview_supplement` decodes an ordered sequence of
  alternative HPACK blocks as if they had arrived right after the marker,
  reporting the connection sequence numbers, decoded headers and raw-byte
  digests they would have.  Previewing never changes the committed history and a
  supplement that fails to decode is rejected without poisoning the archive.
* :meth:`HeaderArchive.adopt_supplement` atomically replaces the whole tail
  after the marker with a fully previewed supplement.  The old tail is kept on
  disk until every snapshot that still reads it (and every marker that still
  references it) is gone, so :meth:`~HeaderArchive.compact` can reclaim it only
  once it is unreachable.

Every visible version of the archive is a chain of *generations*: each adoption
starts a new generation that shares the unchanged prefix with its parent.  The
on-disk representation is a SQLite database in WAL mode.  Appends, adoptions and
compactions are single atomic transactions: a process killed while one is being
published leaves either the complete old version or the complete new version,
never a partial one.  Readers use :class:`HeaderArchiveSnapshot` objects whose
view is fixed at a confirmed prefix and remains queryable while concurrent
writers append, adopt or compact.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sqlite3
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .exceptions import HPACKError
from .hpack import DEFAULT_MAX_HEADER_LIST_SIZE, Decoder
from .struct import HeaderTuple, NeverIndexedHeaderTuple

if TYPE_CHECKING:
    from collections.abc import Iterable  # pragma: no cover

try:  # pragma: no cover - platform dependent import
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

__all__ = [
    "DIGEST_ALGORITHM",
    "ArchiveClosedError",
    "ArchiveCorruptedError",
    "ArchiveDecodeError",
    "ArchiveError",
    "ArchiveLockedError",
    "BlockRecord",
    "HeaderArchive",
    "HeaderArchiveSnapshot",
    "Marker",
    "MarkerConflictError",
    "MarkerExistsError",
    "MarkerNotFoundError",
    "SnapshotOutOfRangeError",
    "SupplementBlock",
    "SupplementConflictError",
    "SupplementDecodeError",
    "SupplementPreview",
]

#: Hash algorithm used for the per-block raw-byte digests.
DIGEST_ALGORITHM = "sha256"

# Bump when the on-disk schema changes in an incompatible way.
_SCHEMA_VERSION = 2

# How often a dynamic-table checkpoint is written (one transaction either way).
_DEFAULT_CHECKPOINT_EVERY = 64

# Seconds to wait on SQLite locks before giving up.
_DEFAULT_BUSY_TIMEOUT = 30.0

# Cap the SQLite page cache (negative number = KiB) to keep RSS bounded.
_CACHE_SIZE_KIB = -4096

# Stale pins belonging to crashed processes become reapable after this age.
_PIN_STALE_SECONDS = 3600

_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS meta (
        key   TEXT PRIMARY KEY,
        value BLOB NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS generations (
        gen_id     INTEGER PRIMARY KEY,
        parent_gen INTEGER,
        base_seq   INTEGER NOT NULL,
        end_seq    INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS blocks (
        gen_id    INTEGER NOT NULL,
        seq       INTEGER NOT NULL,
        n_headers INTEGER NOT NULL,
        raw_len   INTEGER NOT NULL,
        digest    BLOB NOT NULL,
        raw       BLOB,
        PRIMARY KEY (gen_id, seq)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS headers (
        gen_id        INTEGER NOT NULL,
        block_seq     INTEGER NOT NULL,
        ordinal       INTEGER NOT NULL,
        name          BLOB NOT NULL,
        value         BLOB NOT NULL,
        never_indexed INTEGER NOT NULL,
        PRIMARY KEY (gen_id, block_seq, ordinal)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS checkpoint (
        gen_id    INTEGER PRIMARY KEY,
        seq       INTEGER NOT NULL,
        maxsize   INTEGER NOT NULL,
        resized   INTEGER NOT NULL,
        entries   BLOB NOT NULL,
        max_header_list_size INTEGER NOT NULL,
        max_allowed_table_size INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS markers (
        name       TEXT PRIMARY KEY,
        seq        INTEGER NOT NULL,
        gen_id     INTEGER NOT NULL,
        maxsize    INTEGER NOT NULL,
        resized    INTEGER NOT NULL,
        entries    BLOB NOT NULL,
        max_header_list_size INTEGER NOT NULL,
        max_allowed_table_size INTEGER NOT NULL,
        invalidated INTEGER NOT NULL DEFAULT 0,
        created    REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS pins (
        pin_id    INTEGER PRIMARY KEY AUTOINCREMENT,
        gen_id    INTEGER NOT NULL,
        pin_start INTEGER,
        created   REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS failure (
        id           INTEGER PRIMARY KEY CHECK (id = 1),
        failed_seq   INTEGER NOT NULL,
        error_type   TEXT NOT NULL,
        error_message TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_headers_block ON headers(gen_id, block_seq, ordinal)",
)


class ArchiveError(HPACKError):
    """Base class for all header archive errors."""


class ArchiveClosedError(ArchiveError):
    """An operation was attempted on a closed archive or snapshot."""


class ArchiveLockedError(ArchiveError):
    """The archive could not be locked by another writer within the timeout."""


class ArchiveDecodeError(ArchiveError):
    """
    A compressed header block could not be decoded.

    The connection's HPACK context is no longer usable, so every block after
    :attr:`failed_seq` must be treated as part of the same failed connection
    rather than decoded independently.  The failure is persisted; reopening
    the archive keeps reporting it and refuses further appends.
    """

    def __init__(self, failed_seq: int, cause: BaseException) -> None:
        self.failed_seq = failed_seq
        self.cause = cause
        super().__init__(
            f"header block {failed_seq} failed to decode: {type(cause).__name__}: {cause}",
        )


class ArchiveCorruptedError(ArchiveError):
    """The persisted archive is internally inconsistent or unreadable."""


class SnapshotOutOfRangeError(ArchiveError):
    """A query referenced sequence numbers outside of the snapshot's prefix."""


class MarkerExistsError(ArchiveError):
    """A marker with the requested name already exists."""


class MarkerNotFoundError(ArchiveError):
    """No marker with the requested name exists in the archive."""


class MarkerConflictError(ArchiveError):
    """
    The marker's prefix has been rewritten by another correction.

    The dynamic-table state captured by the marker no longer corresponds to any
    prefix of the currently visible archive version, so the marker cannot be
    used to preview or adopt a supplement.
    """


class SupplementDecodeError(ArchiveError):
    """
    A supplement block could not be decoded against the marker's HPACK state.

    :attr:`failed_seq` is the connection sequence number the first failing
    block would have occupied (``marker.seq + 1`` for the first supplement
    block).  A failed preview changes nothing: the archive stays readable and
    writable and the supplement cannot be adopted.
    """

    def __init__(self, marker_name: str, failed_seq: int, cause: BaseException) -> None:
        self.marker_name = marker_name
        self.failed_seq = failed_seq
        self.cause = cause
        super().__init__(
            f"supplement for marker {marker_name!r} fails at block {failed_seq}: {type(cause).__name__}: {cause}",
        )


class SupplementConflictError(ArchiveError):
    """
    An adoption was attempted against a stale or altered preview.

    This is raised when the archive was appended to or corrected after the
    preview was produced (even if the current tail sequence number happens to be
    unchanged), when the blocks offered for adoption differ from the previewed
    bytes, or when the referenced marker no longer matches the visible prefix.
    """


@dataclass(frozen=True)
class BlockRecord:
    """
    Summary of one archived compressed header block.

    :param seq: Monotonic sequence number, starting at 1.
    :param n_headers: Number of decoded header fields in the block.
    :param raw_len: Length in bytes of the original compressed block.
    :param digest: ``sha256`` digest of the original compressed bytes.
    :param has_raw: Whether the compressed bytes themselves are still stored.
        They may have been reclaimed by compaction, in which case only the
        digest remains.
    """

    seq: int
    n_headers: int
    raw_len: int
    digest: bytes
    has_raw: bool


@dataclass(frozen=True)
class Marker:
    """
    A named, confirmed point that a tail correction can be attached to.

    :param name: Unique marker name.
    :param seq: Confirmed sequence number at creation time; supplement blocks
        start at ``seq + 1``.
    :param gen_id: Generation whose segment contains the marked prefix.
    """

    name: str
    seq: int
    gen_id: int


@dataclass(frozen=True)
class SupplementBlock:
    """
    One block of a previewed supplement.

    :param seq: The connection sequence number the block would occupy.
    :param headers: The headers the block decodes to against the marker state.
    :param digest: ``sha256`` digest of the offered compressed bytes.
    :param raw_len: Length in bytes of the offered compressed block.
    """

    seq: int
    headers: tuple[HeaderTuple, ...]
    digest: bytes
    raw_len: int


@dataclass(frozen=True)
class SupplementPreview:
    """
    The result of previewing a supplement against a marker.

    The preview is the only ticket :meth:`HeaderArchive.adopt_supplement`
    accepts: its :attr:`base_revision` identifies the exact archive version
    that was reviewed, so any later append or adoption makes the preview stale.

    :param marker_name: Name of the marker the supplement attaches to.
    :param marker_seq: Sequence number of that marker.
    :param base_revision: Archive revision the preview was produced against.
    :param base_gen_id: Head generation at preview time.
    :param base_end_seq: Confirmed tail sequence at preview time.
    :param blocks: Decoded preview blocks, in order.
    """

    marker_name: str
    marker_seq: int
    base_revision: int
    base_gen_id: int
    base_end_seq: int
    blocks: tuple[SupplementBlock, ...]


def _encode_entries(entries: Iterable[tuple[bytes, bytes]]) -> bytes:
    """Serialize dynamic-table entries (newest first) into a length-prefixed blob."""
    parts: list[bytes] = []
    for name, value in entries:
        parts.append(len(name).to_bytes(4, "big"))
        parts.append(name)
        parts.append(len(value).to_bytes(4, "big"))
        parts.append(value)
    return b"".join(parts)


def _decode_entries(blob: bytes) -> tuple[tuple[bytes, bytes], ...]:
    """Parse a blob produced by :func:`_encode_entries`."""
    entries: list[tuple[bytes, bytes]] = []
    view = memoryview(blob)
    offset = 0
    total = len(blob)
    while offset < total:
        if offset + 4 > total:
            msg = "truncated checkpoint entry length"
            raise ArchiveCorruptedError(msg)
        name_len = int.from_bytes(view[offset : offset + 4], "big")
        offset += 4
        if offset + name_len + 4 > total:
            msg = "truncated checkpoint entry name"
            raise ArchiveCorruptedError(msg)
        name = bytes(view[offset : offset + name_len])
        offset += name_len
        value_len = int.from_bytes(view[offset : offset + 4], "big")
        offset += 4
        if offset + value_len > total:
            msg = "truncated checkpoint entry value"
            raise ArchiveCorruptedError(msg)
        value = bytes(view[offset : offset + value_len])
        offset += value_len
        entries.append((name, value))
    if offset != total:  # pragma: no cover - defensive; length prefixes always align
        msg = "corrupt checkpoint entries blob"
        raise ArchiveCorruptedError(msg)
    return tuple(entries)


def _snapshot_decoder(decoder: Decoder) -> tuple[int, int, bytes]:
    """Capture the dynamic-table state of a decoder for persistence."""
    maxsize, resized, entries = decoder.header_table.dynamic_state()
    return maxsize, int(resized), _encode_entries(entries)


def _restore_decoder(
    maxsize: int,
    resized: bool,
    entries: bytes,
    max_header_list_size: int,
    max_allowed_table_size: int,
) -> Decoder:
    """Build a decoder whose dynamic table matches a captured checkpoint."""
    decoder = Decoder(max_header_list_size=max_header_list_size)
    decoder.header_table.restore_dynamic_state(maxsize, resized, _decode_entries(entries))
    decoder.max_allowed_table_size = max_allowed_table_size
    if decoder.header_table.maxsize > decoder.max_allowed_table_size:
        msg = "persisted table size exceeds persisted max allowed table size"
        raise ArchiveCorruptedError(msg)
    return decoder


def _resolve_chain_head(
    conn: sqlite3.Connection,
    rows: list[sqlite3.Row],
    by_id: dict[int, sqlite3.Row],
) -> sqlite3.Row:
    """Find the canonical head generation from metadata or the unique root."""
    head_row = conn.execute("SELECT value FROM meta WHERE key = 'current_gen'").fetchone()
    if head_row is None:  # pragma: no cover - writers always initialize current_gen
        parent_ids = {int(r["parent_gen"]) for r in rows if r["parent_gen"] is not None}
        heads = [r for r in rows if int(r["gen_id"]) not in parent_ids]
        if len(heads) != 1:
            msg = "generation history must have exactly one current head"
            raise ArchiveCorruptedError(msg)
        return heads[0]
    current = by_id.get(int(head_row["value"]))
    if current is None:
        msg = "current generation marker points at a missing generation"
        raise ArchiveCorruptedError(msg)
    return current


def _walk_to_root(
    head: sqlite3.Row,
    by_id: dict[int, sqlite3.Row],
) -> list[sqlite3.Row]:
    """Walk parent links from the head, detecting cycles and missing parents."""
    chain: list[sqlite3.Row] = []
    seen: set[int] = set()
    node: sqlite3.Row | None = head
    while node is not None:  # pragma: no branch - the loop always terminates via the root break
        gen_id = int(node["gen_id"])
        if gen_id in seen:
            msg = "cycle detected in generation history"
            raise ArchiveCorruptedError(msg)
        seen.add(gen_id)
        chain.append(node)
        parent = node["parent_gen"]
        if parent is None:
            break
        node = by_id.get(int(parent))
        if node is None:
            msg = "generation history references a missing parent generation"
            raise ArchiveCorruptedError(msg)
    chain.reverse()
    return chain


def _validate_chain_segments(chain: list[sqlite3.Row]) -> None:
    """Check that every child branches from a point inside its parent."""
    previous: sqlite3.Row | None = None
    for row in chain:
        base_seq = int(row["base_seq"])
        end_seq = int(row["end_seq"])
        if end_seq < base_seq:
            msg = "generation segments are not contiguous"
            raise ArchiveCorruptedError(msg)
        # A child generation branches out of its parent at base_seq; the
        # branch point must lie inside the parent's stored range.  Block
        # ranges past the branch point are shadowed and not visible.
        # Superseded branches are not part of this chain and are excluded from
        # the check entirely (garbage collection reaps them).
        if previous is not None and not int(previous["base_seq"]) <= base_seq <= int(previous["end_seq"]):
            msg = "generation segments are not contiguous"
            raise ArchiveCorruptedError(msg)
        previous = row


def _load_generation_chain(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """
    Return the visible generation chain ordered from the root to the head.

    The canonical head is the ``current_gen`` metadata entry; generations not
    reachable from it are superseded branches that garbage collection has not
    reclaimed yet and are simply ignored here.  The chain is validated for
    parent integrity, cycle freedom and contiguous segment coverage; any
    inconsistency raises :class:`ArchiveCorruptedError`.
    """
    rows = conn.execute(
        "SELECT gen_id, parent_gen, base_seq, end_seq FROM generations",
    ).fetchall()
    if not rows:
        msg = "archive is missing its generation history"
        raise ArchiveCorruptedError(msg)
    by_id = {int(r["gen_id"]): r for r in rows}
    head = _resolve_chain_head(conn, rows, by_id)
    chain = _walk_to_root(head, by_id)
    _validate_chain_segments(chain)
    return chain


def _visible_end(chain: Sequence[sqlite3.Row], index: int) -> int:
    """Sequence up to which a chain segment contributes visible blocks."""
    if index + 1 < len(chain):
        return int(chain[index + 1]["base_seq"])
    return int(chain[index]["end_seq"])


def _segments_for_prefix(
    chain: Sequence[sqlite3.Row],
    prefix: int,
) -> list[tuple[int, int, int]]:
    """Clip a generation chain to a fixed prefix as ``(gen_id, lo_seq, hi_seq)``."""
    segments: list[tuple[int, int, int]] = []
    for index, row in enumerate(chain):
        lo = int(row["base_seq"]) + 1
        hi = min(_visible_end(chain, index), prefix)
        if lo <= hi:
            segments.append((int(row["gen_id"]), lo, hi))
    return segments


# Serializes writers inside one process; cross-process serialization uses flock.
_path_locks: dict[str, threading.RLock] = {}
_path_locks_guard = threading.Lock()


def _process_lock_for(path: str) -> threading.RLock:
    with _path_locks_guard:
        lock = _path_locks.get(path)
        if lock is None:
            lock = threading.RLock()
            _path_locks[path] = lock
        return lock


class _FileLock:
    """A blocking, whole-file advisory lock (flock) for writer serialization."""

    def __init__(self, path: str, timeout: float) -> None:
        self._path = path
        self._timeout = timeout
        self._fd: int | None = None

    def __enter__(self) -> _FileLock:
        if fcntl is None:  # pragma: no cover - non-POSIX platforms
            msg = "cross-process archive locking requires POSIX flock support"
            raise ArchiveError(msg)
        fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o600)
        deadline = time.monotonic() + self._timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    os.close(fd)
                    msg = f"could not acquire archive lock within {self._timeout}s: {self._path}"
                    raise ArchiveLockedError(msg) from None
                time.sleep(0.02)
            else:
                self._fd = fd
                return self

    def __exit__(self, *exc: object) -> None:
        if self._fd is not None and fcntl is not None:  # pragma: no branch - defensive against double-exit
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None


class HeaderArchiveSnapshot:
    """
    A read-only view of an archive fixed at a confirmed sequence prefix.

    Instances are normally created with :meth:`HeaderArchive.snapshot`; the
    class can also be instantiated directly against an archive path, which is
    useful for pure-reader processes that never take the writer lock.

    The snapshot resolves its view through the archive's current generation
    chain, so corrected tails are visible to snapshots opened after an adoption
    while older snapshots keep reading the version they were opened on.  The
    database connection opens a deferred transaction, so data committed by later
    appends, adoptions or compactions does not change any answer this snapshot
    gives.  A snapshot is usable as a context manager and must be
    :meth:`close`-d when no longer needed; closing also releases the optional
    retention pin and the generation pin that keeps its version reachable.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        prefix: int | None = None,
        *,
        pin_start: int | None = None,
    ) -> None:
        self._path = os.fspath(path)
        uri = Path(self._path).resolve().as_uri() + "?mode=ro"
        self._conn = sqlite3.connect(
            uri,
            uri=True,
            timeout=_DEFAULT_BUSY_TIMEOUT,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._closed = False
        self._pin_id: int | None = None
        try:
            self._check_schema()
            confirmed = self._confirmed_prefix()
            self._prefix = self._resolve_prefix(prefix, confirmed)
            chain = _load_generation_chain(self._conn)
            self._head_gen_id = int(chain[-1]["gen_id"])
            self._segments = _segments_for_prefix(chain, self._prefix)
            self._validate_pin_start(pin_start)
            self._insert_pin(pin_start)
            # Fix the view.  The first read opens a deferred transaction that
            # stays open until close(), giving snapshot isolation in WAL mode.
            self._conn.execute("SELECT 1").fetchall()
        except BaseException:
            self._close_resources()
            raise

    def _validate_pin_start(self, pin_start: int | None) -> None:
        if pin_start is not None and (pin_start < 1 or pin_start > self._prefix):
            msg = f"pin_start {pin_start} must be within 1..{self._prefix}"
            raise SnapshotOutOfRangeError(msg)

    @staticmethod
    def _resolve_prefix(prefix: int | None, confirmed: int) -> int:
        if prefix is None:
            return confirmed
        if prefix < 0 or prefix > confirmed:
            msg = f"snapshot prefix {prefix} is outside the confirmed prefix {confirmed}"
            raise SnapshotOutOfRangeError(msg)
        return prefix

    def _insert_pin(self, pin_start: int | None) -> None:
        # A read-only connection cannot register the pin; use a short lived
        # read-write connection (WAL allows this concurrently).  The pin both
        # records the optional pruning boundary and keeps this snapshot's
        # generation reachable for garbage collection.
        with sqlite3.connect(self._path, timeout=_DEFAULT_BUSY_TIMEOUT) as pin_conn:
            cursor = pin_conn.execute(
                "INSERT INTO pins (gen_id, pin_start, created) VALUES (?, ?, ?)",
                (self._head_gen_id, pin_start, time.time()),
            )
            pin_id = cursor.lastrowid
            pin_conn.commit()
        if pin_id is None:  # pragma: no cover - AUTOINCREMENT always yields an id
            msg = "failed to register retention pin"
            raise ArchiveError(msg)
        self._pin_id = pin_id

    # -- lifecycle ---------------------------------------------------------

    def __enter__(self) -> HeaderArchiveSnapshot:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the snapshot's connection and retention pin."""
        if self._closed:
            return
        self._close_resources()
        self._closed = True

    def _close_resources(self) -> None:
        if self._pin_id is not None:
            with (
                contextlib.suppress(sqlite3.Error),
                sqlite3.connect(
                    self._path,
                    timeout=_DEFAULT_BUSY_TIMEOUT,
                ) as pin_conn,
            ):
                pin_conn.execute("DELETE FROM pins WHERE pin_id = ?", (self._pin_id,))
                pin_conn.commit()
            # The pin will age out and be reaped by the next compaction if the
            # deletion failed.
            self._pin_id = None
        with contextlib.suppress(sqlite3.Error):
            self._conn.rollback()
            self._conn.close()

    # -- introspection -----------------------------------------------------

    @property
    def closed(self) -> bool:
        """Whether this snapshot has been closed."""
        return self._closed

    @property
    def prefix(self) -> int:
        """The confirmed sequence number this snapshot is fixed at."""
        return self._prefix

    def __len__(self) -> int:
        return self._prefix

    # -- queries -----------------------------------------------------------

    def block(self, seq: int) -> BlockRecord:
        """Return the :class:`BlockRecord` for a single sequence number."""
        self._require_open()
        gen_id = self._gen_for_seq(seq)
        row = self._conn.execute(
            "SELECT seq, n_headers, raw_len, digest, raw FROM blocks WHERE gen_id = ? AND seq = ?",
            (gen_id, seq),
        ).fetchone()
        if row is None:  # pragma: no cover - segment membership guarantees the row exists
            msg = f"block {seq} is not part of snapshot prefix {self._prefix}"
            raise SnapshotOutOfRangeError(msg)
        return BlockRecord(row["seq"], row["n_headers"], row["raw_len"], row["digest"], row["raw"] is not None)

    def digest(self, seq: int) -> bytes:
        """Return the raw-byte digest of a single block."""
        self._require_open()
        gen_id = self._gen_for_seq(seq)
        row = self._conn.execute(
            "SELECT digest FROM blocks WHERE gen_id = ? AND seq = ?",
            (gen_id, seq),
        ).fetchone()
        if row is None:  # pragma: no cover - segment membership guarantees the row exists
            msg = f"block {seq} is not part of snapshot prefix {self._prefix}"
            raise SnapshotOutOfRangeError(msg)
        return bytes(row["digest"])

    def range_blocks(self, start: int | None = None, end: int | None = None) -> list[BlockRecord]:
        """
        Return block summaries for the inclusive range ``start..end``.

        Defaults to the whole snapshot prefix.  Both bounds must lie inside
        the fixed prefix (1..:attr:`prefix`); out-of-range queries raise
        :class:`SnapshotOutOfRangeError`.
        """
        self._require_open()
        start, end = self._normalize_range(start, end)
        rows: list[sqlite3.Row] = []
        for gen_id, seg_start, seg_end in self._segment_ranges(start, end):
            rows.extend(
                self._conn.execute(
                    "SELECT seq, n_headers, raw_len, digest, raw FROM blocks WHERE gen_id = ? AND seq BETWEEN ? AND ? ORDER BY seq",
                    (gen_id, seg_start, seg_end),
                ).fetchall(),
            )
        return [BlockRecord(r["seq"], r["n_headers"], r["raw_len"], r["digest"], r["raw"] is not None) for r in rows]

    def range_headers(
        self,
        start: int | None = None,
        end: int | None = None,
        *,
        text: bool = False,
    ) -> dict[int, list[HeaderTuple]]:
        """
        Return decoded header fields keyed by block sequence number.

        Only blocks inside the inclusive range and the fixed prefix are
        returned.  Header fields are returned as raw byte-string
        :class:`~hpack.HeaderTuple` / :class:`~hpack.NeverIndexedHeaderTuple`
        objects unless ``text=True``, in which case they are UTF-8 decoded.
        """
        self._require_open()
        start, end = self._normalize_range(start, end)
        rows: list[sqlite3.Row] = []
        for gen_id, seg_start, seg_end in self._segment_ranges(start, end):
            rows.extend(
                self._conn.execute(
                    "SELECT block_seq, ordinal, name, value, never_indexed FROM headers "
                    "WHERE gen_id = ? AND block_seq BETWEEN ? AND ? "
                    "ORDER BY block_seq, ordinal",
                    (gen_id, seg_start, seg_end),
                ).fetchall(),
            )
        result: dict[int, list[HeaderTuple]] = {}
        for row in rows:
            raw_name: bytes = row["name"]
            raw_value: bytes = row["value"]
            if text:
                name: bytes | str = raw_name.decode("utf-8")
                value: bytes | str = raw_value.decode("utf-8")
            else:
                name = raw_name
                value = raw_value
            cls = NeverIndexedHeaderTuple if row["never_indexed"] else HeaderTuple
            result.setdefault(row["block_seq"], []).append(cls(name, value))
        return result

    def headers(self, seq: int, *, text: bool = False) -> list[HeaderTuple]:
        """Return the decoded header fields of one block."""
        self._require_open()
        if seq < 1 or seq > self._prefix:
            msg = f"block {seq} is not part of snapshot prefix {self._prefix}"
            raise SnapshotOutOfRangeError(msg)
        return self.range_headers(seq, seq, text=text).get(seq, [])

    # -- helpers -----------------------------------------------------------

    def _gen_for_seq(self, seq: int) -> int:
        for gen_id, lo, hi in self._segments:
            if lo <= seq <= hi:
                return gen_id
        msg = f"block {seq} is not part of snapshot prefix {self._prefix}"
        raise SnapshotOutOfRangeError(msg)

    def _segment_ranges(self, start: int, end: int) -> list[tuple[int, int, int]]:
        """Intersect the visible segments with an inclusive seq range."""
        covered: list[tuple[int, int, int]] = []
        for gen_id, lo, hi in self._segments:
            seg_start = max(start, lo)
            seg_end = min(end, hi)
            if seg_start <= seg_end:
                covered.append((gen_id, seg_start, seg_end))
        return covered

    def _normalize_range(self, start: int | None, end: int | None) -> tuple[int, int]:
        if start is None:
            start = 1
        if end is None:
            end = self._prefix
        # A prefix whose blocks were all compacted away (or that never had
        # any) answers every range query with an empty result.
        if self._prefix == 0:
            return 1, 0
        if start < 1:
            msg = f"range start {start} must be >= 1"
            raise SnapshotOutOfRangeError(msg)
        if end < start:
            msg = f"range end {end} precedes start {start}"
            raise SnapshotOutOfRangeError(msg)
        if start > self._prefix or end > self._prefix:
            msg = f"range {start}..{end} exceeds snapshot prefix {self._prefix}"
            raise SnapshotOutOfRangeError(msg)
        return start, end

    def _require_open(self) -> None:
        if self._closed:
            msg = "snapshot is closed"
            raise ArchiveClosedError(msg)

    def _confirmed_prefix(self) -> int:
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'confirmed_prefix'").fetchone()
        if row is None:
            # Older archives without the counter; derive it from block rows.
            row = self._conn.execute("SELECT MAX(seq) AS m FROM blocks").fetchone()  # pragma: no cover - legacy format
            return int(row["m"] or 0)
        return int(row["value"])

    def _check_schema(self) -> None:
        try:
            row = self._conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        except sqlite3.DatabaseError as err:
            msg = "not a readable header archive database"
            raise ArchiveCorruptedError(msg) from err
        if row is None:
            msg = "not a header archive database (missing schema metadata)"
            raise ArchiveCorruptedError(msg)
        try:
            version = int(row["value"])
        except (TypeError, ValueError) as err:
            msg = "invalid schema metadata"
            raise ArchiveCorruptedError(msg) from err
        if version != _SCHEMA_VERSION:  # pragma: no branch - mismatch exercised via test_unsupported_schema_version_rejected
            msg = f"unsupported archive schema version {version}, expected {_SCHEMA_VERSION}"  # pragma: no cover
            raise ArchiveCorruptedError(msg)  # pragma: no cover


class HeaderArchive:
    """
    A persistent archive of one HTTP/2 connection's compressed header blocks.

    Use :meth:`open` to create or reopen an archive at a directory or database
    file path.  Append compressed blocks with :meth:`append_block`; each
    successful append is a confirmed, durable prefix and receives the next
    monotonic sequence number (starting at 1).  Query confirmed data through
    :meth:`snapshot`, whose view is fixed even while writers keep appending.

    Reviewed tail corrections are supported through :meth:`create_marker`,
    :meth:`preview_supplement` and :meth:`adopt_supplement`; see the module
    documentation for the full correction workflow.

    A :class:`HeaderArchive` owns a single writer connection.  Multiple writer
    instances (including in different processes) are serialized by a file
    lock; independent archive paths never interfere with each other.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        max_header_list_size: int = DEFAULT_MAX_HEADER_LIST_SIZE,
        checkpoint_every: int = _DEFAULT_CHECKPOINT_EVERY,
        busy_timeout: float = _DEFAULT_BUSY_TIMEOUT,
        connection_id: bytes | None = None,
    ) -> None:
        if checkpoint_every < 1:
            msg = "checkpoint_every must be >= 1"
            raise ValueError(msg)
        if max_header_list_size < 1:
            msg = "max_header_list_size must be >= 1"
            raise ValueError(msg)

        path = os.fspath(path)
        path_obj = Path(path)
        if path_obj.is_dir():
            db_path = path_obj / "archive.sqlite3"
        else:
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            db_path = path_obj
        self._db_path = str(db_path.resolve())
        self._lock_path = self._db_path + ".lock"
        self._process_lock = _process_lock_for(self._db_path)
        self._busy_timeout = busy_timeout
        self._checkpoint_every = checkpoint_every
        self._default_max_header_list_size = max_header_list_size
        self._connection_id = connection_id
        self._closed = False
        self._failed: tuple[int, str, str] | None = None
        self._conn: sqlite3.Connection | None = None
        self._decoder: Decoder | None = None
        self._confirmed = 0
        self._gen_id = 1
        self._revision = 0
        self._blocks_since_checkpoint = 0
        self._file_lock: _FileLock | None = None

    # -- construction ------------------------------------------------------

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        *,
        max_header_list_size: int = DEFAULT_MAX_HEADER_LIST_SIZE,
        checkpoint_every: int = _DEFAULT_CHECKPOINT_EVERY,
        busy_timeout: float = _DEFAULT_BUSY_TIMEOUT,
        connection_id: bytes | None = None,
    ) -> HeaderArchive:
        """
        Open (creating if needed) a header archive.

        On reopen the HPACK decoder is restored from the persisted dynamic
        table checkpoints and any confirmed blocks after them are replayed
        along the visible generation chain, so subsequent appends continue the
        same connection's compression semantics.

        :param path: Directory or SQLite database file hosting the archive.
        :param max_header_list_size: Decoder limit for newly created archives;
            reopened archives keep their persisted value.
        :param checkpoint_every: Write a fresh dynamic-table checkpoint at
            least every this many appends.
        :param busy_timeout: Seconds to wait on the cross-process writer lock
            and SQLite locks.
        :param connection_id: Optional fixed identity of the connection.  When
            given, reopening an archive created with a different identity
            raises :class:`ArchiveCorruptedError`.
        """
        archive = cls(
            path,
            max_header_list_size=max_header_list_size,
            checkpoint_every=checkpoint_every,
            busy_timeout=busy_timeout,
            connection_id=connection_id,
        )
        archive._start()
        return archive

    def _start(self) -> None:
        with self._process_lock:
            self._file_lock = _FileLock(self._lock_path, self._busy_timeout)
            # The lock is held for the whole writer lifetime and released in
            # close(); entering the context here without exiting keeps it.
            self._file_lock.__enter__()
            try:
                self._conn = self._connect()
                self._initialize_schema()
                self._verify_identity()
                self._decoder = self._restore_state()
                row = self._conn.execute(
                    "SELECT failed_seq, error_type, error_message FROM failure",
                ).fetchone()
                if row is not None:
                    self._failed = (row["failed_seq"], row["error_type"], row["error_message"])
            except BaseException:
                self._unlock()
                raise

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self._db_path,
            timeout=self._busy_timeout,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {int(self._busy_timeout * 1000)}")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute(f"PRAGMA cache_size = {_CACHE_SIZE_KIB}")
        # Keep the WAL itself small; the explicit dynamic-table checkpoints
        # additionally trigger SQLite page checkpoints.
        conn.execute("PRAGMA wal_autocheckpoint = 512")
        return conn

    def _initialize_schema(self) -> None:
        conn = self._require_conn()
        with conn:
            for statement in _SCHEMA_STATEMENTS:
                conn.execute(statement)
        # Read outside the write transaction so a foreign database with
        # colliding table names is detected rather than silently initialized.
        row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if row is None:
            if conn.execute("SELECT COUNT(*) FROM blocks").fetchone()[0] != 0:
                msg = "database contains header archive tables but no schema metadata"
                raise ArchiveCorruptedError(msg)
            with conn:
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?)",
                    ("schema_version", str(_SCHEMA_VERSION).encode("ascii")),
                )
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?)",
                    ("digest_algorithm", DIGEST_ALGORITHM.encode("ascii")),
                )
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?)",
                    ("max_header_list_size", str(self._default_max_header_list_size).encode("ascii")),
                )
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?)",
                    ("confirmed_prefix", b"0"),
                )
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?)",
                    ("current_gen", b"1"),
                )
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?)",
                    ("revision", b"0"),
                )
                if self._connection_id is not None:
                    conn.execute(
                        "INSERT INTO meta (key, value) VALUES (?, ?)",
                        ("connection_id", self._connection_id),
                    )
                conn.execute(
                    "INSERT INTO generations (gen_id, parent_gen, base_seq, end_seq) VALUES (1, NULL, 0, 0)",
                )
                conn.execute(
                    "INSERT INTO checkpoint "
                    "(gen_id, seq, maxsize, resized, entries, max_header_list_size, max_allowed_table_size) "
                    "VALUES (1, 0, ?, 0, ?, ?, ?)",
                    (
                        4096,
                        b"",
                        self._default_max_header_list_size,
                        4096,
                    ),
                )
            return
        try:
            version = int(row["value"])
        except (TypeError, ValueError) as err:
            msg = "invalid schema metadata"
            raise ArchiveCorruptedError(msg) from err
        if version != _SCHEMA_VERSION:
            msg = f"unsupported archive schema version {version}, expected {_SCHEMA_VERSION}"
            raise ArchiveCorruptedError(msg)

    def _verify_identity(self) -> None:
        if self._connection_id is None:
            return
        conn = self._require_conn()
        row = conn.execute("SELECT value FROM meta WHERE key = 'connection_id'").fetchone()
        if row is None:
            msg = "archive has no connection identity but one was expected"
            raise ArchiveCorruptedError(msg)
        if row["value"] != self._connection_id:
            msg = "connection_id does not match the archived connection"
            raise ArchiveCorruptedError(msg)

    def _restore_segment_decoder(
        self,
        conn: sqlite3.Connection,
        checkpoints: dict[int, sqlite3.Row],
        segment: sqlite3.Row,
        visible_end: int,
    ) -> tuple[Decoder, int]:
        """Restore a decoder for one chain segment and replay it to visible_end."""
        gen_id = int(segment["gen_id"])
        base_seq = int(segment["base_seq"])
        cp = checkpoints.get(gen_id)
        if cp is None:
            msg = f"missing decoder checkpoint for generation {gen_id}"
            raise ArchiveCorruptedError(msg)
        cp_seq = int(cp["seq"])
        if not base_seq <= cp_seq <= visible_end:
            msg = f"checkpoint sequence {cp_seq} is outside generation {gen_id}"
            raise ArchiveCorruptedError(msg)
        decoder = _restore_decoder(
            maxsize=cp["maxsize"],
            resized=bool(cp["resized"]),
            entries=cp["entries"],
            max_header_list_size=cp["max_header_list_size"],
            max_allowed_table_size=cp["max_allowed_table_size"],
        )
        rows = conn.execute(
            "SELECT seq, raw FROM blocks WHERE gen_id = ? AND seq > ? AND seq <= ? ORDER BY seq",
            (gen_id, cp_seq, visible_end),
        ).fetchall()
        expected = cp_seq
        for row in rows:
            expected += 1
            if row["seq"] != expected or row["raw"] is None:
                msg = "archive is missing compressed bytes needed to restore decoder state"
                raise ArchiveCorruptedError(msg)
            try:
                decoder.decode(row["raw"], raw=True)
            except HPACKError as err:
                msg = f"replaying archived block {row['seq']} failed; archive is corrupt"
                raise ArchiveCorruptedError(msg) from err
        if expected != visible_end:  # pragma: no cover - row continuity is enforced at write time
            msg = "sequence gap detected while restoring archive"
            raise ArchiveCorruptedError(msg)
        return decoder, cp_seq

    def _restore_state(self) -> Decoder:
        conn = self._require_conn()
        chain = _load_generation_chain(conn)
        head = chain[-1]
        head_gen_id = int(head["gen_id"])
        current_gen = self._read_meta_int("current_gen", default=head_gen_id)
        if current_gen != head_gen_id:  # pragma: no cover - chain loader already resolves current_gen
            msg = "current generation marker does not match the generation chain head"
            raise ArchiveCorruptedError(msg)
        checkpoints = {int(row["gen_id"]): row for row in conn.execute("SELECT * FROM checkpoint").fetchall()}
        decoder: Decoder | None = None
        last_checkpoint_seq = 0
        for index, segment in enumerate(chain):
            base_seq = int(segment["base_seq"])
            visible_end = _visible_end(chain, index)
            if base_seq == visible_end and index + 1 < len(chain):
                # Fully shadowed segment: it contributes no visible blocks and
                # its decoder state is superseded by the child's checkpoint.
                continue  # pragma: no cover - shadowed generations are reaped before reopen
            decoder, last_checkpoint_seq = self._restore_segment_decoder(
                conn,
                checkpoints,
                segment,
                visible_end,
            )
        if decoder is None:  # pragma: no cover - the head segment is never fully shadowed
            msg = "no usable decoder checkpoint found on the generation chain"
            raise ArchiveCorruptedError(msg)
        meta_row = conn.execute("SELECT value FROM meta WHERE key = 'confirmed_prefix'").fetchone()
        if meta_row is None:  # pragma: no cover - writer always initializes the counter
            self._confirmed = int(head["end_seq"])
        else:
            self._confirmed = int(meta_row["value"])
            if self._confirmed != int(head["end_seq"]):
                msg = "confirmed prefix does not match the generation chain head"
                raise ArchiveCorruptedError(msg)
        self._gen_id = head_gen_id
        self._revision = self._read_meta_int("revision", default=0)
        # If blocks were pruned up to the checkpoint, replay had nothing to do
        # but the stored checkpoint already represents the decoder state.
        self._blocks_since_checkpoint = self._confirmed - last_checkpoint_seq
        return decoder

    def _read_meta_int(self, key: str, *, default: int) -> int:
        conn = self._require_conn()
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        if row is None:  # pragma: no cover - writer always initializes these keys
            return default
        return int(row["value"])

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """
        Flush, write a final dynamic-table checkpoint and release resources.

        Already confirmed data is durable regardless of whether ``close`` is
        called; this only shortens the replay needed by the next open.
        """
        with self._process_lock:
            if self._closed:
                return
            try:
                if self._conn is not None and self._decoder is not None and self._blocks_since_checkpoint > 0:
                    self._write_checkpoint()
                if self._conn is not None:  # pragma: no branch - conn is always live before close()
                    # Fold the WAL into the main database so readers do not
                    # depend on it after an unclean shutdown of the writer.
                    self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
                    self._conn.close()
            finally:
                self._conn = None
                self._decoder = None
                self._closed = True
                self._unlock()

    def _unlock(self) -> None:
        if self._file_lock is not None:  # pragma: no branch - defensive against double-unlock
            self._file_lock.__exit__(None, None, None)
            self._file_lock = None

    def __enter__(self) -> HeaderArchive:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def closed(self) -> bool:
        """Whether this archive writer has been closed."""
        return self._closed

    @property
    def confirmed_prefix(self) -> int:
        """The highest sequence number whose append has been committed."""
        return self._confirmed

    def __len__(self) -> int:
        return self._confirmed

    @property
    def failure(self) -> tuple[int, str, str] | None:
        """
        Persisted decode failure as ``(seq, error_type, message)``, or ``None``.
        """
        return self._failed

    # -- appending ---------------------------------------------------------

    def append_block(self, data: bytes | bytearray | memoryview) -> int:
        """
        Decode, persist and confirm one compressed header block.

        Blocks are appended one at a time.  Concurrent writers are serialized
        and their commits form one gap-free sequence in commit order; the
        returned sequence number is the block's position in that sequence.

        If the block cannot be decoded, :class:`ArchiveDecodeError` identifies
        the first failing sequence and the underlying HPACK error.  No partial
        block is visible, the failure is persisted, later blocks are refused,
        and archives at other paths keep working normally.

        :param data: The complete HPACK-encoded header block.
        :returns: The sequence number assigned to the block.
        """
        with self._process_lock:
            self._require_writable()
            if not isinstance(data, (bytes, bytearray, memoryview)):
                msg = f"header block must be bytes-like, got {type(data).__name__}"
                raise TypeError(msg)
            raw = bytes(data)
            seq = self._confirmed + 1
            decoder = self._require_decoder()
            try:
                headers = list(decoder.decode(raw, raw=True))
            except HPACKError as err:
                self._record_failure(seq, err)
                raise ArchiveDecodeError(seq, err) from err

            digest = hashlib.new(DIGEST_ALGORITHM, raw).digest()
            write_checkpoint = self._blocks_since_checkpoint + 1 >= self._checkpoint_every
            if write_checkpoint:
                maxsize, resized, entries = _snapshot_decoder(decoder)
            conn = self._require_conn()
            try:
                with conn:
                    conn.execute(
                        "INSERT INTO blocks (gen_id, seq, n_headers, raw_len, digest, raw) VALUES (?, ?, ?, ?, ?, ?)",
                        (self._gen_id, seq, len(headers), len(raw), digest, raw),
                    )
                    conn.executemany(
                        "INSERT INTO headers (gen_id, block_seq, ordinal, name, value, never_indexed) VALUES (?, ?, ?, ?, ?, ?)",
                        [
                            (
                                self._gen_id,
                                seq,
                                ordinal,
                                bytes(header[0]),
                                bytes(header[1]),
                                isinstance(header, NeverIndexedHeaderTuple),
                            )
                            for ordinal, header in enumerate(headers)
                        ],
                    )
                    conn.execute(
                        "UPDATE generations SET end_seq = ? WHERE gen_id = ?",
                        (seq, self._gen_id),
                    )
                    conn.execute(
                        "UPDATE meta SET value = ? WHERE key = 'confirmed_prefix'",
                        (str(seq).encode("ascii"),),
                    )
                    conn.execute(
                        "UPDATE meta SET value = CAST(CAST(value AS INTEGER) + 1 AS BLOB) WHERE key = 'revision'",
                    )
                    if write_checkpoint:
                        conn.execute(
                            "INSERT INTO checkpoint "
                            "(gen_id, seq, maxsize, resized, entries, "
                            "max_header_list_size, max_allowed_table_size) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?) "
                            "ON CONFLICT(gen_id) DO UPDATE SET seq = excluded.seq, "
                            "maxsize = excluded.maxsize, resized = excluded.resized, "
                            "entries = excluded.entries, max_header_list_size = excluded.max_header_list_size, "
                            "max_allowed_table_size = excluded.max_allowed_table_size",
                            (
                                self._gen_id,
                                seq,
                                maxsize,
                                resized,
                                entries,
                                decoder.max_header_list_size,
                                decoder.max_allowed_table_size,
                            ),
                        )
                        conn.execute(
                            "UPDATE blocks SET raw = NULL WHERE gen_id = ? AND seq <= ?",
                            (self._gen_id, seq),
                        )
            except sqlite3.Error as err:
                # The transaction rolled back; roll the in-memory decoder back
                # by rebuilding it from the persisted checkpoint plus replay.
                self._decoder = self._restore_state()
                msg = f"failed to commit block {seq}"
                raise ArchiveError(msg) from err

            self._confirmed = seq
            self._revision += 1
            self._blocks_since_checkpoint = 0 if write_checkpoint else self._blocks_since_checkpoint + 1
            return seq

    def _record_failure(self, seq: int, err: BaseException) -> None:
        # The failure marker is its own transaction; if the process is killed
        # before it commits, the block is simply absent and the caller may
        # retry the append after reopening.
        conn = self._conn
        if conn is None:  # pragma: no cover - callers guarantee a live connection
            return
        with contextlib.suppress(sqlite3.Error), conn:
            conn.execute(
                "INSERT OR REPLACE INTO failure (id, failed_seq, error_type, error_message) VALUES (1, ?, ?, ?)",
                (seq, type(err).__name__, str(err)),
            )
        self._failed = (seq, type(err).__name__, str(err))
        self._closed = True
        with contextlib.suppress(sqlite3.Error):
            conn.close()
        self._conn = None
        self._decoder = None
        self._unlock()

    def _write_checkpoint(self) -> None:
        conn = self._require_conn()
        decoder = self._require_decoder()
        maxsize, resized, entries = _snapshot_decoder(decoder)
        with conn:
            conn.execute(
                "INSERT INTO checkpoint "
                "(gen_id, seq, maxsize, resized, entries, "
                "max_header_list_size, max_allowed_table_size) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(gen_id) DO UPDATE SET seq = excluded.seq, "
                "maxsize = excluded.maxsize, resized = excluded.resized, "
                "entries = excluded.entries, max_header_list_size = excluded.max_header_list_size, "
                "max_allowed_table_size = excluded.max_allowed_table_size",
                (
                    self._gen_id,
                    self._confirmed,
                    maxsize,
                    resized,
                    entries,
                    decoder.max_header_list_size,
                    decoder.max_allowed_table_size,
                ),
            )
            conn.execute(
                "UPDATE blocks SET raw = NULL WHERE gen_id = ? AND seq <= ?",
                (self._gen_id, self._confirmed),
            )
        self._blocks_since_checkpoint = 0

    # -- reading -----------------------------------------------------------

    def snapshot(
        self,
        prefix: int | None = None,
        *,
        pin_start: int | None = None,
    ) -> HeaderArchiveSnapshot:
        """
        Open a read-only :class:`HeaderArchiveSnapshot`.

        :param prefix: Fix the view at this confirmed sequence number;
            defaults to the current confirmed prefix.
        :param pin_start: When given, register a retention pin so compaction
            keeps every block from this sequence onward queryable until the
            snapshot is closed.  By default the snapshot is queryable but does
            not reserve data against an explicit pruning compaction.
        """
        with self._process_lock:
            self._require_open()
            return HeaderArchiveSnapshot(self._db_path, prefix, pin_start=pin_start)

    # -- tail corrections --------------------------------------------------

    def create_marker(self, name: str) -> Marker:
        """
        Create a named marker at the current confirmed tail.

        The marker captures the writer's exact HPACK dynamic-table state, so a
        supplement can later be decoded as if it were the connection's next
        blocks even after the archive was closed, reopened or compacted.
        Markers are durable and keep the generation they point at alive until
        the marker itself is gone.

        :param name: Unique, non-empty marker name.
        :returns: The created :class:`Marker`.
        :raises MarkerExistsError: If a marker with this name already exists.
        """
        with self._process_lock:
            self._require_writable()
            if not isinstance(name, str):
                msg = f"marker name must be a string, got {type(name).__name__}"
                raise TypeError(msg)
            if not name:
                msg = "marker name must be a non-empty string"
                raise ValueError(msg)
            conn = self._require_conn()
            existing = conn.execute(
                "SELECT 1 FROM markers WHERE name = ?",
                (name,),
            ).fetchone()
            if existing is not None:
                msg = f"marker {name!r} already exists"
                raise MarkerExistsError(msg)
            decoder = self._require_decoder()
            maxsize, resized, entries = _snapshot_decoder(decoder)
            with conn:
                conn.execute(
                    "INSERT INTO markers "
                    "(name, seq, gen_id, maxsize, resized, entries, "
                    "max_header_list_size, max_allowed_table_size, created) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        name,
                        self._confirmed,
                        self._gen_id,
                        maxsize,
                        resized,
                        entries,
                        decoder.max_header_list_size,
                        decoder.max_allowed_table_size,
                        time.time(),
                    ),
                )
            return Marker(name=name, seq=self._confirmed, gen_id=self._gen_id)

    def preview_supplement(
        self,
        marker_name: str,
        blocks: Sequence[bytes | bytearray | memoryview],
    ) -> SupplementPreview:
        """
        Decode a candidate supplement against a marker without changing history.

        Every block is decoded with a fresh decoder restored to the marker's
        dynamic-table state; the preview reports the connection sequence
        numbers (continuing after the marker), the decoded headers and the
        raw-byte digests.  The committed archive is not modified, and a
        supplement that fails to decode raises :class:`SupplementDecodeError`
        naming the first failing block while the archive remains fully usable.

        :param marker_name: An existing marker name.
        :param blocks: Ordered HPACK blocks that would replace the tail after
            the marker.
        :returns: A :class:`SupplementPreview` required for adoption.
        """
        with self._process_lock:
            self._require_open()
            marker_row = self._load_marker_row(marker_name)
            self._require_marker_on_chain(marker_row)
            raws = self._coerce_blocks(blocks)
            decoder = self._decoder_from_marker(marker_row)
            preview_blocks: list[SupplementBlock] = []
            next_seq = int(marker_row["seq"])
            for raw in raws:
                next_seq += 1
                try:
                    headers = tuple(decoder.decode(raw, raw=True))
                except HPACKError as err:
                    raise SupplementDecodeError(marker_name, next_seq, err) from err
                preview_blocks.append(
                    SupplementBlock(
                        seq=next_seq,
                        headers=headers,
                        digest=hashlib.new(DIGEST_ALGORITHM, raw).digest(),
                        raw_len=len(raw),
                    ),
                )
            return SupplementPreview(
                marker_name=marker_name,
                marker_seq=int(marker_row["seq"]),
                base_revision=self._revision,
                base_gen_id=self._gen_id,
                base_end_seq=self._confirmed,
                blocks=tuple(preview_blocks),
            )

    def _validate_adoption_request(
        self,
        preview: SupplementPreview,
        raws: list[bytes],
    ) -> sqlite3.Row:
        """Check that an adoption still targets the exact reviewed version."""
        if len(raws) != len(preview.blocks):
            msg = "adoption blocks do not match the previewed supplement length"
            raise SupplementConflictError(msg)
        marker_row = self._load_marker_row(preview.marker_name)
        self._require_marker_on_chain(marker_row)
        marker_seq = int(marker_row["seq"])
        if marker_seq != preview.marker_seq:
            msg = "marker has moved since the preview was produced"
            raise SupplementConflictError(msg)
        if self._revision != preview.base_revision or self._gen_id != preview.base_gen_id:
            msg = f"the archive changed after the supplement was previewed (revision {preview.base_revision} -> {self._revision})"
            raise SupplementConflictError(msg)
        return marker_row

    def _verify_supplement_blocks(
        self,
        marker_row: sqlite3.Row,
        preview: SupplementPreview,
        raws: list[bytes],
    ) -> tuple[Decoder, list[tuple[int, list[HeaderTuple], bytes, bytes]]]:
        """Re-decode the offered blocks and confirm they match the preview."""
        marker_seq = int(marker_row["seq"])
        decoder = self._decoder_from_marker(marker_row)
        prepared: list[tuple[int, list[HeaderTuple], bytes, bytes]] = []
        next_seq = marker_seq
        for index, raw in enumerate(raws):
            next_seq += 1
            digest = hashlib.new(DIGEST_ALGORITHM, raw).digest()
            if digest != preview.blocks[index].digest or len(raw) != preview.blocks[index].raw_len:
                msg = f"supplement block {next_seq} differs from the previewed bytes"
                raise SupplementConflictError(msg)
            try:
                headers = list(decoder.decode(raw, raw=True))
            except HPACKError as err:  # pragma: no cover - preview already proved these bytes decode
                # The preview already decoded these bytes; reaching here means
                # the stored marker state is unreadable.
                msg = "previewed supplement no longer decodes; archive state is inconsistent"
                raise ArchiveCorruptedError(msg) from err
            prepared.append((next_seq, headers, digest, raw))
        return decoder, prepared

    def _publish_adoption(
        self,
        marker_row: sqlite3.Row,
        decoder: Decoder,
        prepared: list[tuple[int, list[HeaderTuple], bytes, bytes]],
        new_end: int,
    ) -> int:
        """Write the new generation and switch the visible version atomically."""
        marker_seq = int(marker_row["seq"])
        parent_gen_id = int(marker_row["gen_id"])
        new_gen_id = self._next_gen_id()
        # Markers that are about to leave the visible chain (the old head path
        # beyond the branch point) describe rewritten prefixes and must become
        # unusable.  The chain is computed before opening the write transaction.
        conn = self._require_conn()
        prior_chain = _load_generation_chain(conn)
        prior_chain_ids = [int(row["gen_id"]) for row in prior_chain]
        superseded_ids = set(prior_chain_ids[prior_chain_ids.index(parent_gen_id) + 1 :])
        maxsize, resized, entries = _snapshot_decoder(decoder)
        try:
            with conn:
                conn.execute(
                    "INSERT INTO generations (gen_id, parent_gen, base_seq, end_seq) VALUES (?, ?, ?, ?)",
                    (new_gen_id, parent_gen_id, marker_seq, new_end),
                )
                self._insert_generation_blocks(conn, new_gen_id, prepared)
                self._write_boundary_checkpoint(conn, parent_gen_id, marker_row, marker_seq)
                conn.execute(
                    "INSERT INTO checkpoint "
                    "(gen_id, seq, maxsize, resized, entries, "
                    "max_header_list_size, max_allowed_table_size) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        new_gen_id,
                        new_end,
                        maxsize,
                        resized,
                        entries,
                        decoder.max_header_list_size,
                        decoder.max_allowed_table_size,
                    ),
                )
                conn.execute(
                    "UPDATE meta SET value = ? WHERE key = 'current_gen'",
                    (str(new_gen_id).encode("ascii"),),
                )
                conn.execute(
                    "UPDATE meta SET value = ? WHERE key = 'confirmed_prefix'",
                    (str(new_end).encode("ascii"),),
                )
                conn.execute(
                    "UPDATE meta SET value = CAST(CAST(value AS INTEGER) + 1 AS BLOB) WHERE key = 'revision'",
                )
                self._invalidate_rewritten_markers(conn, parent_gen_id, marker_seq, superseded_ids)
        except sqlite3.Error as err:
            self._decoder = self._restore_state()
            msg = "failed to publish supplement adoption"
            raise ArchiveError(msg) from err
        return new_gen_id

    @staticmethod
    def _insert_generation_blocks(
        conn: sqlite3.Connection,
        gen_id: int,
        prepared: list[tuple[int, list[HeaderTuple], bytes, bytes]],
    ) -> None:
        for block_seq, headers, digest, raw in prepared:
            conn.execute(
                "INSERT INTO blocks (gen_id, seq, n_headers, raw_len, digest, raw) VALUES (?, ?, ?, ?, ?, ?)",
                (gen_id, block_seq, len(headers), len(raw), digest, raw),
            )
            conn.executemany(
                "INSERT INTO headers (gen_id, block_seq, ordinal, name, value, never_indexed) VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        gen_id,
                        block_seq,
                        ordinal,
                        bytes(header[0]),
                        bytes(header[1]),
                        isinstance(header, NeverIndexedHeaderTuple),
                    )
                    for ordinal, header in enumerate(headers)
                ],
            )

    @staticmethod
    def _write_boundary_checkpoint(
        conn: sqlite3.Connection,
        parent_gen_id: int,
        marker_row: sqlite3.Row,
        marker_seq: int,
    ) -> None:
        # The marker's state is exactly the decoder state at the branch point,
        # so reopen never needs the parent's shadowed tail bytes.
        conn.execute(
            "INSERT INTO checkpoint "
            "(gen_id, seq, maxsize, resized, entries, "
            "max_header_list_size, max_allowed_table_size) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(gen_id) DO UPDATE SET seq = excluded.seq, "
            "maxsize = excluded.maxsize, resized = excluded.resized, "
            "entries = excluded.entries, max_header_list_size = excluded.max_header_list_size, "
            "max_allowed_table_size = excluded.max_allowed_table_size",
            (
                parent_gen_id,
                marker_seq,
                int(marker_row["maxsize"]),
                int(marker_row["resized"]),
                marker_row["entries"],
                int(marker_row["max_header_list_size"]),
                int(marker_row["max_allowed_table_size"]),
            ),
        )

    @staticmethod
    def _invalidate_rewritten_markers(
        conn: sqlite3.Connection,
        parent_gen_id: int,
        marker_seq: int,
        superseded_ids: set[int],
    ) -> None:
        # Markers on generations the new branch pushes off the visible chain
        # described prefixes that this correction rewrote; invalidate them.
        if superseded_ids:
            placeholders = ",".join("?" for _ in superseded_ids)
            conn.execute(
                f"UPDATE markers SET invalidated = 1 WHERE gen_id IN ({placeholders})",  # noqa: S608 - placeholders are parameter markers only
                tuple(superseded_ids),
            )
        # A marker on the parent generation beyond the branch point also
        # describes a rewritten prefix.
        conn.execute(
            "UPDATE markers SET invalidated = 1 WHERE gen_id = ? AND seq > ?",
            (parent_gen_id, marker_seq),
        )

    def adopt_supplement(
        self,
        preview: SupplementPreview,
        blocks: Sequence[bytes | bytearray | memoryview],
    ) -> int:
        """
        Atomically replace the tail after a marker with a previewed supplement.

        The supplement must have been fully previewed first; adoption is only
        accepted against the exact archive version that was reviewed.  Any
        append or adoption since the preview, a marker prefix that was itself
        corrected, or supplement bytes differing from the preview raises
        :class:`SupplementConflictError` and leaves the archive untouched.

        The replacement is one transaction: after it commits, newly opened
        readers see the unchanged prefix up to the marker and the new tail,
        and subsequent appends continue from the supplement's final HPACK
        state.  Snapshots opened before the adoption keep reading the previous
        complete version until they are closed; only then can compaction
        reclaim the old tail.

        :param preview: The preview returned by :meth:`preview_supplement`.
        :param blocks: The exact blocks that were previewed, in order.
        :returns: The new confirmed tail sequence number.
        """
        with self._process_lock:
            self._require_writable()
            if not isinstance(preview, SupplementPreview):
                msg = f"expected a SupplementPreview, got {type(preview).__name__}"
                raise TypeError(msg)
            raws = self._coerce_blocks(blocks)
            marker_row = self._validate_adoption_request(preview, raws)
            decoder, prepared = self._verify_supplement_blocks(marker_row, preview, raws)
            new_end = prepared[-1][0] if prepared else int(marker_row["seq"])
            new_gen_id = self._publish_adoption(marker_row, decoder, prepared, new_end)

            self._gen_id = new_gen_id
            self._confirmed = new_end
            self._decoder = decoder
            self._revision += 1
            self._blocks_since_checkpoint = 0
            return new_end

    def _load_marker_row(self, marker_name: str) -> sqlite3.Row:
        if not isinstance(marker_name, str):
            msg = f"marker name must be a string, got {type(marker_name).__name__}"
            raise TypeError(msg)
        conn = self._require_conn()
        row: sqlite3.Row | None = conn.execute(
            "SELECT * FROM markers WHERE name = ?",
            (marker_name,),
        ).fetchone()
        if row is None:
            msg = f"marker {marker_name!r} does not exist"
            raise MarkerNotFoundError(msg)
        return row

    def _require_marker_on_chain(self, marker_row: sqlite3.Row) -> None:
        """Raise unless the marker's prefix is still part of the visible chain."""
        if int(marker_row["invalidated"]):
            msg = f"marker {marker_row['name']!r} was invalidated because its prefix was rewritten by another correction"
            raise MarkerConflictError(msg)
        conn = self._require_conn()
        chain = _load_generation_chain(conn)
        marker_gen = int(marker_row["gen_id"])
        marker_seq = int(marker_row["seq"])
        for index, segment in enumerate(chain):
            gen_id = int(segment["gen_id"])
            if gen_id != marker_gen:
                continue
            base_seq = int(segment["base_seq"])
            if base_seq <= marker_seq <= _visible_end(chain, index):
                return
        msg = (
            f"marker {marker_row['name']!r} points at generation {marker_gen} seq {marker_seq}, "
            "which is no longer part of the visible archive version"
        )
        raise MarkerConflictError(msg)

    @staticmethod
    def _coerce_blocks(
        blocks: Sequence[bytes | bytearray | memoryview],
    ) -> list[bytes]:
        if not isinstance(blocks, Sequence) or isinstance(blocks, (str, bytes)):
            msg = "supplement blocks must be a sequence of bytes-like blocks"
            raise TypeError(msg)
        raws: list[bytes] = []
        for block in blocks:
            if not isinstance(block, (bytes, bytearray, memoryview)):
                msg = f"supplement block must be bytes-like, got {type(block).__name__}"
                raise TypeError(msg)
            raws.append(bytes(block))
        return raws

    @staticmethod
    def _decoder_from_marker(marker_row: sqlite3.Row) -> Decoder:
        return _restore_decoder(
            maxsize=marker_row["maxsize"],
            resized=bool(marker_row["resized"]),
            entries=marker_row["entries"],
            max_header_list_size=marker_row["max_header_list_size"],
            max_allowed_table_size=marker_row["max_allowed_table_size"],
        )

    def _next_gen_id(self) -> int:
        conn = self._require_conn()
        row = conn.execute("SELECT MAX(gen_id) AS m FROM generations").fetchone()
        return int(row["m"] or 0) + 1

    # -- compaction --------------------------------------------------------

    def compact(
        self,
        *,
        retain_before: int | None = None,
        reap_pins_older_than: float = _PIN_STALE_SECONDS,
    ) -> int:
        """
        Reclaim compression history that is no longer needed.

        Reclaimed data always includes the compressed bytes of blocks up to
        the current generation's dynamic-table checkpoint (their decoded
        headers, digests and ordering remain queryable), plus stale retention
        pins of crashed snapshots older than ``reap_pins_older_than`` seconds.

        If ``retain_before`` is given, decoded header rows and block records
        with smaller sequence numbers in the visible generation are also
        deleted -- but never below the earliest live pin, so every active
        snapshot keeps the full prefix it was opened on.  The number of blocks
        actually deleted is returned.

        Generation chains that are no longer visible and are referenced by
        neither a live snapshot pin nor a marker are garbage collected as
        well, releasing the superseded tails of earlier corrections.  A
        process killed while compaction runs leaves either the old or the new
        state, never a partial one, because everything is one transaction.
        """
        with self._process_lock:
            self._require_open()
            conn = self._require_conn()
            deleted = 0
            with conn:
                # Capture live pins before stale-pin reaping, so snapshot
                # generations still get their shadowed ranges protected even
                # though their (fresh) pin rows are about to be consulted only
                # through this snapshot.
                live_pins = conn.execute("SELECT gen_id, pin_start FROM pins").fetchall()
                if reap_pins_older_than >= 0:
                    conn.execute(
                        "DELETE FROM pins WHERE created < ?",
                        (time.time() - reap_pins_older_than,),
                    )
                cp = conn.execute(
                    "SELECT seq FROM checkpoint WHERE gen_id = ?",
                    (self._gen_id,),
                ).fetchone()
                if cp is None:  # pragma: no cover - the current gen always has a checkpoint
                    msg = f"missing decoder checkpoint for generation {self._gen_id}"
                    raise ArchiveCorruptedError(msg)
                checkpoint_seq = int(cp["seq"])
                # Compressed bytes at or before the checkpoint can never be
                # needed for decoder replay again.
                conn.execute(
                    "UPDATE blocks SET raw = NULL WHERE gen_id = ? AND seq <= ?",
                    (self._gen_id, checkpoint_seq),
                )
                if retain_before is not None:
                    if retain_before < 1:
                        msg = "retain_before must be >= 1"
                        raise ValueError(msg)
                    # Only pruning pins on the current head generation protect
                    # its rows; pins on superseded generations read a different
                    # version and cannot constrain the visible prefix.
                    pruning_starts = [
                        int(pin["pin_start"])
                        for pin in conn.execute(
                            "SELECT pin_start FROM pins WHERE pin_start IS NOT NULL AND gen_id = ?",
                            (self._gen_id,),
                        ).fetchall()
                    ]
                    min_pin = min(pruning_starts, default=None)
                    limit = retain_before if min_pin is None else min(retain_before, min_pin)
                    cutoff = max(0, limit - 1)
                    if cutoff > 0:
                        conn.execute(
                            "DELETE FROM headers WHERE gen_id = ? AND block_seq <= ?",
                            (self._gen_id, cutoff),
                        )
                        cursor = conn.execute(
                            "DELETE FROM blocks WHERE gen_id = ? AND seq <= ?",
                            (self._gen_id, cutoff),
                        )
                        deleted = cursor.rowcount
                self._garbage_collect_generations(conn, live_pins)
            # Fold freed pages back; readers keep their own snapshot view.
            with contextlib.suppress(sqlite3.Error):
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            return deleted

    def _garbage_collect_generations(
        self,
        conn: sqlite3.Connection,
        live_pins: Sequence[sqlite3.Row],
    ) -> None:
        """Delete unreachable generations and shadowed tails no pin needs."""
        all_rows = conn.execute("SELECT gen_id, parent_gen FROM generations").fetchall()
        parent_of = {int(r["gen_id"]): r["parent_gen"] for r in all_rows}
        live: set[int] = set()
        chain = _load_generation_chain(conn)
        seeds = {int(r["gen_id"]) for r in chain}
        seeds.update(int(r["gen_id"]) for r in live_pins)
        # Invalidated markers only retain their own row for error reporting;
        # they must not keep a superseded generation (and its old tail) alive.
        seeds.update(
            int(r[0])
            for r in conn.execute(
                "SELECT DISTINCT gen_id FROM markers WHERE invalidated = 0",
            ).fetchall()
        )
        for seed in seeds:
            gen_id: int | None = seed
            while gen_id is not None and gen_id not in live:
                live.add(gen_id)
                gen_id = parent_of.get(gen_id)
                if gen_id is not None:
                    gen_id = int(gen_id)
        for row in all_rows:
            gen_id = int(row["gen_id"])
            if gen_id in live:
                continue
            conn.execute("DELETE FROM headers WHERE gen_id = ?", (gen_id,))
            conn.execute("DELETE FROM blocks WHERE gen_id = ?", (gen_id,))
            conn.execute("DELETE FROM checkpoint WHERE gen_id = ?", (gen_id,))
            conn.execute("DELETE FROM generations WHERE gen_id = ?", (gen_id,))

        # Within the visible chain, ancestor generations can contain block
        # ranges that the head segment shadows.  Reclaim such shadowed blocks
        # unless a live snapshot still reads that exact generation.  A pin
        # with no pruning boundary (pin_start IS NULL) still represents such a
        # snapshot and protects the whole shadow range.
        for index, segment in enumerate(chain[:-1]):
            gen_id = int(segment["gen_id"])
            visible_end = _visible_end(chain, index)
            stored_end = int(segment["end_seq"])
            shadow_from = visible_end + 1
            if shadow_from > stored_end:
                continue
            # Any live pin reading this generation is a snapshot whose fixed
            # view includes the whole shadow range; a single such pin keeps it
            # entirely.  Without one, the full shadow range is reclaimable.
            protected = any(int(pin["gen_id"]) == gen_id for pin in live_pins)
            if not protected:
                conn.execute(
                    "DELETE FROM headers WHERE gen_id = ? AND block_seq >= ? AND block_seq <= ?",
                    (gen_id, shadow_from, stored_end),
                )
                conn.execute(
                    "DELETE FROM blocks WHERE gen_id = ? AND seq >= ? AND seq <= ?",
                    (gen_id, shadow_from, stored_end),
                )

    # -- helpers -----------------------------------------------------------

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:  # pragma: no cover - all callers first pass _require_open
            msg = "archive is closed"
            raise ArchiveClosedError(msg)
        return self._conn

    def _require_decoder(self) -> Decoder:
        if self._decoder is None:  # pragma: no cover - all callers first pass _require_writable
            msg = "archive is closed"
            raise ArchiveClosedError(msg)
        return self._decoder

    def _require_open(self) -> None:
        if self._closed:
            if self._failed is not None:
                seq, error_type, message = self._failed
                msg = f"archive is unusable: block {seq} failed with {error_type}: {message}"
            else:
                msg = "archive is closed"
            raise ArchiveClosedError(msg)

    def _require_writable(self) -> None:
        self._require_open()
        if self._failed is not None:
            seq, error_type, message = self._failed
            msg = f"archive is unusable: block {seq} failed with {error_type}: {message}"
            raise ArchiveClosedError(msg)
