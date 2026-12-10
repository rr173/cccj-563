"""
Persistent, single-connection HPACK header block archives.

An :class:`HeaderArchive` stores the compressed header blocks of one HTTP/2
connection as a durable, append-only sequence keyed by monotonically increasing
sequence numbers.  Every successfully appended block is decoded with a
:class:`~hpack.Decoder` whose HPACK dynamic table state is persisted alongside
the decoded header fields, so the archive can be closed and reopened (even in a
new process) and decoding continues with the same connection compression
context.

The on-disk representation is a SQLite database in WAL mode.  Appends and
compactions are single atomic transactions: a process killed while a block is
being appended or while a compaction is being published leaves the archive at
the last fully confirmed prefix.  Readers use :class:`HeaderArchiveSnapshot`
objects whose view is fixed at a confirmed prefix and remains queryable while
concurrent writers append or compact.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import sqlite3
import threading
import time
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
    "SnapshotOutOfRangeError",
]

#: Hash algorithm used for the per-block raw-byte digests.
DIGEST_ALGORITHM = "sha256"

# Bump when the on-disk schema changes in an incompatible way.
_SCHEMA_VERSION = 1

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
    CREATE TABLE IF NOT EXISTS blocks (
        seq        INTEGER PRIMARY KEY,
        n_headers  INTEGER NOT NULL,
        raw_len    INTEGER NOT NULL,
        digest     BLOB NOT NULL,
        raw        BLOB
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS headers (
        block_seq     INTEGER NOT NULL REFERENCES blocks(seq),
        ordinal       INTEGER NOT NULL,
        name          BLOB NOT NULL,
        value         BLOB NOT NULL,
        never_indexed INTEGER NOT NULL,
        PRIMARY KEY (block_seq, ordinal)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS checkpoint (
        id         INTEGER PRIMARY KEY CHECK (id = 1),
        seq        INTEGER NOT NULL,
        maxsize    INTEGER NOT NULL,
        resized    INTEGER NOT NULL,
        entries    BLOB NOT NULL,
        max_header_list_size INTEGER NOT NULL,
        max_allowed_table_size INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS pins (
        pin_id    INTEGER PRIMARY KEY AUTOINCREMENT,
        pin_start INTEGER NOT NULL,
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
    "CREATE INDEX IF NOT EXISTS idx_headers_block ON headers(block_seq, ordinal)",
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
            f"header block {failed_seq} failed to decode: "
            f"{type(cause).__name__}: {cause}",
        )


class ArchiveCorruptedError(ArchiveError):
    """The persisted archive is internally inconsistent or unreadable."""


class SnapshotOutOfRangeError(ArchiveError):
    """A query referenced sequence numbers outside of the snapshot's prefix."""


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
        name_len = int.from_bytes(view[offset:offset + 4], "big")
        offset += 4
        if offset + name_len + 4 > total:
            msg = "truncated checkpoint entry name"
            raise ArchiveCorruptedError(msg)
        name = bytes(view[offset:offset + name_len])
        offset += name_len
        value_len = int.from_bytes(view[offset:offset + 4], "big")
        offset += 4
        if offset + value_len > total:
            msg = "truncated checkpoint entry value"
            raise ArchiveCorruptedError(msg)
        value = bytes(view[offset:offset + value_len])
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

    The snapshot's database connection opens a deferred transaction, so data
    committed by later appends or compactions (including header pruning) does
    not change any answer this snapshot gives.  A snapshot is usable as a
    context manager and must be :meth:`close`-d when no longer needed; closing
    also releases the optional retention pin.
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
            self._validate_pin_start(pin_start)
            if pin_start is not None:
                self._pin_id = self._insert_pin(pin_start)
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

    def _insert_pin(self, pin_start: int) -> int:
        # A read-only connection cannot register the pin; use a short lived
        # read-write connection (WAL allows this concurrently).
        with sqlite3.connect(self._path, timeout=_DEFAULT_BUSY_TIMEOUT) as pin_conn:
            cursor = pin_conn.execute(
                "INSERT INTO pins (pin_start, created) VALUES (?, ?)",
                (pin_start, time.time()),
            )
            pin_id = cursor.lastrowid
            pin_conn.commit()
        if pin_id is None:  # pragma: no cover - AUTOINCREMENT always yields an id
            msg = "failed to register retention pin"
            raise ArchiveError(msg)
        return pin_id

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
            with contextlib.suppress(sqlite3.Error), sqlite3.connect(
                self._path,
                timeout=_DEFAULT_BUSY_TIMEOUT,
            ) as pin_conn:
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
        row = self._conn.execute(
            "SELECT seq, n_headers, raw_len, digest, raw FROM blocks WHERE seq = ?",
            (seq,),
        ).fetchone()
        if row is None or seq > self._prefix:
            msg = f"block {seq} is not part of snapshot prefix {self._prefix}"
            raise SnapshotOutOfRangeError(msg)
        return BlockRecord(row["seq"], row["n_headers"], row["raw_len"], row["digest"], row["raw"] is not None)

    def digest(self, seq: int) -> bytes:
        """Return the raw-byte digest of a single block."""
        self._require_open()
        row = self._conn.execute("SELECT digest FROM blocks WHERE seq = ?", (seq,)).fetchone()
        if row is None or seq > self._prefix:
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
        rows = self._conn.execute(
            "SELECT seq, n_headers, raw_len, digest, raw FROM blocks "
            "WHERE seq BETWEEN ? AND ? ORDER BY seq",
            (start, end),
        ).fetchall()
        return [
            BlockRecord(r["seq"], r["n_headers"], r["raw_len"], r["digest"], r["raw"] is not None)
            for r in rows
        ]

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
        rows = self._conn.execute(
            "SELECT block_seq, ordinal, name, value, never_indexed FROM headers "
            "WHERE block_seq BETWEEN ? AND ? ORDER BY block_seq, ordinal",
            (start, end),
        ).fetchall()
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
        table checkpoint and any confirmed blocks after it are replayed, so
        subsequent appends continue the same connection's compression
        semantics.

        :param path: Directory or SQLite database file hosting the archive.
        :param max_header_list_size: Decoder limit for newly created archives;
            reopened archives keep their persisted value.
        :param checkpoint_every: Write a fresh dynamic-table checkpoint at
            least every this many appends.
        :param busy_timeout: Seconds to wait for the cross-process writer lock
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
                if self._connection_id is not None:
                    conn.execute(
                        "INSERT INTO meta (key, value) VALUES (?, ?)",
                        ("connection_id", self._connection_id),
                    )
                conn.execute(
                    "INSERT INTO checkpoint "
                    "(id, seq, maxsize, resized, entries, max_header_list_size, max_allowed_table_size) "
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

    def _restore_state(self) -> Decoder:
        conn = self._require_conn()
        cp = conn.execute("SELECT * FROM checkpoint WHERE id = 1").fetchone()
        if cp is None:
            msg = "missing decoder checkpoint"
            raise ArchiveCorruptedError(msg)
        decoder = _restore_decoder(
            maxsize=cp["maxsize"],
            resized=bool(cp["resized"]),
            entries=cp["entries"],
            max_header_list_size=cp["max_header_list_size"],
            max_allowed_table_size=cp["max_allowed_table_size"],
        )
        checkpoint_seq = cp["seq"]
        rows = conn.execute(
            "SELECT seq, raw FROM blocks WHERE seq > ? ORDER BY seq",
            (checkpoint_seq,),
        ).fetchall()
        expected = checkpoint_seq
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
        meta_row = conn.execute("SELECT value FROM meta WHERE key = 'confirmed_prefix'").fetchone()
        if meta_row is None:  # pragma: no cover - writer always initializes the counter
            self._confirmed = expected
        else:
            self._confirmed = int(meta_row["value"])
            if self._confirmed < expected:
                msg = "confirmed prefix is behind the stored blocks"
                raise ArchiveCorruptedError(msg)
            if rows and expected != self._confirmed:
                # Defensive invariant: persisted rows are contiguous by construction.
                msg = "sequence gap detected while restoring archive"  # pragma: no cover
                raise ArchiveCorruptedError(msg)  # pragma: no cover
        # If blocks were pruned up to the checkpoint, replay had nothing to do
        # but the stored checkpoint already represents the decoder state.
        self._blocks_since_checkpoint = self._confirmed - checkpoint_seq
        return decoder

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
                        "INSERT INTO blocks (seq, n_headers, raw_len, digest, raw) VALUES (?, ?, ?, ?, ?)",
                        (seq, len(headers), len(raw), digest, raw),
                    )
                    conn.executemany(
                        "INSERT INTO headers (block_seq, ordinal, name, value, never_indexed) "
                        "VALUES (?, ?, ?, ?, ?)",
                        [
                            (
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
                        "UPDATE meta SET value = ? WHERE key = 'confirmed_prefix'",
                        (str(seq).encode("ascii"),),
                    )
                    if write_checkpoint:
                        conn.execute(
                            "UPDATE checkpoint SET seq = ?, maxsize = ?, resized = ?, entries = ?, "
                            "max_header_list_size = ?, max_allowed_table_size = ? WHERE id = 1",
                            (
                                seq,
                                maxsize,
                                resized,
                                entries,
                                decoder.max_header_list_size,
                                decoder.max_allowed_table_size,
                            ),
                        )
                        conn.execute("UPDATE blocks SET raw = NULL WHERE seq <= ?", (seq,))
            except sqlite3.Error as err:
                # The transaction rolled back; roll the in-memory decoder back
                # by rebuilding it from the persisted checkpoint plus replay.
                self._decoder = self._restore_state()
                msg = f"failed to commit block {seq}"
                raise ArchiveError(msg) from err

            self._confirmed = seq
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
                "INSERT OR REPLACE INTO failure (id, failed_seq, error_type, error_message) "
                "VALUES (1, ?, ?, ?)",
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
                "UPDATE checkpoint SET seq = ?, maxsize = ?, resized = ?, entries = ?, "
                "max_header_list_size = ?, max_allowed_table_size = ? WHERE id = 1",
                (
                    self._confirmed,
                    maxsize,
                    resized,
                    entries,
                    decoder.max_header_list_size,
                    decoder.max_allowed_table_size,
                ),
            )
            conn.execute("UPDATE blocks SET raw = NULL WHERE seq <= ?", (self._confirmed,))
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
        the dynamic-table checkpoint (their decoded headers, digests and
        ordering remain queryable), plus stale retention pins of crashed
        snapshots older than ``reap_pins_older_than`` seconds.

        If ``retain_before`` is given, decoded header rows and block records
        with smaller sequence numbers are also deleted -- but never below the
        earliest live pin, so every active snapshot keeps the full prefix it
        was opened on.  The number of blocks actually deleted is returned.

        The whole compaction is one transaction, so a process killed while it
        runs leaves either the old or the new state, never a partial one.
        """
        with self._process_lock:
            self._require_open()
            conn = self._require_conn()
            deleted = 0
            with conn:
                if reap_pins_older_than >= 0:
                    conn.execute(
                        "DELETE FROM pins WHERE created < ?",
                        (time.time() - reap_pins_older_than,),
                    )
                cp = conn.execute("SELECT seq FROM checkpoint WHERE id = 1").fetchone()
                checkpoint_seq = int(cp["seq"])
                # Compressed bytes at or before the checkpoint can never be
                # needed for decoder replay again.
                conn.execute("UPDATE blocks SET raw = NULL WHERE seq <= ?", (checkpoint_seq,))
                if retain_before is not None:
                    if retain_before < 1:
                        msg = "retain_before must be >= 1"
                        raise ValueError(msg)
                    # No registered pins means nothing is protected.
                    pin_row = conn.execute("SELECT MIN(pin_start) AS m FROM pins").fetchone()
                    min_pin = pin_row["m"]
                    limit = retain_before if min_pin is None else min(retain_before, min_pin)
                    cutoff = max(0, limit - 1)
                    if cutoff > 0:
                        conn.execute("DELETE FROM headers WHERE block_seq <= ?", (cutoff,))
                        cursor = conn.execute("DELETE FROM blocks WHERE seq <= ?", (cutoff,))
                        deleted = cursor.rowcount
            # Fold freed pages back; readers keep their own snapshot view.
            with contextlib.suppress(sqlite3.Error):
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            return deleted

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
