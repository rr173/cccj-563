"""
Streaming, fragment-tolerant export of HPACK header blocks.

A :class:`StreamingHeaderExporter` decodes one HTTP/2 connection's HPACK header
blocks without ever needing a whole compressed block (or a whole decompressed
header value) in memory at once.  Blocks are fed as iterators of byte
fragments; fragment boundaries may fall anywhere inside an HPACK
representation, including inside an integer, a length-prefixed string or a
Huffman code.

For every successfully decoded block the exporter writes a *new, standalone*
HPACK block at the caller-chosen destination path.  The exported block only
contains the header fields whose names the caller allowed (matched on the raw
bytes), re-encoded as literal fields without dynamic-table references, so a
fresh :class:`~hpack.Decoder` with an empty dynamic table can decode it
independently.  Field order, duplicates, the raw name/value bytes and the
never-indexed marking of the input are preserved.

A failed block (truncation, an invalid index, an illegal Huffman string, an
oversized header list, ...) never creates its destination file and never
changes the exporter's connection state: the same exporter can immediately be
given the re-captured, complete block, which is decoded against the HPACK
context as it stood after the last *successful* export.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from .exceptions import HPACKDecodingError, InvalidTableSizeError, OversizedHeaderListError
from .hpack import VARINT_MAX_LENGTH, encode_integer
from .huffman_table import HUFFMAN_COMPLETE, HUFFMAN_EMIT_SYMBOL, HUFFMAN_FAIL, HUFFMAN_TABLE
from .table import HeaderTable

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator  # pragma: no cover
    from typing import IO  # pragma: no cover

__all__ = [
    "StreamingHeaderError",
    "StreamingHeaderExporter",
]

#: Header values at most this long stay in memory; longer decoded values are
#: spooled to a temporary file so a single huge value cannot inflate RSS.
_IN_MEMORY_LIMIT = 64 * 1024

#: Chunk size used when copying a spooled value into the export file.
_SPOOL_COPY_CHUNK = 64 * 1024


class StreamingHeaderError(HPACKDecodingError):
    """
    A streamed header block could not be decoded or exported.

    This is an :class:`~hpack.HPACKDecodingError`, so existing error handling
    for malformed HPACK applies unchanged.  The exporter's connection state is
    left untouched and the destination path is guaranteed not to exist.
    """


@dataclass(frozen=True, slots=True)
class _ExportField:
    """One allowed header field awaiting serialization into the export file."""

    name: bytes
    never_indexed: bool
    value: bytes | None
    spool_path: str | None
    value_length: int


class _TruncatedError(Exception):
    """Internal: the fragment iterator ended in the middle of a representation."""

    def __init__(self) -> None:
        super().__init__("Truncated header block")


@dataclass
class _BlockContext:
    """Mutable per-block state threaded through the representation loop."""

    fields: list[_ExportField]
    spools: list[_ValueSpool]
    inflated_size: int = 0
    saw_header: bool = False


class _FragmentReader:
    """
    Pull-based byte reader over a one-shot iterator of byte fragments.

    Only the current fragment is retained; fragments are never joined.  A
    fragment's bytes are always *copied* into the caller's sink, so no
    reference to the input iterator's objects escapes and the caller remains
    free to reuse its fragment buffers.
    """

    def __init__(self, fragments: Iterable[bytes | bytearray | memoryview]) -> None:
        self._fragments: Iterator[bytes | bytearray | memoryview] = iter(fragments)
        self._current: bytes | bytearray | memoryview | None = None
        self._pos = 0

    def _advance(self) -> bool:
        """Move to the next non-empty fragment; return False at end of input."""
        for fragment in self._fragments:
            if not isinstance(fragment, (bytes, bytearray, memoryview)):
                msg = f"header block fragments must be bytes-like objects, got {type(fragment).__name__}"
                raise TypeError(msg)
            if fragment:
                self._current = fragment
                self._pos = 0
                return True
        self._current = None
        return False

    def _ensure_byte(self) -> bool:
        if self._current is not None and self._pos < len(self._current):
            return True
        return self._advance()

    def read_byte(self) -> int:
        """Read a single byte, raising :class:`_TruncatedError` past end of input."""
        if not self._ensure_byte():
            raise _TruncatedError
        current = cast("bytes | bytearray | memoryview", self._current)
        byte = int(current[self._pos])
        self._pos += 1
        return byte

    def read_integer(self, prefix_bits: int, first_byte: int) -> int:
        """
        Decode an HPACK variable-length integer whose first byte was already
        consumed with :meth:`read_byte`.
        """
        number: int = first_byte & ((2 ** prefix_bits) - 1)
        if number != (2 ** prefix_bits) - 1:
            return number
        shift = 0
        # Mirror Decoder.decode_integer exactly: the sanity bound is checked
        # before each continuation octet beyond the first is read.
        index = 1
        while True:
            if index > VARINT_MAX_LENGTH:
                msg = "Variable integer representation is too long"
                raise HPACKDecodingError(msg)
            next_byte = self.read_byte()
            index += 1
            if next_byte < 128:
                number += next_byte << shift
                return number
            number += (next_byte - 128) << shift
            shift += 7

    def read_length(self) -> tuple[int, bool]:
        """Read a 7-bit-prefixed string length and its Huffman marker bit."""
        first_byte = self.read_byte()
        return self.read_integer(7, first_byte), bool(first_byte & 0x80)

    def stream_bytes(self, length: int, sink: _Sink) -> None:
        """Stream exactly ``length`` still-encoded bytes into ``sink``."""
        remaining = length
        while remaining > 0:
            if not self._ensure_byte():
                raise _TruncatedError
            current = cast("bytes | bytearray | memoryview", self._current)
            chunk = bytes(current[self._pos : self._pos + remaining])
            sink.write(chunk)
            self._pos += len(chunk)
            remaining -= len(chunk)

    def read_exact(self, length: int) -> bytes:
        """Read exactly ``length`` bytes into a fresh ``bytes`` object."""
        parts: list[bytes] = []
        remaining = length
        while remaining > 0:
            if not self._ensure_byte():
                raise _TruncatedError
            current = cast("bytes | bytearray | memoryview", self._current)
            chunk = bytes(current[self._pos : self._pos + remaining])
            parts.append(chunk)
            self._pos += len(chunk)
            remaining -= len(chunk)
        return b"".join(parts)

    @property
    def at_end(self) -> bool:
        """Whether every fragment has been consumed."""
        if self._current is not None and self._pos < len(self._current):
            return False
        return not self._advance()


class _Sink:
    """Interface for consumers of still-encoded or decoded bytes."""

    def write(self, data: bytes) -> None:
        raise NotImplementedError  # pragma: no cover


class _NullSink(_Sink):
    """Discards bytes of fields the caller is not allowed to export."""

    __slots__ = ()

    def write(self, data: bytes) -> None:
        pass


class _HuffmanSink(_Sink):
    """Runs the incremental Huffman state machine, forwarding decoded bytes."""

    __slots__ = ("_decoder", "_out")

    def __init__(self, decoder: _StreamingHuffmanDecoder, out: _Sink) -> None:
        self._decoder = decoder
        self._out = out

    def write(self, data: bytes) -> None:
        self._decoder.feed(data, self._out)


class _StreamingHuffmanDecoder:
    """
    Incremental HPACK Huffman decoder.

    Unlike :func:`hpack.huffman_table.decode_huffman`, this never holds the
    encoded input or the decoded output as a whole: encoded bytes are fed in
    as they arrive and decoded symbols are pushed straight into a sink.
    """

    __slots__ = ("flags", "state")

    def __init__(self) -> None:
        self.state = 0
        self.flags = 0

    def feed(self, data: bytes, sink: _Sink) -> None:
        state = self.state
        flags = self.flags
        table = HUFFMAN_TABLE
        out = bytearray()
        for input_byte in data:
            index = (state * 16) + (input_byte >> 4)
            state, flags, output_byte = table[index]
            if flags & HUFFMAN_FAIL:
                msg = "Invalid Huffman string"
                raise HPACKDecodingError(msg)
            if flags & HUFFMAN_EMIT_SYMBOL:
                out.append(output_byte)

            index = (state * 16) + (input_byte & 0x0F)
            state, flags, output_byte = table[index]
            if flags & HUFFMAN_FAIL:
                msg = "Invalid Huffman string"
                raise HPACKDecodingError(msg)
            if flags & HUFFMAN_EMIT_SYMBOL:
                out.append(output_byte)
        self.state = state
        self.flags = flags
        if out:
            sink.write(bytes(out))

    def finish(self) -> None:
        if not (self.flags & HUFFMAN_COMPLETE):
            msg = "Incomplete Huffman string"
            raise HPACKDecodingError(msg)


class _ValueSpool(_Sink):
    """
    Buffers one decoded header value, spilling to a temporary file once it
    exceeds :data:`_IN_MEMORY_LIMIT` bytes so a huge value cannot inflate RSS.
    """

    __slots__ = ("_dir", "_file", "_length", "_memory", "_path")

    def __init__(self, spool_dir: str) -> None:
        self._dir = spool_dir
        self._memory = bytearray()
        self._file: IO[bytes] | None = None
        self._path: str | None = None
        self._length = 0

    @property
    def length(self) -> int:
        return self._length

    def write(self, data: bytes) -> None:
        self._length += len(data)
        if self._file is not None:
            self._file.write(data)
            return
        self._memory.extend(data)
        if len(self._memory) > _IN_MEMORY_LIMIT:
            fd, self._path = tempfile.mkstemp(prefix="hpack-value-", dir=self._dir)
            self._file = os.fdopen(fd, "wb")
            self._file.write(self._memory)
            self._memory = bytearray()

    def as_field(self, name: bytes, never_indexed: bool) -> _ExportField:
        if self._file is not None:
            self._file.flush()
            return _ExportField(name, never_indexed, None, self._path, self._length)
        return _ExportField(name, never_indexed, bytes(self._memory), None, self._length)

    def read_bytes(self) -> bytes:
        """Return the whole value (used when the field enters the table)."""
        if self._path is not None:
            if self._file is not None:
                self._file.flush()
            return Path(self._path).read_bytes()  # pragma: no cover - the handle is closed only by remove()
        return bytes(self._memory)

    def remove(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
        if self._path is not None:
            with contextlib.suppress(FileNotFoundError):
                Path(self._path).unlink()
            self._path = None


class StreamingHeaderExporter:
    """
    Streams one HTTP/2 connection's HPACK header blocks into standalone files.

    One exporter owns one connection's HPACK compression context: callers
    submit the connection's header blocks in their original order, and every
    block is decoded against the dynamic table left by the preceding ones,
    even when individual header fields are not among the names allowed for
    export.

    :param max_header_list_size: Maximum decompressed size (the RFC 7541
        ``32 + name length + value length`` sum over every field in a block,
        including fields that are not allowed for export) accepted for a single
        header block.  Exceeding it raises
        :class:`~hpack.OversizedHeaderListError`.
    :param allowed_names: Raw header names (exact byte match, no case folding
        or decoding) that may be written to an export file.  ``None`` allows
        every name; an empty iterable exports no fields (still producing an
        empty, valid export file).
    """

    def __init__(
        self,
        *,
        max_header_list_size: int = 64 * 1024,
        allowed_names: Iterable[bytes] | None = None,
    ) -> None:
        if max_header_list_size < 1:
            msg = "max_header_list_size must be >= 1"
            raise ValueError(msg)
        self.max_header_list_size = max_header_list_size
        self._allowed_names: frozenset[bytes] | None
        if allowed_names is None:
            self._allowed_names = None
        else:
            names: list[bytes] = []
            for name in allowed_names:
                if not isinstance(name, bytes):
                    msg = f"allowed header names must be bytes, got {type(name).__name__}"
                    raise TypeError(msg)
                names.append(name)
            self._allowed_names = frozenset(names)
        self.header_table = HeaderTable()
        self.max_allowed_table_size = self.header_table.maxsize

    def export_block(
        self,
        fragments: Iterable[bytes | bytearray | memoryview],
        destination: str | os.PathLike[str],
    ) -> int:
        """
        Decode one streamed header block and export its allowed fields.

        :param fragments: Iterator over the compressed block's bytes.  Each
            fragment is read once and fragment boundaries may fall anywhere.
        :param destination: Path of the export file to create.  It must not
            exist yet; the file appears only after the whole block has been
            decoded successfully.
        :returns: The number of allowed header fields written to the file.
        :raises StreamingHeaderError: If the block is malformed (truncated, an
            invalid table index, an illegal Huffman string, ...).  The
            destination path is not created and the connection state is
            unchanged.
        :raises OversizedHeaderListError: If the block's decompressed size
            exceeds ``max_header_list_size``.
        :raises TypeError: If ``fragments`` yields a non-bytes-like object.
        :raises FileExistsError: If ``destination`` already exists.
        """
        destination_path = Path(os.fspath(destination))
        if destination_path.exists():
            msg = f"export destination already exists: {destination_path}"
            raise FileExistsError(msg)
        destination_path.parent.mkdir(parents=True, exist_ok=True)

        reader = _FragmentReader(fragments)
        spool_dir = tempfile.mkdtemp(prefix="hpack-export-", dir=str(destination_path.parent))
        context = _BlockContext(fields=[], spools=[])

        # Snapshot the connection context so a failing block rolls back every
        # dynamic-table mutation it performed.
        maxsize, resized, entries = self.header_table.dynamic_state()
        max_allowed_table_size = self.max_allowed_table_size

        try:
            try:
                while not reader.at_end:
                    first_byte = reader.read_byte()
                    result = self._decode_representation(reader, first_byte, spool_dir, context.saw_header)
                    if result is None:
                        # A table-size update: no header field emitted.
                        continue
                    name, spool, never_indexed, should_index = result
                    # Track the spool immediately so the rollback below owns its
                    # cleanup even when the field itself fails validation.
                    context.spools.append(spool)
                    context.saw_header = True
                    exported = self._consume_field(name, spool, never_indexed, should_index, context)
                    if not exported:
                        # The field stays out of the export; release its spool
                        # and stop tracking it so success does not re-remove it.
                        spool.remove()
                        context.spools.pop()

                self._assert_valid_table_size()
            except _TruncatedError as err:
                raise StreamingHeaderError(str(err)) from err
        except BaseException:
            # Roll back every side effect: no partial export file, no spool
            # leaks, no connection-state mutation.
            self.header_table.restore_dynamic_state(maxsize, resized, entries)
            self.max_allowed_table_size = max_allowed_table_size
            for spool in context.spools:
                spool.remove()
            shutil.rmtree(spool_dir, ignore_errors=True)
            raise

        try:
            self._publish(context.fields, destination_path)
        finally:
            for spool in context.spools:
                spool.remove()
            shutil.rmtree(spool_dir, ignore_errors=True)
        return len(context.fields)

    def _decode_representation(
        self,
        reader: _FragmentReader,
        first_byte: int,
        spool_dir: str,
        saw_header: bool,
    ) -> tuple[bytes, _ValueSpool, bool, bool] | None:
        """Decode one HPACK representation starting at ``first_byte``."""
        if first_byte & 0x80:
            name, spool, never_indexed = self._decode_indexed(reader, first_byte, spool_dir)
            return name, spool, never_indexed, False
        if first_byte & 0x40:
            return self._decode_literal(reader, first_byte, should_index=True, spool_dir=spool_dir)
        if first_byte & 0x20:
            if saw_header:
                msg = "Table size update not at the start of the block"
                raise HPACKDecodingError(msg)
            self._update_encoding_context(reader, first_byte)
            return None
        return self._decode_literal(reader, first_byte, should_index=False, spool_dir=spool_dir)

    def _consume_field(
        self,
        name: bytes,
        spool: _ValueSpool,
        never_indexed: bool,
        should_index: bool,
        context: _BlockContext,
    ) -> bool:
        """
        Apply the header-list limit and connection table update.

        Returns whether the field was among the allowed export names.  A field
        that is not allowed is simply omitted; the caller releases its spool.
        """
        context.inflated_size += 32 + len(name) + spool.length
        if context.inflated_size > self.max_header_list_size:
            msg = f"A header list larger than {self.max_header_list_size} has been received"
            raise OversizedHeaderListError(msg)

        # Incremental-indexing literals update the connection's dynamic table
        # even when the field is not allowed for export.
        if should_index:
            self.header_table.add(name, spool.read_bytes())

        if not self._is_allowed(name):
            return False
        context.fields.append(spool.as_field(name, never_indexed))
        return True

    # -- HPACK representations ---------------------------------------------

    def _decode_indexed(
        self,
        reader: _FragmentReader,
        first_byte: int,
        spool_dir: str,
    ) -> tuple[bytes, _ValueSpool, bool]:
        index = reader.read_integer(7, first_byte)
        name, value = self.header_table.get_by_index(index)
        spool = _ValueSpool(spool_dir)
        spool.write(value)
        # Indexed representations only reference an existing table entry; they
        # never change the dynamic table, and table entries are always indexable.
        return name, spool, False

    def _decode_literal(
        self,
        reader: _FragmentReader,
        first_byte: int,
        *,
        should_index: bool,
        spool_dir: str,
    ) -> tuple[bytes, _ValueSpool, bool, bool]:
        if should_index:
            indexed_name = first_byte & 0x3F
            name_prefix_bits = 6
            never_indexed = False
        else:
            indexed_name = first_byte & 0x0F
            name_prefix_bits = 4
            never_indexed = bool(first_byte & 0x10)

        if indexed_name:
            index = reader.read_integer(name_prefix_bits, first_byte)
            name = self.header_table.get_by_index(index)[0]
        else:
            # Header names are short tokens; buffer the decoded bytes.
            name_sink = _ValueSpool(spool_dir)
            try:
                self._read_string(reader, name_sink)
                name = name_sink.read_bytes()
            finally:
                name_sink.remove()

        spool = _ValueSpool(spool_dir)
        try:
            self._read_string(reader, spool)
        except BaseException:
            spool.remove()
            raise
        return name, spool, never_indexed, should_index

    def _update_encoding_context(self, reader: _FragmentReader, first_byte: int) -> None:
        new_size = reader.read_integer(5, first_byte)
        if new_size > self.max_allowed_table_size:
            msg = "Encoder exceeded max allowable table size"
            raise InvalidTableSizeError(msg)
        self.header_table.maxsize = new_size

    def _assert_valid_table_size(self) -> None:
        if self.header_table.maxsize > self.max_allowed_table_size:
            msg = "Encoder did not shrink table size to within the max"
            raise InvalidTableSizeError(msg)

    # -- string handling ----------------------------------------------------

    @staticmethod
    def _read_string(reader: _FragmentReader, sink: _Sink) -> None:
        """Read one length-prefixed HPACK string into ``sink``."""
        length, huffman = reader.read_length()
        if huffman:
            huffman_decoder = _StreamingHuffmanDecoder()
            reader.stream_bytes(length, _HuffmanSink(huffman_decoder, sink))
            huffman_decoder.finish()
        else:
            reader.stream_bytes(length, sink)

    def _is_allowed(self, name: bytes) -> bool:
        return self._allowed_names is None or name in self._allowed_names

    # -- output -------------------------------------------------------------

    def _publish(self, fields: list[_ExportField], destination: Path) -> None:
        """Atomically write the standalone, reference-free HPACK block."""
        fd, tmp_name = tempfile.mkstemp(prefix=".hpack-export-", dir=str(destination.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                for field in fields:
                    self._write_literal(handle, field)
                handle.flush()
                os.fsync(handle.fileno())
            tmp_path.replace(destination)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                tmp_path.unlink()
            raise

    @staticmethod
    def _write_literal(handle: IO[bytes], field: _ExportField) -> None:
        # Literal without indexing (0x00) / never indexed (0x10), literal name
        # and literal value.  No dynamic-table references are emitted, so the
        # block decodes with a fresh, empty dynamic table.  Spooled values are
        # copied in fixed-size chunks so a huge value never materializes as one
        # bytes object.
        handle.write(b"\x10" if field.never_indexed else b"\x00")
        handle.write(bytes(encode_integer(len(field.name), 7)))
        handle.write(field.name)
        handle.write(bytes(encode_integer(field.value_length, 7)))
        if field.value is not None:
            handle.write(field.value)
            return
        spool_path = field.spool_path
        if spool_path is None:  # pragma: no cover - invariant of _ExportField
            msg = "spooled field lost its backing file"
            raise StreamingHeaderError(msg)
        with Path(spool_path).open("rb") as spool:
            shutil.copyfileobj(spool, handle, _SPOOL_COPY_CHUNK)
