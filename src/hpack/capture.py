"""
Multi-prefix interpretation of a partially captured HPACK stream.

A capture that starts in the middle of an HTTP/2 connection can be explained by
several possible *prefixes* (the HPACK block sequence from the start of the
connection), each leaving the dynamic table in a different state.  A
:class:`CaptureSession` keeps every candidate prefix's HPACK state side by
side and feeds the blocks captured afterwards one complete block at a time.

For every recorded block the session stores the distinct header lists the block
can decode to, together with the candidate prefixes that support each list.
When later blocks eliminate candidates, the stored judgements are revisited
automatically: querying an old block only returns the interpretations still
supported by a live prefix.

A block that fails under *every* candidate is rejected wholesale.  Even if some
candidate had already produced header fields halfway through the block, no
state changes and no block position is consumed; the same position keeps
waiting until a complete, valid block for it is fed to the same session.

Header field identity is preserved: every :class:`InterpretedField` keeps its
raw name and value bytes, its position inside the block, its ordinal among the
block's fields and its never-indexed marking.  Repeated fields are returned
one by one.
"""

from __future__ import annotations

from array import array
from collections.abc import Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .exceptions import (
    HPACKDecodingError,
    HPACKError,
    InvalidTableSizeError,
    OversizedHeaderListError,
)
from .hpack import DEFAULT_MAX_HEADER_LIST_SIZE, decode_integer
from .huffman_table import decode_huffman
from .struct import HeaderTuple, NeverIndexedHeaderTuple
from .table import HeaderTable, table_entry_size

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = [
    "BlockInterpretation",
    "BlockRejectedError",
    "CaptureError",
    "CaptureSession",
    "InterpretationGroup",
    "InterpretedField",
    "NoCompatiblePrefixesError",
    "PrefixDecodeError",
    "UnknownBlockError",
]

#: Upper bound on the number of candidate prefixes one session can hold;
#: candidate memberships are stored as unsigned 32-bit integer arrays.
_MAX_PREFIXES = 2**32 - 1


class CaptureError(HPACKError):
    """Base class for all multi-prefix capture errors."""


class PrefixDecodeError(CaptureError):
    """
    A candidate prefix claimed to be a valid HPACK sequence but failed to
    decode.  The prefix has not been registered; earlier and later prefixes are
    unaffected.
    """

    def __init__(self, prefix_id: Hashable, block_index: int, cause: BaseException) -> None:
        self.prefix_id = prefix_id
        self.block_index = block_index
        self.cause = cause
        super().__init__(
            f"prefix {prefix_id!r} is not a valid HPACK sequence: block {block_index} failed: {type(cause).__name__}: {cause}",
        )


class BlockRejectedError(CaptureError):
    """
    A captured block could not be decoded under any still-compatible prefix.

    The session state is left exactly as it was before the attempt: no prefix
    was eliminated, no block position was consumed and earlier judgements stay
    queryable.  A re-captured block for the same position can be fed next.

    :param position: The 1-based block position that keeps waiting for data.
    :param errors: Mapping of candidate prefix id to the
        ``(error_type_name, message)`` pair its decoder raised.
    """

    def __init__(self, position: int, errors: dict[Hashable, tuple[str, str]]) -> None:
        self.position = position
        self.errors = dict(errors)
        self.reasons: tuple[tuple[str, str], ...] = tuple(sorted(set(errors.values())))
        reason_text = "; ".join(f"{error_type}: {message}" for error_type, message in self.reasons)
        super().__init__(f"block {position} rejected by every candidate prefix: {reason_text}")


class NoCompatiblePrefixesError(CaptureError):
    """No candidate prefix remains compatible with the captured data."""


class UnknownBlockError(CaptureError):
    """A query referenced a block position that has not been recorded yet."""

    def __init__(self, position: int, recorded: int) -> None:
        self.position = position
        self.recorded = recorded
        super().__init__(f"block position {position} has no recorded interpretation (recorded blocks: {recorded})")


@dataclass(frozen=True, slots=True)
class InterpretedField:
    """
    One header field as decoded from a captured block.

    :param name: Raw field name bytes.
    :param value: Raw field value bytes.
    :param position: Byte offset of the field's first representation byte
        inside the compressed block.
    :param ordinal: Zero-based position of the field among the block's header
        fields, so repeated occurrences of the same field are returned
        separately.
    :param never_indexed: Whether the field was sent with the never-indexed
        (``0x10``) literal marking.
    """

    name: bytes
    value: bytes
    position: int
    ordinal: int
    never_indexed: bool

    def as_header_tuple(self) -> HeaderTuple:
        """Return the field as the library's standard header tuple type."""
        if self.never_indexed:
            return NeverIndexedHeaderTuple(self.name, self.value)
        return HeaderTuple(self.name, self.value)


@dataclass(frozen=True, slots=True)
class BlockInterpretation:
    """
    One distinct reading of a block: the ordered list of its header fields.

    Two candidate prefixes share an interpretation exactly when every field's
    raw bytes, ordering and never-indexed marking match.
    """

    fields: tuple[InterpretedField, ...]

    @property
    def headers(self) -> tuple[HeaderTuple, ...]:
        """The field list as ``HeaderTuple`` / ``NeverIndexedHeaderTuple``."""
        return tuple(field.as_header_tuple() for field in self.fields)


@dataclass(frozen=True, slots=True)
class InterpretationGroup:
    """
    One interpretation of a block plus the prefixes still supporting it.

    :param interpretation: The header list this group represents.
    :param prefixes: Candidate prefix ids that decode the block to this exact
        header list and remain compatible with every block recorded so far.
    """

    interpretation: BlockInterpretation
    prefixes: tuple[Hashable, ...]


@dataclass(slots=True)
class _RecordedBlock:
    """A block accepted by at least one prefix, with per-interpretation members."""

    raw: bytes
    interpretations: list[BlockInterpretation]
    members: list[array[int]]
    lookup: dict[BlockInterpretation, array[int]]


def _fresh_table(max_table_size: int) -> HeaderTable:
    """Build an empty dynamic table bounded by the session's table limit."""
    table = HeaderTable()
    table.maxsize = max_table_size
    return table


def _clone_table(table: HeaderTable) -> HeaderTable:
    """Deep-copy a dynamic table; the entry bytes themselves are shared."""
    maxsize, resized, entries = table.dynamic_state()
    clone = HeaderTable()
    clone.restore_dynamic_state(maxsize, resized, entries)
    return clone


class _BlockDecoder:
    """
    Decodes one complete HPACK block while tracking field positions.

    The decoding rules mirror :meth:`hpack.Decoder.decode` exactly (same
    representations, limits and error types).  The source table is never
    mutated: a clone carries the block's table updates, so a failure at any
    point leaves the caller's decoder state untouched.  Decoded name/value
    bytes are interned in the session-wide pool so identical bytes are shared
    across candidates.
    """

    __slots__ = (
        "data",
        "data_len",
        "fields",
        "inflated_size",
        "intern",
        "max_allowed_table_size",
        "max_header_list_size",
        "saw_header",
        "table",
    )

    def __init__(
        self,
        data: bytes,
        header_table: HeaderTable,
        *,
        max_header_list_size: int,
        max_allowed_table_size: int,
        intern: dict[bytes, bytes],
    ) -> None:
        self.data = data
        self.data_len = len(data)
        self.table = _clone_table(header_table)
        self.max_header_list_size = max_header_list_size
        self.max_allowed_table_size = max_allowed_table_size
        self.intern = intern
        self.fields: list[InterpretedField] = []
        self.inflated_size = 0
        self.saw_header = False

    def run(self) -> BlockInterpretation:
        """Decode the whole block and return its ordered field interpretation."""
        current_index = 0
        while current_index < self.data_len:
            field_start = current_index
            current = self.data[current_index]
            if current & 0x80:
                current_index = self._decode_indexed(current_index, field_start)
            elif current & 0x40:
                current_index = self._decode_literal(current_index, field_start, should_index=True)
            elif current & 0x20:
                current_index = self._decode_size_update(current_index)
            else:
                current_index = self._decode_literal(current_index, field_start, should_index=False)
        if self.table.maxsize > self.max_allowed_table_size:
            msg = "Encoder did not shrink table size to within the max"
            raise InvalidTableSizeError(msg)
        return BlockInterpretation(tuple(self.fields))

    def _interned(self, value: bytes) -> bytes:
        """Return the shared object for identical decoded bytes."""
        shared = self.intern.get(value)
        if shared is None:
            self.intern[value] = value
            return value
        return shared

    def _append_field(self, name: bytes, value: bytes, field_start: int, *, never_indexed: bool) -> None:
        """Record a decoded field and enforce the header-list size limit."""
        field = InterpretedField(
            name=name,
            value=value,
            position=field_start,
            ordinal=len(self.fields),
            never_indexed=never_indexed,
        )
        self.fields.append(field)
        self.saw_header = True
        self.inflated_size += table_entry_size(name, value)
        if self.inflated_size > self.max_header_list_size:
            msg = f"A header list larger than {self.max_header_list_size} has been received"
            raise OversizedHeaderListError(msg)

    def _decode_indexed(self, current_index: int, field_start: int) -> int:
        """Decode an indexed-header representation (section 6.1)."""
        index, consumed = decode_integer(self.data[current_index:], 7)
        name, value = self.table.get_by_index(index)
        self._append_field(name, value, field_start, never_indexed=False)
        return current_index + consumed

    def _decode_size_update(self, current_index: int) -> int:
        """Decode a dynamic-table size update, legal only before any header."""
        if self.saw_header:
            msg = "Table size update not at the start of the block"
            raise HPACKDecodingError(msg)
        new_size, consumed = decode_integer(self.data[current_index:], 5)
        if new_size > self.max_allowed_table_size:
            msg = "Encoder exceeded max allowable table size"
            raise InvalidTableSizeError(msg)
        self.table.maxsize = new_size
        return current_index + consumed

    def _decode_literal(self, current_index: int, field_start: int, *, should_index: bool) -> int:
        """Decode a literal header with or without incremental indexing."""
        current = self.data[current_index]
        if should_index:
            indexed_name = current & 0x3F
            name_prefix_bits = 6
            never_indexed = False
        else:
            indexed_name = current & 0x0F
            name_prefix_bits = 4
            never_indexed = bool(current & 0x10)

        total_consumed = 0
        if indexed_name:
            index, consumed = decode_integer(self.data[current_index:], name_prefix_bits)
            name = self.table.get_by_index(index)[0]
            total_consumed = consumed
        else:
            length, consumed = decode_integer(self.data[current_index + 1 :], 7)
            name_start = current_index + 1 + consumed
            name_end = name_start + length
            if name_end > self.data_len:
                msg = "Truncated header block"
                raise HPACKDecodingError(msg)
            name = self._interned(bytes(self.data[name_start:name_end]))
            if self.data[current_index + 1] & 0x80:
                name = self._interned(decode_huffman(name))
            total_consumed = 1 + consumed + length

        value_length_offset = current_index + total_consumed
        length, consumed = decode_integer(self.data[value_length_offset:], 7)
        value_start = value_length_offset + consumed
        value_end = value_start + length
        if value_end > self.data_len:
            msg = "Truncated header block"
            raise HPACKDecodingError(msg)
        value = self._interned(bytes(self.data[value_start:value_end]))
        if self.data[value_length_offset] & 0x80:
            value = self._interned(decode_huffman(value))
        total_consumed += consumed + length

        self._append_field(name, value, field_start, never_indexed=never_indexed)
        if should_index:
            self.table.add(name, value)
        return current_index + total_consumed


def _decode_block(
    data: bytes,
    header_table: HeaderTable,
    *,
    max_header_list_size: int,
    max_allowed_table_size: int,
    intern: dict[bytes, bytes],
) -> tuple[HeaderTable, BlockInterpretation]:
    """Decode one block against a snapshot table, returning the new table too."""
    decoder = _BlockDecoder(
        data,
        header_table,
        max_header_list_size=max_header_list_size,
        max_allowed_table_size=max_allowed_table_size,
        intern=intern,
    )
    interpretation = decoder.run()
    return decoder.table, interpretation


class CaptureSession:
    """
    Judges captured HPACK blocks against several candidate prefixes at once.

    Candidate prefixes are delivered on demand with :meth:`add_prefix`, each
    one a sequence of complete, legal HPACK blocks from the connection start.
    Afterwards, captured blocks arrive in capture order through
    :meth:`feed_block`, one complete block per call.  After every call
    :attr:`compatible_prefixes` lists the prefixes still consistent with *all*
    recorded data, and :meth:`query_block` revisits any recorded block's
    current interpretation groups.

    :param max_table_size: Shared HPACK dynamic-table size limit applied to
        every candidate decoder and every subsequent block.
    :param max_header_list_size: Shared decompressed header-list size limit
        for a single block, measured as the RFC 7541 entry-size sum.
    """

    def __init__(
        self,
        *,
        max_table_size: int = 16 * 1024,
        max_header_list_size: int = DEFAULT_MAX_HEADER_LIST_SIZE,
    ) -> None:
        if max_table_size < 0:
            msg = "max_table_size must be >= 0"
            raise ValueError(msg)
        if max_header_list_size < 1:
            msg = "max_header_list_size must be >= 1"
            raise ValueError(msg)
        self.max_table_size = max_table_size
        self.max_header_list_size = max_header_list_size

        # Candidate bookkeeping: stable integer indices back the compact
        # unsigned-int membership arrays stored per interpretation.
        self._id_to_index: dict[Hashable, int] = {}
        self._index_to_id: list[Hashable] = []
        self._states: list[HeaderTable | None] = []
        self._alive: set[int] = set()

        # One interning pool per session: identical name/value bytes are held
        # once no matter how many candidate tables or field lists reference
        # them, which keeps the 4,096-prefix scale within the RSS budget.
        self._strings: dict[bytes, bytes] = {}

        self._blocks: list[_RecordedBlock] = []

    # -- properties --------------------------------------------------------

    @property
    def compatible_prefixes(self) -> tuple[Hashable, ...]:
        """Ids of prefixes still compatible with every recorded block."""
        return tuple(self._index_to_id[index] for index in sorted(self._alive))

    @property
    def recorded_block_count(self) -> int:
        """Number of block positions successfully recorded so far."""
        return len(self._blocks)

    @property
    def pending_position(self) -> int:
        """1-based position the next :meth:`feed_block` call fills."""
        return len(self._blocks) + 1

    def __len__(self) -> int:
        return len(self._blocks)

    # -- prefix management -------------------------------------------------

    def add_prefix(
        self,
        prefix_id: Hashable,
        blocks: Iterable[bytes | bytearray | memoryview],
    ) -> bool:
        """
        Register one candidate prefix.

        The prefix's blocks are decoded from an empty dynamic table in order,
        applying the session's shared table and header-list limits.  A prefix
        that is not itself a legal HPACK sequence raises
        :class:`PrefixDecodeError` and is not registered.

        A prefix delivered after some captured blocks were already recorded is
        replayed against all of them.  If it cannot decode a recorded block it
        is simply not among the compatible prefixes (the method returns
        ``False``); otherwise it joins the live candidates (``True``) and
        becomes visible in every block's interpretation groups, including
        newly discovered readings of older blocks.

        :param prefix_id: Any hashable identifier unique within the session.
        :param blocks: Ordered, complete HPACK blocks from connection start.
        :returns: Whether the prefix stays compatible with all recorded data.
        """
        if not isinstance(prefix_id, Hashable):
            msg = f"prefix id must be hashable, got {type(prefix_id).__name__}"
            raise TypeError(msg)
        if prefix_id in self._id_to_index:
            msg = f"duplicate candidate prefix id: {prefix_id!r}"
            raise ValueError(msg)
        if len(self._index_to_id) >= _MAX_PREFIXES:  # pragma: no cover - defensive bound
            msg = "session cannot hold more than 2**32 - 1 candidate prefixes"
            raise OverflowError(msg)

        table = _fresh_table(self.max_table_size)
        for block_index, block in enumerate(blocks):
            if not isinstance(block, (bytes, bytearray, memoryview)):
                msg = f"prefix blocks must be bytes-like, got {type(block).__name__}"
                raise TypeError(msg)
            try:
                table, _ = self._decode(table, bytes(block))
            except HPACKError as err:
                raise PrefixDecodeError(prefix_id, block_index, err) from err

        candidate_index = len(self._index_to_id)
        # Replay every recorded block.  A failure means this prefix is
        # incompatible with the capture; it is registered as eliminated and
        # never appears in a group.  Success also tells us which interpretation
        # of each historical block the new prefix supports.
        historical: list[BlockInterpretation] = []
        for recorded in self._blocks:
            try:
                table, interpretation = self._decode(table, recorded.raw)
            except HPACKError:
                self._id_to_index[prefix_id] = candidate_index
                self._index_to_id.append(prefix_id)
                self._states.append(None)
                return False
            historical.append(interpretation)

        self._id_to_index[prefix_id] = candidate_index
        self._index_to_id.append(prefix_id)
        self._states.append(table)
        self._alive.add(candidate_index)
        for recorded, interpretation in zip(self._blocks, historical, strict=True):
            self._join_group(recorded, interpretation, candidate_index)
        return True

    # -- block ingestion ---------------------------------------------------

    def feed_block(self, data: bytes | bytearray | memoryview) -> int:
        """
        Try one complete captured block under every compatible prefix.

        Prefixes that decode the whole block survive and carry their dynamic
        table updates forward; prefixes that fail are eliminated.  Surviving
        prefixes producing the same header list share one interpretation
        group.

        If every prefix fails, :class:`BlockRejectedError` reports the waiting
        position and each prefix's decode reason.  No state changes, no
        position is consumed and the corrected bytes for the same position can
        be fed next.

        :returns: The 1-based position assigned to the accepted block.
        """
        if not isinstance(data, (bytes, bytearray, memoryview)):
            msg = f"header block must be bytes-like, got {type(data).__name__}"
            raise TypeError(msg)
        if not self._alive:
            msg = "no candidate prefix remains compatible; cannot judge further blocks"
            raise NoCompatiblePrefixesError(msg)

        raw = bytes(data)
        position = self.pending_position
        survivors: dict[int, tuple[HeaderTable, BlockInterpretation]] = {}
        errors: dict[Hashable, tuple[str, str]] = {}

        for candidate_index in sorted(self._alive):
            table = self._states[candidate_index]
            if table is None:  # pragma: no cover - invariant: live candidates carry state
                msg = "internal error: live candidate is missing decoder state"
                raise CaptureError(msg)
            try:
                new_table, interpretation = self._decode(table, raw)
            except HPACKError as err:
                errors[self._index_to_id[candidate_index]] = (type(err).__name__, str(err))
                continue
            survivors[candidate_index] = (new_table, interpretation)

        if not survivors:
            # Total failure: every cloned table is discarded and the session
            # stays exactly as it was before this attempt.
            raise BlockRejectedError(position, errors)

        recorded = _RecordedBlock(raw=raw, interpretations=[], members=[], lookup={})
        for candidate_index, (new_table, interpretation) in survivors.items():
            self._states[candidate_index] = new_table
            self._join_group(recorded, interpretation, candidate_index)

        eliminated = self._alive.difference(survivors)
        self._alive = set(survivors)
        self._blocks.append(recorded)
        for gone in eliminated:
            # Eliminated prefixes keep no decoder state; their historical
            # memberships are filtered out lazily at query time.
            self._states[gone] = None
        return position

    # -- queries -----------------------------------------------------------

    def query_block(self, position: int) -> tuple[InterpretationGroup, ...]:
        """
        Return the still-valid interpretation groups of a recorded block.

        Groups whose last supporting prefix was eliminated by a later block no
        longer appear, and every returned group only lists prefixes compatible
        with the whole capture so far.  Positions are 1-based and correspond to
        the numbers :meth:`feed_block` returns; rejected blocks never consume
        one.

        :raises UnknownBlockError: If no block was recorded at ``position``.
        """
        if position < 1 or position > len(self._blocks):
            raise UnknownBlockError(position, len(self._blocks))
        recorded = self._blocks[position - 1]
        groups: list[InterpretationGroup] = []
        for interpretation, members in zip(recorded.interpretations, recorded.members, strict=True):
            prefixes = tuple(self._index_to_id[index] for index in members if index in self._alive)
            if prefixes:
                groups.append(InterpretationGroup(interpretation=interpretation, prefixes=prefixes))
        return tuple(groups)

    def query_all(self) -> tuple[tuple[InterpretationGroup, ...], ...]:
        """Return the current groups of every recorded block, in position order."""
        return tuple(self.query_block(position) for position in range(1, len(self._blocks) + 1))

    # -- internals ---------------------------------------------------------

    def _decode(
        self,
        table: HeaderTable,
        raw: bytes,
    ) -> tuple[HeaderTable, BlockInterpretation]:
        """Run one block decode with the session's shared limits and pool."""
        return _decode_block(
            raw,
            table,
            max_header_list_size=self.max_header_list_size,
            max_allowed_table_size=self.max_table_size,
            intern=self._strings,
        )

    def _join_group(
        self,
        recorded: _RecordedBlock,
        interpretation: BlockInterpretation,
        candidate_index: int,
    ) -> None:
        """Attach a candidate to the matching interpretation group, creating it."""
        members = recorded.lookup.get(interpretation)
        if members is None:
            members = array("I")
            recorded.lookup[interpretation] = members
            recorded.interpretations.append(interpretation)
            recorded.members.append(members)
        members.append(candidate_index)
