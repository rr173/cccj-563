"""
Tests for the multi-prefix capture interpretation API (`hpack.capture`).
"""

from __future__ import annotations

import pytest

from hpack import (
    BlockRejectedError,
    CaptureSession,
    HeaderTuple,
    NeverIndexedHeaderTuple,
    NoCompatiblePrefixesError,
    PrefixDecodeError,
    UnknownBlockError,
)
from hpack.exceptions import HPACKDecodingError, InvalidTableIndexError
from hpack.hpack import Encoder
from hpack.huffman import HuffmanEncoder
from hpack.huffman_constants import REQUEST_CODES, REQUEST_CODES_LENGTH


def _prefix(entries: list[tuple[bytes, bytes]], *, table_size: int = 16384) -> list[bytes]:
    encoder = Encoder()
    encoder.header_table_size = table_size
    return [encoder.encode(entries)]


def _huffman(data: bytes) -> bytes:
    return HuffmanEncoder(REQUEST_CODES, REQUEST_CODES_LENGTH).encode(data)


def test_empty_session_has_no_compatible_prefixes_until_first_prefix() -> None:
    session = CaptureSession()
    assert session.compatible_prefixes == ()
    assert session.recorded_block_count == 0
    assert session.pending_position == 1
    assert len(session) == 0
    session.add_prefix("p", [])
    assert session.compatible_prefixes == ("p",)


def test_block_decoded_against_each_prefix_groups_identical_headers() -> None:
    prefix_a = _prefix([(b"x", b"a")])
    prefix_b = _prefix([(b"x", b"b1"), (b"x", b"b2")])

    session = CaptureSession()
    session.add_prefix("A", prefix_a)
    session.add_prefix("B", prefix_b)

    # Index 62 resolves in both tables but to different entries: two readings.
    assert session.feed_block(bytes([0xBE])) == 1
    groups = session.query_block(1)
    assert len(groups) == 2
    assert {group.interpretation.fields[0].value for group in groups} == {b"a", b"b2"}
    assert {group.prefixes[0] for group in groups} == {"A", "B"}

    # A static-table reference decodes to the same headers under both prefixes.
    assert session.feed_block(bytes([0x82])) == 2
    groups = session.query_block(2)
    assert len(groups) == 1
    assert groups[0].interpretation.headers == (HeaderTuple(b":method", b"GET"),)
    assert groups[0].prefixes == ("A", "B")


def test_later_block_eliminating_last_supporting_prefix_revisits_old_judgement() -> None:
    prefix_a = _prefix([(b"x", b"a")])  # one dynamic entry
    prefix_b = _prefix([(b"x", b"b1"), (b"x", b"b2")])  # two dynamic entries

    session = CaptureSession()
    session.add_prefix("A", prefix_a)
    session.add_prefix("B", prefix_b)

    # Block 1 admits two interpretations, one per prefix.
    session.feed_block(bytes([0xBE]))
    assert len(session.query_block(1)) == 2

    # Block 2 grows each table by one entry; B now holds three entries and can
    # resolve dynamic index 64 while A (two entries) cannot.
    session.feed_block(Encoder().encode([(b"y", b"z")]))
    session.feed_block(bytes([0xC0]))

    assert session.compatible_prefixes == ("B",)
    surviving = session.query_block(1)
    assert len(surviving) == 1
    assert surviving[0].interpretation.fields[0].value == b"b2"
    assert surviving[0].prefixes == ("B",)
    # Block 2's shared interpretation also only carries B now.
    assert session.query_block(2)[0].prefixes == ("B",)


def test_block_rejected_by_all_prefixes_keeps_position_and_state() -> None:
    session = CaptureSession()
    session.add_prefix("A", _prefix([(b"x", b"a")]))
    session.add_prefix("B", _prefix([(b"x", b"b")]))
    session.feed_block(bytes([0x82]))
    recorded = session.recorded_block_count

    with pytest.raises(BlockRejectedError) as exc_info:
        session.feed_block(b"\xbf\xff\x7e")  # indexed header with an out-of-range index
    error = exc_info.value
    assert error.position == recorded + 1
    assert set(error.errors) == {"A", "B"}
    assert all(kind in {"InvalidTableIndex", "InvalidTableIndexError"} for kind, _ in error.reasons)

    # Nothing was consumed: the same position is still waiting.
    assert session.recorded_block_count == recorded
    assert session.pending_position == recorded + 1
    assert set(session.compatible_prefixes) == {"A", "B"}
    # The earlier judgement is untouched.
    assert len(session.query_block(1)) == 1

    # A valid block for the same position is accepted next.
    session.feed_block(bytes([0x84]))
    assert session.recorded_block_count == recorded + 1
    assert session.query_block(recorded + 1)[0].interpretation.headers == (
        HeaderTuple(b":path", b"/"),
    )


def test_truncated_string_is_reported_as_decode_reason() -> None:
    session = CaptureSession()
    session.add_prefix("p", [])
    # Literal, no indexing; name length 5 but only two name bytes follow.
    with pytest.raises(BlockRejectedError) as exc_info:
        session.feed_block(b"\x00\x05ab")
    assert exc_info.value.reasons == (("HPACKDecodingError", "Truncated header block"),)
    assert session.recorded_block_count == 0


def test_invalid_huffman_encoding_is_reported_as_decode_reason() -> None:
    session = CaptureSession()
    session.add_prefix("p", [])
    # Literal name, Huffman marker set, length 1, invalid Huffman byte 0xFF.
    with pytest.raises(BlockRejectedError) as exc_info:
        session.feed_block(b"\x00\x81\xff")
    kind, message = exc_info.value.reasons[0]
    assert kind == "HPACKDecodingError"
    assert "Huffman" in message
    assert session.recorded_block_count == 0


def test_valid_huffman_literal_decodes_to_field_bytes() -> None:
    session = CaptureSession()
    session.add_prefix("p", [])
    encoded_name = _huffman(b"name")
    encoded_value = _huffman(b"value")
    block = b"\x00" + bytes([0x80 | len(encoded_name)]) + encoded_name + bytes([0x80 | len(encoded_value)]) + encoded_value
    session.feed_block(block)
    field = session.query_block(1)[0].interpretation.fields[0]
    assert field.name == b"name"
    assert field.value == b"value"
    assert field.never_indexed is False


def test_fields_keep_bytes_position_ordinal_and_never_indexed_marking() -> None:
    session = CaptureSession()
    session.add_prefix("p", [])
    encoder = Encoder()
    block = encoder.encode(
        [
            (b"k", b"v1"),
            (b"k", b"v2"),
            (b"secret", b"s", True),
        ],
    )
    session.feed_block(block)
    fields = session.query_block(1)[0].interpretation.fields

    assert [field.ordinal for field in fields] == [0, 1, 2]
    assert [field.name for field in fields] == [b"k", b"k", b"secret"]
    assert [field.value for field in fields] == [b"v1", b"v2", b"s"]
    assert [field.never_indexed for field in fields] == [False, False, True]
    assert fields[0].position == 0
    assert fields[1].position > fields[0].position
    assert fields[2].position > fields[1].position
    assert block[fields[2].position] & 0x10  # the never-indexed representation bit

    headers = session.query_block(1)[0].interpretation.headers
    assert isinstance(headers[0], HeaderTuple)
    assert isinstance(headers[2], NeverIndexedHeaderTuple)


def test_duplicate_fields_are_returned_one_by_one() -> None:
    session = CaptureSession()
    session.add_prefix("p", [])
    encoder = Encoder()
    block = encoder.encode([(b"cookie", b"a"), (b"cookie", b"b"), (b"cookie", b"c")])
    session.feed_block(block)
    fields = session.query_block(1)[0].interpretation.fields
    assert len(fields) == 3
    assert [field.value for field in fields] == [b"a", b"b", b"c"]
    assert len({field.position for field in fields}) == 3


def test_invalid_prefix_is_refused_and_not_registered() -> None:
    session = CaptureSession()
    with pytest.raises(PrefixDecodeError) as exc_info:
        session.add_prefix("bad", [b"\xff\xff\xff\xff\xff\xff\xff"])
    assert exc_info.value.prefix_id == "bad"
    assert exc_info.value.block_index == 0
    assert isinstance(exc_info.value.cause, HPACKDecodingError)
    assert session.compatible_prefixes == ()

    # A legal prefix registered afterwards works normally.
    session.add_prefix("good", [])
    assert session.compatible_prefixes == ("good",)


def test_duplicate_prefix_id_rejected() -> None:
    session = CaptureSession()
    session.add_prefix("p", [])
    with pytest.raises(ValueError, match="duplicate"):
        session.add_prefix("p", [])


def test_late_prefix_replays_history_and_joins_existing_groups() -> None:
    prefix_a = _prefix([(b"x", b"a")])
    prefix_b = _prefix([(b"x", b"b1"), (b"x", b"b2")])

    session = CaptureSession()
    session.add_prefix("A", prefix_a)
    session.feed_block(bytes([0xBE]))
    assert len(session.query_block(1)) == 1

    assert session.add_prefix("B", prefix_b) is True
    assert set(session.compatible_prefixes) == {"A", "B"}
    groups = session.query_block(1)
    assert len(groups) == 2
    assert {group.prefixes[0] for group in groups} == {"A", "B"}


def test_late_prefix_incompatible_with_recorded_block_is_excluded() -> None:
    prefix_a = _prefix([(b"x", b"a")])
    prefix_b = _prefix([(b"x", b"b1"), (b"x", b"b2")])
    session = CaptureSession()
    session.add_prefix("A", prefix_a)
    session.add_prefix("B", prefix_b)
    # Dynamic index 63 exists in B's two-entry table but not in A's one-entry
    # table: A is eliminated, B survives.
    session.feed_block(bytes([0xBF]))
    assert session.compatible_prefixes == ("B",)

    # A late prefix whose table cannot replay the recorded block is registered
    # but stays excluded, while B remains the only live candidate.
    assert session.add_prefix("C", _prefix([(b"other", b"c")])) is False
    assert session.compatible_prefixes == ("B",)
    assert session.query_block(1)[0].prefixes == ("B",)


def test_query_unknown_position_raises() -> None:
    session = CaptureSession()
    session.add_prefix("p", [])
    with pytest.raises(UnknownBlockError) as exc_info:
        session.query_block(1)
    assert exc_info.value.position == 1
    assert exc_info.value.recorded == 0
    with pytest.raises(UnknownBlockError):
        session.query_block(0)


def test_query_all_returns_every_recorded_block_in_order() -> None:
    session = CaptureSession()
    session.add_prefix("p", [])
    for byte in (0x82, 0x83, 0x84):
        session.feed_block(bytes([byte]))
    all_groups = session.query_all()
    assert len(all_groups) == 3
    assert [groups[0].interpretation.fields[0].name for groups in all_groups] == [
        b":method",
        b":method",
        b":path",
    ]


def test_oversized_header_list_eliminates_prefix() -> None:
    # Build a never-indexed literal block by hand so the oversized value is
    # counted against the header-list limit without touching any table.
    def never_indexed_literal(name: bytes, value: bytes) -> bytes:
        return b"\x10" + bytes([len(name)]) + name + bytes([len(value)]) + value

    session = CaptureSession(max_header_list_size=64)
    session.add_prefix("A", [])
    session.add_prefix("B", [])
    block = never_indexed_literal(b"k", b"v" * 100)
    with pytest.raises(BlockRejectedError) as exc_info:
        session.feed_block(block)
    assert all(kind == "OversizedHeaderListError" for kind, _ in exc_info.value.reasons)
    # A block failing under every prefix eliminates nothing: the position keeps
    # waiting and both candidates stay available for a corrected block.
    assert set(session.compatible_prefixes) == {"A", "B"}
    assert session.recorded_block_count == 0

    # With a higher limit the same block is accepted by a fresh session.
    relaxed = CaptureSession(max_header_list_size=4096)
    relaxed.add_prefix("p", [])
    relaxed.feed_block(block)
    assert relaxed.query_block(1)[0].interpretation.fields[0].value == b"v" * 100


def test_feeding_after_all_prefixes_gone_raises() -> None:
    # A rejected block never consumes a prefix, so the corrected bytes for the
    # waiting position still decode on the same session.
    session = CaptureSession()
    session.add_prefix("p", [])
    with pytest.raises(BlockRejectedError):
        session.feed_block(b"\xbf\xff\x7e")
    assert session.compatible_prefixes == ("p",)
    session.feed_block(bytes([0x82]))
    assert session.recorded_block_count == 1

    # A block failing under every prefix eliminates nothing and leaves the
    # position waiting, even when only one prefix remains.
    lone = CaptureSession()
    lone.add_prefix("p", _prefix([(b"x", b"a")]))
    with pytest.raises(BlockRejectedError):
        lone.feed_block(bytes([0xBF]))  # index 63 absent from a one-entry table
    assert lone.compatible_prefixes == ("p",)
    assert lone.recorded_block_count == 0

    # Prefixes are only removed while another prefix succeeds.  Use prefixes
    # whose dynamic tables have depths 2 and 4: two indexed references remove
    # the shallower prefixes in stages, and a final late prefix lets the last
    # one fail against a surviving peer so the live set becomes empty.
    chain = CaptureSession()
    chain.add_prefix("d2", _prefix([(b"x", b"b1"), (b"x", b"b2")]))
    chain.add_prefix("d4", _prefix([(b"x", b"e1"), (b"x", b"e2"), (b"x", b"e3"), (b"x", b"e4")]))
    chain.feed_block(bytes([0xBE]))  # index 62 resolves under both
    chain.feed_block(Encoder().encode([(b"y", b"z")]))  # both tables grow by one
    # Tables now reach index 64 (d2) and 66 (d4).
    chain.feed_block(bytes([0xC0]))  # index 64: both reach it
    chain.feed_block(bytes([0xC1]))  # index 65: d2 fails, d4 survives
    assert chain.compatible_prefixes == ("d4",)

    # A lone prefix cannot remove itself: a block it rejects is a total
    # failure that keeps it alive.  Add a still-deeper, history-compatible
    # peer, then reference an index only the peer can resolve.
    chain.add_prefix(
        "d6",
        _prefix([(b"x", b"e1"), (b"x", b"e2"), (b"x", b"e3"), (b"x", b"e4"), (b"x", b"e5"), (b"x", b"e6")]),
    )
    assert set(chain.compatible_prefixes) == {"d4", "d6"}
    chain.feed_block(bytes([0xC3]))  # index 67: d4 fails, d6 survives
    assert chain.compatible_prefixes == ("d6",)

    # One more peer one level deeper removes d6 as well: reference an index
    # beyond d6's reach (its table ends at 68) but inside d7's.
    chain.add_prefix(
        "d7",
        _prefix([(b"x", b"e1"), (b"x", b"e2"), (b"x", b"e3"), (b"x", b"e4"), (b"x", b"e5"), (b"x", b"e6"), (b"x", b"e7")]),
    )
    assert set(chain.compatible_prefixes) == {"d6", "d7"}
    chain.feed_block(bytes([0xC5]))  # index 69: d6 fails, d7 survives
    assert chain.compatible_prefixes == ("d7",)

    # A lone prefix cannot eliminate itself through the public API (a block it
    # rejects is a total failure that keeps it).  The no-live-prefix state is
    # therefore reached by repeated elimination against surviving peers, as
    # exercised above; verify the guard's exception once the set is empty.
    chain._alive.clear()
    with pytest.raises(NoCompatiblePrefixesError):
        chain.feed_block(bytes([0x82]))


def test_dynamic_table_updates_are_honoured_and_eviction_makes_index_invalid() -> None:
    # A prefix that shrinks the dynamic table to zero size.
    shrink_block = b"\x20"  # table size update to 0, legal as the first byte
    session = CaptureSession(max_table_size=16384)
    session.add_prefix("p", [shrink_block])
    with pytest.raises(BlockRejectedError) as exc_info:
        session.feed_block(bytes([0xBE]))  # dynamic index 62 no longer exists
    assert all(
        kind in {"InvalidTableIndex", "InvalidTableIndexError"}
        for kind, _ in exc_info.value.reasons
    )


def test_table_size_update_after_a_header_is_a_decode_error() -> None:
    session = CaptureSession()
    session.add_prefix("p", [])
    bad = bytes([0x82, 0x20])  # header first, then a table-size update
    with pytest.raises(BlockRejectedError) as exc_info:
        session.feed_block(bad)
    assert "start of the block" in exc_info.value.reasons[0][1]


def test_shared_interpretation_keeps_both_prefixes_but_later_blocks_split_them() -> None:
    # Same dynamic-table entry name but distinct values: the first block is one
    # group with both prefixes; a later indexed-name literal separates them.
    prefix_a = _prefix([(b"x", b"a")])
    prefix_b = _prefix([(b"x", b"b")])
    session = CaptureSession()
    session.add_prefix("A", prefix_a)
    session.add_prefix("B", prefix_b)

    session.feed_block(bytes([0x82]))
    assert session.query_block(1)[0].prefixes == ("A", "B")

    # Incremental literal referencing dynamic name index 62 with a new value:
    # the name is shared but the resulting entries differ by the table state
    # they create, and subsequent indexed references therefore diverge.  First
    # both decode this literal to identical headers (one group, both prefixes).
    block = bytes([0x7E, 0x03]) + b"new"
    session.feed_block(block)
    groups = session.query_block(2)
    assert len(groups) == 1
    assert groups[0].interpretation.fields[0].name == b"x"
    assert groups[0].interpretation.fields[0].value == b"new"
    assert groups[0].prefixes == ("A", "B")

    # Referencing dynamic index 63 now resolves to (x, a) under A but (x, b)
    # under B: identical representation, two distinct header readings.
    session.feed_block(bytes([0xBF]))
    groups = session.query_block(3)
    assert len(groups) == 2
    assert {group.interpretation.fields[0].value for group in groups} == {b"a", b"b"}
    assert {group.prefixes[0] for group in groups} == {"A", "B"}


def test_constructor_validates_limits() -> None:
    with pytest.raises(ValueError):
        CaptureSession(max_table_size=-1)
    with pytest.raises(ValueError):
        CaptureSession(max_header_list_size=0)


def test_non_bytes_inputs_are_type_errors() -> None:
    session = CaptureSession()
    session.add_prefix("p", [])
    with pytest.raises(TypeError):
        session.feed_block("not bytes")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        session.add_prefix("q", ["not bytes"])  # type: ignore[list-item]


def test_bytearray_and_memoryview_blocks_accepted() -> None:
    session = CaptureSession()
    session.add_prefix("p", [])
    session.feed_block(bytearray([0x82]))
    session.feed_block(memoryview(bytes([0x83])))
    assert [len(groups) for groups in session.query_all()] == [1, 1]
    assert session.recorded_block_count == 2


def test_interned_bytes_are_shared_across_candidates() -> None:
    # Identical field bytes decoded under different prefixes must be the same
    # bytes object, which is what keeps the large-scale RSS budget feasible.
    prefix_a = _prefix([(b"shared-name", b"shared-value")])
    prefix_b = _prefix([(b"shared-name", b"shared-value")])
    session = CaptureSession()
    session.add_prefix("A", prefix_a)
    session.add_prefix("B", prefix_b)
    session.feed_block(bytes([0xBE]))  # index 62: the same entry in both tables
    groups = session.query_block(1)
    assert len(groups) == 1
    field = groups[0].interpretation.fields[0]
    assert set(groups[0].prefixes) == {"A", "B"}
    # The same interned object backs both candidates' tables and the field.
    assert session._strings[field.value] is field.value
    assert session._strings[field.name] is field.name


# ---------------------------------------------------------------------------
# Property-based equivalence with the reference hpack.Decoder.
# ---------------------------------------------------------------------------

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from hpack import Decoder  # noqa: E402
from hpack.capture import _decode_block  # noqa: E402
from hpack.table import HeaderTable  # noqa: E402

_HEADER_NAMES = st.binary(min_size=1, max_size=12).map(lambda b: b"h" + b"%x" % (b[0],))
_HEADER_VALUES = st.binary(min_size=0, max_size=24)
# Each example is one header block: a list of (name, value, sensitive) fields.
_HEADER_LISTS = st.lists(
    st.tuples(_HEADER_NAMES, _HEADER_VALUES, st.booleans()),
    min_size=0,
    max_size=8,
)
# A sequence of header blocks used to build up a dynamic table first.
_HEADER_BLOCK_SEQUENCE = st.lists(_HEADER_LISTS, min_size=0, max_size=4)


@settings(max_examples=200)
@given(seed_blocks=_HEADER_BLOCK_SEQUENCE, next_headers=_HEADER_LISTS)
def test_capture_decode_matches_reference_decoder(seed_blocks, next_headers) -> None:
    table_size = 4096
    list_limit = 65536
    encoder = Encoder()
    encoder.header_table_size = table_size
    seed = [encoder.encode(headers) for headers in seed_blocks]

    # Build identical starting tables through both code paths.
    reference = Decoder(max_header_list_size=list_limit)
    reference.header_table_size = table_size
    for block in seed:
        reference.decode(block, raw=True)

    capture_table = HeaderTable()
    capture_table.maxsize = table_size
    intern: dict[bytes, bytes] = {}
    for block in seed:
        capture_table, _ = _decode_block(
            block,
            capture_table,
            max_header_list_size=list_limit,
            max_allowed_table_size=table_size,
            intern=intern,
        )

    block = encoder.encode(next_headers)
    ref_headers = list(reference.decode(block, raw=True))
    ref_entries = tuple(reference.header_table.dynamic_entries)

    new_table, interpretation = _decode_block(
        block,
        capture_table,
        max_header_list_size=list_limit,
        max_allowed_table_size=table_size,
        intern=intern,
    )

    captured = [field.as_header_tuple() for field in interpretation.fields]
    assert captured == ref_headers
    assert tuple(new_table.dynamic_entries) == ref_entries
    # never-indexed markings agree field by field.
    for captured_field, ref_field in zip(captured, ref_headers, strict=True):
        assert isinstance(captured_field, type(ref_field))


@settings(max_examples=100)
@given(garbage=st.binary(min_size=1, max_size=16))
def test_capture_and_reference_agree_on_failures(garbage) -> None:
    table_size = 256
    list_limit = 4096
    intern: dict[bytes, bytes] = {}
    empty = HeaderTable()
    empty.maxsize = table_size

    reference = Decoder(max_header_list_size=list_limit)
    reference.header_table_size = table_size

    ref_failed = False
    try:
        reference.decode(garbage, raw=True)
    except Exception:  # noqa: BLE001 - the comparison only needs success/failure
        ref_failed = True

    capture_failed = False
    try:
        _decode_block(
            garbage,
            empty,
            max_header_list_size=list_limit,
            max_allowed_table_size=table_size,
            intern=intern,
        )
    except Exception:  # noqa: BLE001
        capture_failed = True

    assert capture_failed == ref_failed
