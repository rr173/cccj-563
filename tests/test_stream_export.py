"""
Tests for the streaming, fragment-tolerant header export interface
(:class:`hpack.StreamingHeaderExporter`).
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from hpack import (
    Decoder,
    Encoder,
    HPACKDecodingError,
    HeaderTuple,
    InvalidTableIndexError,
    InvalidTableSizeError,
    NeverIndexedHeaderTuple,
    OversizedHeaderListError,
    StreamingHeaderError,
    StreamingHeaderExporter,
)
from hpack.huffman_table import decode_huffman
from hpack.stream import (
    _FragmentReader,
    _StreamingHuffmanDecoder,
    _ValueSpool,
)


def fragmentize(data: bytes, size: int) -> list[bytes]:
    return [data[i : i + size] for i in range(0, len(data), size)]


def decode_export(path: Path, *, max_header_list_size: int = 2**20) -> list:
    return list(Decoder(max_header_list_size=max_header_list_size).decode(path.read_bytes(), raw=True))


class TestFragmentReader:
    def test_reads_bytes_across_arbitrary_boundaries(self) -> None:
        reader = _FragmentReader(iter([b"abc", b"", b"defgh", b"ij"]))
        assert reader.read_byte() == ord("a")
        assert reader.read_exact(4) == b"bcde"
        out = io.BytesIO()

        class Sink:
            def write(self, data: bytes) -> None:
                out.write(data)

        reader.stream_bytes(4, Sink())
        assert out.getvalue() == b"fghi"
        assert reader.read_byte() == ord("j")
        assert reader.at_end

    def test_truncation_on_read_byte(self) -> None:
        from hpack.stream import _TruncatedError

        reader = _FragmentReader(iter([b"a"]))
        reader.read_byte()
        with pytest.raises(_TruncatedError):
            reader.read_byte()

    def test_truncation_on_read_exact_and_stream(self) -> None:
        from hpack.stream import _TruncatedError

        reader = _FragmentReader(iter([b"ab"]))
        with pytest.raises(_TruncatedError):
            reader.read_exact(3)

        reader = _FragmentReader(iter([b"ab"]))

        class Sink:
            def write(self, data: bytes) -> None:
                pass

        with pytest.raises(_TruncatedError):
            reader.stream_bytes(3, Sink())

    def test_rejects_non_bytes_fragments(self) -> None:
        reader = _FragmentReader(iter(["nope"]))  # type: ignore[list-item]
        with pytest.raises(TypeError, match="bytes-like"):
            reader.read_byte()

    def test_integer_decoding_matches_block_decoder(self) -> None:
        from hpack.hpack import decode_integer, encode_integer

        def stream_decode(encoded: bytes, prefix_bits: int) -> int:
            # The first byte is always consumed as the representation byte
            # before read_integer parses the remainder of the integer.
            reader = _FragmentReader(iter([bytes([b]) for b in encoded]))
            first = reader.read_byte()
            return reader.read_integer(prefix_bits, first)

        for prefix_bits in (4, 5, 6, 7, 8):
            # Values below the prefix maximum fit in the first byte.
            for value in (0, 1, (2**prefix_bits) - 2):
                encoded = encode_integer(value, prefix_bits)
                assert stream_decode(encoded, prefix_bits) == value
            # Pick a value that needs continuations but stays within the
            # decoder's sanity limit on continuation octets.
            value = 100 + prefix_bits
            encoded = encode_integer(value, prefix_bits)
            if len(encoded) > 1:
                assert stream_decode(encoded, prefix_bits) == value
                assert decode_integer(bytes(encoded), prefix_bits)[0] == value

    def test_integer_too_long_is_rejected(self) -> None:
        # Five continuation bytes all with their high bit set, mirroring the
        # input the block-oriented decoder rejects as too long.
        reader = _FragmentReader(iter([b"\x7f" + b"\xff" * 5]))
        first = reader.read_byte()
        with pytest.raises(HPACKDecodingError, match="too long"):
            reader.read_integer(7, first)


class TestStreamingHuffmanDecoder:
    @pytest.mark.parametrize("chunk", (1, 2, 3, 7, 64))
    def test_matches_block_decoder(self, chunk: int) -> None:
        encoder = Encoder()
        encoded = encoder.huffman_coder.encode(b"the quick brown fox, " * 50)

        class Sink:
            def __init__(self) -> None:
                self.parts: list[bytes] = []

            def write(self, data: bytes) -> None:
                self.parts.append(data)

        sink = Sink()
        decoder = _StreamingHuffmanDecoder()
        for i in range(0, len(encoded), chunk):
            decoder.feed(encoded[i : i + chunk], sink)
        decoder.finish()  # a complete string returns without raising
        assert b"".join(sink.parts) == decode_huffman(encoded)

    def test_feed_without_emitted_symbols_is_quiet(self) -> None:
        # The newline symbol has a 30-bit Huffman code, so feeding just its
        # first byte advances the state machine without completing a symbol:
        # feed() must skip the sink write entirely.
        encoder = Encoder()
        encoded = encoder.huffman_coder.encode(b"\n")

        class Sink:
            def __init__(self) -> None:
                self.calls = 0

            def write(self, data: bytes) -> None:
                self.calls += 1

        sink = Sink()
        decoder = _StreamingHuffmanDecoder()
        decoder.feed(encoded[:1], sink)
        assert sink.calls == 0
        decoder.feed(encoded[1:], sink)
        decoder.finish()
        assert sink.calls == 1
        assert decode_huffman(encoded) == b"\n"

    def test_incomplete_string_is_rejected(self) -> None:
        encoder = Encoder()
        encoded = encoder.huffman_coder.encode(b"hello world")
        decoder = _StreamingHuffmanDecoder()

        class Sink:
            def write(self, data: bytes) -> None:
                pass

        decoder.feed(encoded[:-1], Sink())
        with pytest.raises(HPACKDecodingError, match="Incomplete Huffman string"):
            decoder.finish()

    def test_invalid_string_is_rejected(self) -> None:
        decoder = _StreamingHuffmanDecoder()

        class Sink:
            def write(self, data: bytes) -> None:
                pass

        with pytest.raises(HPACKDecodingError, match="Invalid Huffman string"):
            decoder.feed(b"\xff\xff\xff\xfc", Sink())

    def test_invalid_string_on_high_nibble_is_rejected(self) -> None:
        # The FAIL transition is reached through the high nibble of the final
        # byte, covering the first FAIL branch of the feed loop.
        from hpack.huffman_table import HUFFMAN_FAIL, HUFFMAN_TABLE

        encoded = b"\x07\xff\xff\xff\xe0"
        state = 0
        for byte in encoded[:-1]:
            high_state, _, _ = HUFFMAN_TABLE[state * 16 + (byte >> 4)]
            state, _, _ = HUFFMAN_TABLE[high_state * 16 + (byte & 0x0F)]
        _, high_flags, _ = HUFFMAN_TABLE[state * 16 + (encoded[-1] >> 4)]
        assert high_flags & HUFFMAN_FAIL

        decoder = _StreamingHuffmanDecoder()

        class Sink:
            def write(self, data: bytes) -> None:
                pass

        with pytest.raises(HPACKDecodingError, match="Invalid Huffman string"):
            decoder.feed(encoded, Sink())

    def test_invalid_string_on_low_nibble_is_rejected(self) -> None:
        # The high nibbles stay valid for three bytes; the FAIL transition is
        # reached through a low nibble, covering the second FAIL branch.
        from hpack.huffman_table import HUFFMAN_FAIL, HUFFMAN_TABLE

        state = 0
        for byte in b"\xff\xff\xff\xfc":
            high_state, high_flags, _ = HUFFMAN_TABLE[state * 16 + (byte >> 4)]
            assert not high_flags & HUFFMAN_FAIL
            state, low_flags, _ = HUFFMAN_TABLE[high_state * 16 + (byte & 0x0F)]
        assert low_flags & HUFFMAN_FAIL

        decoder = _StreamingHuffmanDecoder()

        class Sink:
            def write(self, data: bytes) -> None:
                pass

        with pytest.raises(HPACKDecodingError, match="Invalid Huffman string"):
            decoder.feed(b"\xff\xff\xff\xfc", Sink())


class TestValueSpool:
    def test_small_value_stays_in_memory(self, tmp_path: Path) -> None:
        spool = _ValueSpool(str(tmp_path))
        spool.write(b"small")
        field = spool.as_field(b"n", False)
        assert field.value == b"small"
        assert field.spool_path is None
        assert field.value_length == 5
        spool.remove()
        assert list(tmp_path.iterdir()) == []

    def test_large_value_spills_and_is_read_back(self, tmp_path: Path) -> None:
        spool = _ValueSpool(str(tmp_path))
        payload = bytes(range(256)) * 300
        spool.write(payload[:1000])
        spool.write(payload[1000:])
        assert spool.length == len(payload)
        field = spool.as_field(b"n", True)
        assert field.value is None
        assert field.spool_path is not None
        assert spool.read_bytes() == payload
        spool.remove()
        assert not Path(field.spool_path).exists()

    def test_read_bytes_after_close_keeps_spooled_file(self, tmp_path: Path) -> None:
        spool = _ValueSpool(str(tmp_path))
        payload = b"x" * 100_000
        spool.write(payload)
        field = spool.as_field(b"n", False)
        assert field.spool_path is not None
        spool.remove()  # closes the file handle and deletes the backing file
        # Recreate the large-spool state, then close without removing to cover
        # the read path where the handle is gone but the file still exists.
        spool = _ValueSpool(str(tmp_path))
        spool.write(payload)
        spool.as_field(b"n", False)
        assert spool.read_bytes() == payload


class TestNullSink:
    def test_discards_everything(self) -> None:
        from hpack.stream import _NullSink

        sink = _NullSink()
        assert sink.write(b"anything") is None


class TestStreamingExport:
    def test_basic_filtering_order_duplicates_and_independence(self, tmp_path: Path) -> None:
        encoder = Encoder()
        block = encoder.encode(
            [
                (b":method", b"GET"),
                (b"x-secret", b"topsecret"),
                (b"x-ok", b"one"),
                (b"x-ok", b"two"),
            ],
            huffman=False,
        )
        exporter = StreamingHeaderExporter(allowed_names=[b"x-ok"], max_header_list_size=2**20)
        destination = tmp_path / "export.hpack"
        count = exporter.export_block(iter(fragmentize(block, 5)), destination)
        assert count == 2
        # A brand new decoder with an empty dynamic table decodes the file.
        assert decode_export(destination) == [
            HeaderTuple(b"x-ok", b"one"),
            HeaderTuple(b"x-ok", b"two"),
        ]

    def test_huffman_encoded_fields_split_anywhere(self, tmp_path: Path) -> None:
        encoder = Encoder()
        block = encoder.encode(
            [
                (b"x-ok", b"huffman-value"),
                (b"x-secret", b"hidden"),
                NeverIndexedHeaderTuple(b"x-token", b"sensitive"),
            ],
            huffman=True,
        )
        exporter = StreamingHeaderExporter(allowed_names=[b"x-ok", b"x-token"])
        destination = tmp_path / "huffman.hpack"
        exporter.export_block(iter(fragmentize(block, 3)), destination)
        decoded = decode_export(destination)
        assert decoded == [
            HeaderTuple(b"x-ok", b"huffman-value"),
            NeverIndexedHeaderTuple(b"x-token", b"sensitive"),
        ]
        assert isinstance(decoded[0], HeaderTuple)
        assert isinstance(decoded[1], NeverIndexedHeaderTuple)

    def test_never_indexed_marking_is_preserved(self, tmp_path: Path) -> None:
        encoder = Encoder()
        block = encoder.encode(
            [
                NeverIndexedHeaderTuple(b"x-token", b"abc"),
                (b"x-plain", b"def"),
            ],
            huffman=False,
        )
        exporter = StreamingHeaderExporter()
        destination = tmp_path / "marking.hpack"
        exporter.export_block(iter([block]), destination)
        decoded = decode_export(destination)
        assert [type(h).__name__ for h in decoded] == [
            "NeverIndexedHeaderTuple",
            "HeaderTuple",
        ]

    def test_indexed_name_literals_preserve_indexing_flags(self, tmp_path: Path) -> None:
        # Hand-built literals whose *name* references static table index 1
        # (":authority"), exercising the indexed-name path for both the
        # never-indexed (0x10) and plain no-index (0x00) representations.
        never_indexed_block = b"\x11\x0bexample.com"
        no_index_block = b"\x01\x0bexample.com"
        exporter = StreamingHeaderExporter()
        first = tmp_path / "never.hpack"
        exporter.export_block(iter([never_indexed_block]), first)
        first_decoded = decode_export(first)
        assert first_decoded == [NeverIndexedHeaderTuple(b":authority", b"example.com")]

        second = tmp_path / "plain.hpack"
        exporter.export_block(iter([no_index_block]), second)
        second_decoded = decode_export(second)
        assert second_decoded == [HeaderTuple(b":authority", b"example.com")]

    def test_dynamic_table_references_in_later_blocks(self, tmp_path: Path) -> None:
        encoder = Encoder()
        first = encoder.encode([(b"custom-key", b"custom-value"), (b":method", b"GET")], huffman=False)
        second = encoder.encode([(b"custom-key", b"custom-value")], huffman=False)
        exporter = StreamingHeaderExporter(allowed_names=[b"custom-key"])

        first_out = tmp_path / "first.hpack"
        assert exporter.export_block(iter(fragmentize(first, 4)), first_out) == 1
        second_out = tmp_path / "second.hpack"
        exporter.export_block(iter(fragmentize(second, 2)), second_out)
        # The second block relied on the original connection's dynamic table,
        # yet its export must decode with a fresh decoder.
        assert decode_export(second_out) == [HeaderTuple(b"custom-key", b"custom-value")]

    def test_non_shared_fields_still_update_connection_context(self, tmp_path: Path) -> None:
        encoder = Encoder()
        # The indexed field is not allowed for export but must enter the table.
        first = encoder.encode([(b"custom-key", b"custom-value")], huffman=False)
        second = encoder.encode([(b"custom-key", b"custom-value")], huffman=False)
        exporter = StreamingHeaderExporter(allowed_names=[])
        first_out = tmp_path / "first.hpack"
        assert exporter.export_block(iter([first]), first_out) == 0
        assert decode_export(first_out) == []
        second_out = tmp_path / "second.hpack"
        # Would raise InvalidTableIndexError if the non-shared field had not
        # been applied to the connection's HPACK context.
        exporter.export_block(iter([second]), second_out)
        assert decode_export(second_out) == []

    def test_empty_block_writes_decodable_empty_file(self, tmp_path: Path) -> None:
        destination = tmp_path / "empty.hpack"
        exporter = StreamingHeaderExporter()
        assert exporter.export_block(iter([]), destination) == 0
        assert decode_export(destination) == []

    def test_none_allowed_names_exports_everything(self, tmp_path: Path) -> None:
        encoder = Encoder()
        block = encoder.encode([(b"a", b"1"), (b"b", b"2")], huffman=False)
        destination = tmp_path / "all.hpack"
        StreamingHeaderExporter(allowed_names=None).export_block(iter([block]), destination)
        assert decode_export(destination) == [HeaderTuple(b"a", b"1"), HeaderTuple(b"b", b"2")]

    def test_raw_byte_name_matching_is_exact(self, tmp_path: Path) -> None:
        encoder = Encoder()
        block = encoder.encode([(b"X-Ok", b"1"), (b"x-ok", b"2")], huffman=False)
        destination = tmp_path / "exact.hpack"
        StreamingHeaderExporter(allowed_names=[b"x-ok"]).export_block(iter([block]), destination)
        assert decode_export(destination) == [HeaderTuple(b"x-ok", b"2")]

    def test_destination_must_not_exist(self, tmp_path: Path) -> None:
        destination = tmp_path / "existing.hpack"
        destination.write_bytes(b"old")
        with pytest.raises(FileExistsError):
            StreamingHeaderExporter().export_block(iter([]), destination)
        assert destination.read_bytes() == b"old"

    def test_destination_parent_directory_is_created(self, tmp_path: Path) -> None:
        destination = tmp_path / "nested" / "deep" / "export.hpack"
        StreamingHeaderExporter().export_block(iter([]), destination)
        assert destination.exists()

    def test_invalid_constructor_arguments(self) -> None:
        with pytest.raises(ValueError, match="max_header_list_size"):
            StreamingHeaderExporter(max_header_list_size=0)
        with pytest.raises(TypeError, match="bytes"):
            StreamingHeaderExporter(allowed_names=["not-bytes"])  # type: ignore[list-item]

    def test_truncated_block_reports_error_and_leaves_no_file(self, tmp_path: Path) -> None:
        encoder = Encoder()
        block = encoder.encode([(b"x-ok", b"value")], huffman=False)
        destination = tmp_path / "truncated.hpack"
        exporter = StreamingHeaderExporter()
        for cut in range(1, len(block)):
            with pytest.raises(StreamingHeaderError, match="Truncated"):
                exporter.export_block(iter(fragmentize(block[:cut], 3)), destination)
            assert not destination.exists()

    def test_invalid_index_is_reported_and_state_unchanged(self, tmp_path: Path) -> None:
        destination = tmp_path / "bad-index.hpack"
        exporter = StreamingHeaderExporter()
        with pytest.raises(InvalidTableIndexError):
            exporter.export_block(iter([b"\xbe\x3f"]), destination)
        assert not destination.exists()
        # The exporter remains usable on the same connection state.
        encoder = Encoder()
        block = encoder.encode([(b"x-ok", b"value")], huffman=False)
        exporter.export_block(iter([block]), tmp_path / "after.hpack")
        assert decode_export(tmp_path / "after.hpack") == [HeaderTuple(b"x-ok", b"value")]

    def test_invalid_huffman_leaves_no_file(self, tmp_path: Path) -> None:
        # Literal no-index, raw name "ab", Huffman-encoded value of 4 bytes
        # that reach an explicit Huffman FAIL state.
        bad = b"\x00\x02ab\x84\xff\xff\xff\xfc"
        destination = tmp_path / "bad-huffman.hpack"
        with pytest.raises(HPACKDecodingError, match="Invalid Huffman string"):
            StreamingHeaderExporter().export_block(iter([bad]), destination)
        assert not destination.exists()

    def test_oversized_list_limit_covers_non_shared_fields(self, tmp_path: Path) -> None:
        encoder = Encoder()
        block = encoder.encode([(b"secret", b"x" * 100)], huffman=False)
        destination = tmp_path / "oversized.hpack"
        exporter = StreamingHeaderExporter(allowed_names=[], max_header_list_size=40)
        with pytest.raises(OversizedHeaderListError):
            exporter.export_block(iter([block]), destination)
        assert not destination.exists()

    def test_failed_block_rolls_back_dynamic_table(self, tmp_path: Path) -> None:
        encoder = Encoder()
        first = encoder.encode([(b"custom-key", b"custom-value")], huffman=False)
        second = encoder.encode([(b"custom-key", b"custom-value")], huffman=False)
        exporter = StreamingHeaderExporter(allowed_names=[b"custom-key"])
        exporter.export_block(iter([first]), tmp_path / "first.hpack")

        # A table-size update followed by an invalid index must roll back.
        with pytest.raises(InvalidTableIndexError):
            exporter.export_block(iter([b"\x21\xbe\x3f"]), tmp_path / "bad.hpack")
        assert not (tmp_path / "bad.hpack").exists()
        # The re-captured block still decodes against the pre-failure context.
        exporter.export_block(iter([second]), tmp_path / "second.hpack")
        assert decode_export(tmp_path / "second.hpack") == [HeaderTuple(b"custom-key", b"custom-value")]

    def test_resubmitted_complete_block_continues_connection(self, tmp_path: Path) -> None:
        encoder = Encoder()
        first = encoder.encode([(b"custom-key", b"custom-value"), (b":method", b"GET")], huffman=False)
        # A second, multi-byte block so a truncated prefix is genuinely partial.
        second = encoder.encode(
            [(b"custom-key", b"custom-value"), (b"x-extra", b"kept")],
            huffman=False,
        )
        assert len(second) > 2
        exporter = StreamingHeaderExporter(allowed_names=[b"custom-key", b"x-extra"])
        exporter.export_block(iter([first]), tmp_path / "first.hpack")

        partial = fragmentize(second, 2)[:-1]
        with pytest.raises(StreamingHeaderError):
            exporter.export_block(iter(partial), tmp_path / "bad.hpack")
        assert not (tmp_path / "bad.hpack").exists()
        # Re-captured, complete block on the same exporter.
        exporter.export_block(iter(fragmentize(second, 7)), tmp_path / "second.hpack")
        assert decode_export(tmp_path / "second.hpack") == [
            HeaderTuple(b"custom-key", b"custom-value"),
            HeaderTuple(b"x-extra", b"kept"),
        ]

    def test_table_size_update_at_start_is_applied(self, tmp_path: Path) -> None:
        encoder = Encoder()
        encoder.header_table_size = 256
        block = encoder.encode([(b"custom-key", b"custom-value")], huffman=False)
        exporter = StreamingHeaderExporter()
        destination = tmp_path / "resized.hpack"
        exporter.export_block(iter([block]), destination)
        assert exporter.header_table.maxsize == 256
        decode_export(destination)

    def test_table_size_update_after_a_header_is_rejected(self, tmp_path: Path) -> None:
        encoder = Encoder()
        block = bytearray(encoder.encode([(b"a", b"b")], huffman=False))
        block.append(0x20)  # size update to zero after an actual header
        destination = tmp_path / "late-update.hpack"
        with pytest.raises(HPACKDecodingError, match="start of the block"):
            StreamingHeaderExporter().export_block(iter([bytes(block)]), destination)
        assert not destination.exists()

    def test_table_size_update_beyond_limit_is_rejected(self, tmp_path: Path) -> None:
        destination = tmp_path / "too-big.hpack"
        with pytest.raises(InvalidTableSizeError):
            # Request a table size of 5000 > the default 4096 maximum.
            StreamingHeaderExporter().export_block(iter([b"\x3f\xe9\x26"]), destination)
        assert not destination.exists()

    def test_table_above_shrunk_allowed_size_is_rejected(self, tmp_path: Path) -> None:
        # The connection previously negotiated a 256-byte table; the allowed
        # maximum is then lowered below it, so the next block fails the final
        # table-size assertion without touching the destination.
        encoder = Encoder()
        encoder.header_table_size = 256
        resize_block = encoder.encode([(b"a", b"b")], huffman=False)
        exporter = StreamingHeaderExporter()
        exporter.export_block(iter([resize_block]), tmp_path / "first.hpack")
        assert exporter.header_table.maxsize == 256
        exporter.max_allowed_table_size = 128

        destination = tmp_path / "stale-table.hpack"
        with pytest.raises(InvalidTableSizeError, match="shrink"):
            exporter.export_block(iter([]), destination)
        assert not destination.exists()

    def test_publish_failure_removes_temp_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        encoder = Encoder()
        block = encoder.encode([(b"x-ok", b"v")], huffman=False)
        exporter = StreamingHeaderExporter()

        @staticmethod
        def broken_write(handle: object, field: object) -> None:
            msg = "simulated write failure"
            raise OSError(msg)

        monkeypatch.setattr(StreamingHeaderExporter, "_write_literal", broken_write)
        destination = tmp_path / "never.hpack"
        with pytest.raises(OSError, match="simulated write failure"):
            exporter.export_block(iter([block]), destination)
        assert not destination.exists()
        # The hidden temporary file used during publishing is cleaned up too.
        assert not [p for p in tmp_path.iterdir() if p.name.startswith(".hpack-export-")]

    def test_single_byte_fragments_decode_identically(self, tmp_path: Path) -> None:
        encoder = Encoder()
        block = encoder.encode(
            [
                (b":method", b"GET"),
                (b"x-ok", b"v"),
                NeverIndexedHeaderTuple(b"x-ni", b"n"),
            ],
            huffman=True,
        )
        destination = tmp_path / "single.hpack"
        StreamingHeaderExporter(allowed_names=[b"x-ok", b"x-ni"]).export_block(
            iter(fragmentize(block, 1)),
            destination,
        )
        assert decode_export(destination) == [
            HeaderTuple(b"x-ok", b"v"),
            NeverIndexedHeaderTuple(b"x-ni", b"n"),
        ]

    def test_no_temp_files_left_behind(self, tmp_path: Path) -> None:
        encoder = Encoder()
        block = encoder.encode([(b"x-ok", b"v" * 100_000)], huffman=False)
        destination = tmp_path / "out.hpack"
        exporter = StreamingHeaderExporter(max_header_list_size=2**20)
        exporter.export_block(iter(fragmentize(block, 4096)), destination)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["out.hpack"]

        bad_destination = tmp_path / "bad.hpack"
        with pytest.raises(HPACKDecodingError):
            exporter.export_block(iter([b"\x00\x02ab\x84\xff\xff\xff\xfc"]), bad_destination)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["out.hpack"]
