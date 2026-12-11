"""
Tests for header-archive tail corrections: markers, supplement previews and
atomic adoption, including snapshot isolation, compaction, conflict detection
and crash recovery.
"""
from __future__ import annotations

import hashlib
import sqlite3
import subprocess
import sys
import time
import unittest
from pathlib import Path

from hpack import (
    DIGEST_ALGORITHM,
    ArchiveClosedError,
    ArchiveCorruptedError,
    Decoder,
    Encoder,
    HeaderArchive,
    HeaderArchiveSnapshot,
    HeaderTuple,
    Marker,
    MarkerConflictError,
    MarkerExistsError,
    MarkerNotFoundError,
    NeverIndexedHeaderTuple,
    SnapshotOutOfRangeError,
    SupplementBlock,
    SupplementConflictError,
    SupplementDecodeError,
    SupplementPreview,
)
from hpack.archive import _encode_entries
from hpack.table import HeaderTable


def make_blocks(n: int, *, base: int = 0, large: bool = False) -> list[bytes]:
    """Encode ``n`` header blocks on one connection's encoder context."""
    enc = Encoder()
    blocks: list[bytes] = []
    for i in range(base, base + n):
        value = b"v" * (200 if large else 20)
        headers = [
            (b":method", b"GET"),
            (b":scheme", b"https"),
            (b":path", f"/resource/{i}".encode()),
            (b"x-request-id", str(i).encode()),
            (b"x-payload", value),
        ]
        blocks.append(enc.encode(headers))
    return blocks


def fork_encoder(enc: Encoder) -> Encoder:
    """Build an encoder whose dynamic table matches ``enc`` byte for byte."""
    forked = Encoder()
    forked.header_table.restore_dynamic_state(*enc.header_table.dynamic_state())
    return forked


def encoder_after(blocks: list[bytes]) -> Encoder:
    """Reconstruct an encoder positioned after decoding ``blocks``."""
    decoder = Decoder()
    for block in blocks:
        decoder.decode(block, raw=True)
    enc = Encoder()
    enc.header_table.restore_dynamic_state(*decoder.header_table.dynamic_state())
    return enc


def supplement_blocks(
    enc: Encoder,
    start: int,
    count: int,
    *,
    tag: bytes = b"corrected",
) -> list[bytes]:
    """Encode ``count`` blocks on a forked context that continues ``enc``."""
    forked = fork_encoder(enc)
    blocks: list[bytes] = []
    for i in range(start, start + count):
        blocks.append(
            forked.encode(
                [
                    (b":method", b"GET"),
                    (b":scheme", b"https"),
                    (b":path", f"/replayed/{i}".encode()),
                    (b"x-request-id", str(i).encode()),
                    (b"x-source", tag + str(i).encode()),
                ],
            ),
        )
    return blocks


def decode_chain(blocks: list[bytes]) -> list[list[HeaderTuple]]:
    decoder = Decoder()
    return [list(decoder.decode(block, raw=True)) for block in blocks]


class CorrectionTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(self.id().replace(".", "_") + "_tmp")
        self.tmp.mkdir(exist_ok=True)
        self.path = self.tmp / "archive"

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fill(
        self,
        n: int,
        *,
        path: Path | None = None,
        checkpoint_every: int = 64,
    ) -> tuple[HeaderArchive, list[bytes], Encoder]:
        enc = Encoder()
        blocks: list[bytes] = []
        arc = HeaderArchive.open(path or self.path, checkpoint_every=checkpoint_every)
        for i in range(n):
            block = enc.encode(
                [
                    (b":method", b"GET"),
                    (b":scheme", b"https"),
                    (b":path", f"/resource/{i}".encode()),
                    (b"x-request-id", str(i).encode()),
                    (b"x-payload", b"v" * 20),
                ],
            )
            blocks.append(block)
            arc.append_block(block)
        return arc, blocks, enc

    def _marker_at(self, arc: HeaderArchive, blocks: list[bytes], seq: int) -> str:
        """
        Insert a marker at an earlier confirmed sequence.

        The public API only marks the current tail; to exercise a correction
        branching before the tail we reconstruct the exact decoder state at
        the requested sequence and persist the marker directly.
        """
        conn = arc._conn  # noqa: SLF001
        assert conn is not None
        # Find the stored generation whose range actually contains the seq.
        gen_row = conn.execute(
            "SELECT gen_id FROM generations WHERE base_seq < ? AND end_seq >= ? "
            "ORDER BY gen_id DESC LIMIT 1",
            (seq if seq > 0 else 1, seq),
        ).fetchone()
        if seq == 0:
            gen_row = conn.execute("SELECT gen_id FROM generations ORDER BY gen_id LIMIT 1").fetchone()
        assert gen_row is not None
        marker_gen = int(gen_row[0])
        decoder = Decoder()
        for block in blocks[:seq]:
            decoder.decode(block, raw=True)
        maxsize, resized, entries = decoder.header_table.dynamic_state()
        name = f"at-{seq}"
        conn.execute(
            "INSERT INTO markers "
            "(name, seq, gen_id, maxsize, resized, entries, max_header_list_size, "
            "max_allowed_table_size, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                name,
                seq,
                marker_gen,
                maxsize,
                int(resized),
                _encode_entries(entries),
                decoder.max_header_list_size,
                decoder.max_allowed_table_size,
                time.time(),
            ),
        )
        conn.commit()
        return name

    # -- markers -----------------------------------------------------------

    def test_marker_captures_confirmed_tail_and_persists(self) -> None:
        arc, blocks, _enc = self._fill(6)
        marker = arc.create_marker("cut")
        self.assertIsInstance(marker, Marker)
        self.assertEqual(marker, Marker(name="cut", seq=6, gen_id=1))
        arc.close()

        with sqlite3.connect(self.path) as conn:
            self.assertEqual(
                conn.execute("SELECT name, seq, gen_id, invalidated FROM markers").fetchone(),
                ("cut", 6, 1, 0),
            )

        with HeaderArchive.open(self.path) as reopened:
            preview = reopened.preview_supplement("cut", [b"\x82"])
            self.assertEqual(preview.marker_seq, 6)
            self.assertEqual([b.seq for b in preview.blocks], [7])

    def test_marker_names_are_validated_and_unique(self) -> None:
        arc, _blocks, _enc = self._fill(2)
        arc.create_marker("cut")
        with self.assertRaises(MarkerExistsError):
            arc.create_marker("cut")
        with self.assertRaises(ValueError):
            arc.create_marker("")
        with self.assertRaises(TypeError):
            arc.create_marker(b"bytes-not-allowed")  # type: ignore[arg-type]
        with self.assertRaises(MarkerNotFoundError):
            arc.preview_supplement("missing", [b"\x82"])
        with self.assertRaises(TypeError):
            arc.preview_supplement(b"bytes-not-allowed", [b"\x82"])  # type: ignore[arg-type]
        arc.close()

    def test_marker_at_empty_archive(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            marker = arc.create_marker("origin")
            self.assertEqual(marker.seq, 0)
            preview = arc.preview_supplement("origin", [b"\x82"])  # indexed :method GET
            self.assertEqual([b.seq for b in preview.blocks], [1])
            self.assertEqual(arc.adopt_supplement(preview, [b"\x82"]), 1)
            with arc.snapshot() as snap:
                self.assertEqual(snap.headers(1), [HeaderTuple(b":method", b"GET")])

    # -- preview -----------------------------------------------------------

    def test_preview_reports_sequence_headers_and_digests_without_changing_history(self) -> None:
        arc, blocks, enc = self._fill(6)
        marker = arc.create_marker("cut")
        supplement = supplement_blocks(enc, 6, 3)
        preview = arc.preview_supplement("cut", supplement)

        self.assertIsInstance(preview, SupplementPreview)
        self.assertEqual(preview.marker_name, "cut")
        self.assertEqual(preview.marker_seq, marker.seq)
        self.assertEqual(preview.base_end_seq, 6)
        self.assertEqual(preview.base_gen_id, 1)
        expected_headers = [tuple(h) for h in decode_chain(blocks[:6] + supplement)[6:]]
        for index, preview_block in enumerate(preview.blocks):
            self.assertIsInstance(preview_block, SupplementBlock)
            self.assertEqual(preview_block.seq, 7 + index)
            self.assertEqual(preview_block.headers, expected_headers[index])
            self.assertEqual(preview_block.digest, hashlib.sha256(supplement[index]).digest())
            self.assertEqual(preview_block.raw_len, len(supplement[index]))

        # Previewing is side-effect free.
        self.assertEqual(arc.confirmed_prefix, 6)
        with arc.snapshot() as snap:
            self.assertEqual(snap.prefix, 6)
            self.assertEqual([r.seq for r in snap.range_blocks()], list(range(1, 7)))
            with self.assertRaises(SnapshotOutOfRangeError):
                snap.block(7)
        arc.close()

    def test_preview_requires_marker_dynamic_table_state(self) -> None:
        arc, _blocks, enc = self._fill(6)
        arc.create_marker("cut")
        forked = fork_encoder(enc)
        indexed_only = [
            forked.encode([(b":method", b"GET"), (b"x-request-id", b"0")]),
            forked.encode([(b":method", b"GET"), (b"x-request-id", b"1")]),
        ]
        # A decoder without the connection's dynamic table rejects the blocks.
        with self.assertRaises(Exception):
            Decoder().decode(indexed_only[0], raw=True)
        # The marker-based preview decodes them successfully.
        preview = arc.preview_supplement("cut", indexed_only)
        self.assertEqual([b.seq for b in preview.blocks], [7, 8])
        arc.close()

    def test_preview_survives_close_reopen_and_compaction(self) -> None:
        arc, blocks, enc = self._fill(10, checkpoint_every=3)
        arc.create_marker("cut")
        for block in blocks[10:]:
            pass
        arc.compact()
        arc.close()
        with HeaderArchive.open(self.path) as reopened:
            supplement = supplement_blocks(enc, 10, 2)
            preview = reopened.preview_supplement("cut", supplement)
            self.assertEqual([b.seq for b in preview.blocks], [11, 12])
            expected = [tuple(h) for h in decode_chain(blocks + supplement)[10:]]
            self.assertEqual([b.headers for b in preview.blocks], expected)

    def test_failed_supplement_reports_first_failing_block_and_keeps_archive_usable(self) -> None:
        arc, blocks, enc = self._fill(6)
        arc.create_marker("cut")
        good = supplement_blocks(enc, 6, 2)
        malformed = b"\xfe\x7f\x7f\x7f\x00"
        with self.assertRaises(SupplementDecodeError) as ctx:
            arc.preview_supplement("cut", [good[0], malformed])
        self.assertEqual(ctx.exception.marker_name, "cut")
        self.assertEqual(ctx.exception.failed_seq, 8)
        self.assertIsNotNone(ctx.exception.cause)
        self.assertIn("8", str(ctx.exception))

        # Nothing was written; the archive stays readable and writable.
        self.assertEqual(arc.confirmed_prefix, 6)
        self.assertIsNone(arc.failure)
        seq = arc.append_block(make_blocks(1, base=6)[0])
        self.assertEqual(seq, 7)

        # A supplement failing on its very first block reports marker.seq + 1.
        with self.assertRaises(SupplementDecodeError) as ctx:
            arc.preview_supplement("cut", [malformed])
        self.assertEqual(ctx.exception.failed_seq, 7)
        arc.close()

    def test_preview_input_validation(self) -> None:
        arc, _blocks, _enc = self._fill(4)
        arc.create_marker("cut")
        with self.assertRaises(TypeError):
            arc.preview_supplement("cut", "not-a-sequence")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            arc.preview_supplement("cut", [b"\x82", "nope"])  # type: ignore[list-item]
        arc.close()

    # -- adoption ----------------------------------------------------------

    def test_adopt_replaces_tail_and_new_readers_see_corrected_version(self) -> None:
        arc, blocks, enc = self._fill(10)
        marker_name = self._marker_at(arc, blocks, 6)
        supplement = supplement_blocks(enc, 6, 4)  # tail after seq 6 was 4 blocks; replace with 4
        preview = arc.preview_supplement(marker_name, supplement)
        new_end = arc.adopt_supplement(preview, supplement)
        self.assertEqual(new_end, 10)
        self.assertEqual(arc.confirmed_prefix, 10)

        expected = decode_chain(blocks[:6] + supplement)
        with arc.snapshot() as snap:
            self.assertEqual(snap.prefix, 10)
            self.assertEqual([r.seq for r in snap.range_blocks()], list(range(1, 11)))
            for seq in range(7, 11):
                self.assertEqual(snap.headers(seq), expected[seq - 1])
                self.assertEqual(snap.digest(seq), hashlib.sha256(supplement[seq - 7]).digest())
            # The shared prefix is untouched.
            for seq in range(1, 7):
                self.assertEqual(snap.digest(seq), hashlib.sha256(blocks[seq - 1]).digest())

        with sqlite3.connect(self.path) as conn:
            generations = conn.execute(
                "SELECT gen_id, parent_gen, base_seq, end_seq FROM generations ORDER BY gen_id",
            ).fetchall()
            self.assertEqual(generations, [(1, None, 0, 10), (2, 1, 6, 10)])
        arc.close()

    def test_adopt_supports_different_tail_lengths(self) -> None:
        for original_tail, new_tail in ((3, 0), (3, 1), (3, 5)):
            with self.subTest(new_tail=new_tail):
                sub = self.tmp / f"len-{new_tail}"
                arc, blocks, enc = self._fill(8, path=sub)
                marker_name = self._marker_at(arc, blocks, 5)
                supplement = supplement_blocks(enc, 5, new_tail)
                preview = arc.preview_supplement(marker_name, supplement)
                new_end = arc.adopt_supplement(preview, supplement)
                self.assertEqual(new_end, 5 + new_tail)
                self.assertEqual(arc.confirmed_prefix, 5 + new_tail)
                with arc.snapshot() as snap:
                    self.assertEqual(
                        [r.seq for r in snap.range_blocks()],
                        list(range(1, 6 + new_tail)),
                    )
                arc.close()

    def test_append_after_adoption_continues_supplement_hpack_state(self) -> None:
        arc, blocks, enc = self._fill(8)
        marker_name = self._marker_at(arc, blocks, 6)
        supplement = supplement_blocks(enc, 6, 3)
        arc.adopt_supplement(arc.preview_supplement(marker_name, supplement), supplement)

        post_enc = encoder_after(blocks[:6] + supplement)
        follow_up = post_enc.encode([(b":method", b"GET"), (b"x-source", b"corrected9-again")])
        self.assertEqual(arc.append_block(follow_up), 10)

        reference = Decoder()
        for block in blocks[:6] + supplement:
            reference.decode(block, raw=True)
        expected = reference.decode(follow_up, raw=True)
        with arc.snapshot() as snap:
            self.assertEqual(snap.headers(10), list(expected))
        arc.close()

    def test_reopen_after_adoption_replays_visible_version_only(self) -> None:
        arc, blocks, enc = self._fill(8, checkpoint_every=3)
        marker_name = self._marker_at(arc, blocks, 5)
        supplement = supplement_blocks(enc, 5, 3)
        arc.adopt_supplement(arc.preview_supplement(marker_name, supplement), supplement)
        arc.compact()
        arc.close()

        reference = Decoder()
        for block in blocks[:5] + supplement:
            reference.decode(block, raw=True)

        with HeaderArchive.open(self.path) as reopened:
            self.assertEqual(reopened.confirmed_prefix, 8)
            self.assertEqual(
                list(reopened._decoder.header_table.dynamic_entries),  # noqa: SLF001
                list(reference.header_table.dynamic_entries),
            )
            more_enc = encoder_after(blocks[:5] + supplement)
            follow_up = more_enc.encode([(b":method", b"GET"), (b"x-request-id", b"after-reopen")])
            self.assertEqual(reopened.append_block(follow_up), 9)
            with reopened.snapshot() as snap:
                self.assertEqual(snap.headers(9), list(reference.decode(follow_up, raw=True)))

    def test_never_indexed_headers_survive_supplement(self) -> None:
        arc, blocks, enc = self._fill(4)
        arc.create_marker("cut")
        forked = fork_encoder(enc)
        sensitive = forked.encode(
            [
                HeaderTuple(b":method", b"GET"),
                NeverIndexedHeaderTuple(b"authorization", b"bearer secret"),
            ],
        )
        preview = arc.preview_supplement("cut", [sensitive])
        self.assertIsInstance(preview.blocks[0].headers[1], NeverIndexedHeaderTuple)
        arc.adopt_supplement(preview, [sensitive])
        with arc.snapshot() as snap:
            headers = snap.headers(5)
            self.assertIsInstance(headers[0], HeaderTuple)
            self.assertIsInstance(headers[1], NeverIndexedHeaderTuple)
            self.assertFalse(headers[1].indexable)
        arc.close()

    # -- conflicts ---------------------------------------------------------

    def test_stale_preview_conflicts_after_append(self) -> None:
        arc, blocks, enc = self._fill(8)
        marker_name = self._marker_at(arc, blocks, 6)
        supplement = supplement_blocks(enc, 6, 2)
        preview = arc.preview_supplement(marker_name, supplement)
        arc.append_block(make_blocks(1, base=8)[0])
        with self.assertRaises(SupplementConflictError):
            arc.adopt_supplement(preview, supplement)
        self.assertEqual(arc.confirmed_prefix, 9)
        arc.close()

    def test_stale_preview_conflicts_when_tail_seq_coincidentally_unchanged(self) -> None:
        arc, blocks, enc = self._fill(8)
        arc.create_marker("cut")
        # An empty replacement leaves the end sequence at exactly 8, so only a
        # revision check (never a sequence-number comparison) can detect the
        # change and reject a stale preview.
        empty_preview = arc.preview_supplement("cut", [])
        arc.adopt_supplement(empty_preview, [])
        self.assertEqual(arc.confirmed_prefix, 8)
        with self.assertRaises(SupplementConflictError):
            arc.adopt_supplement(empty_preview, [])

        fresh_preview = arc.preview_supplement("cut", [])
        self.assertNotEqual(fresh_preview.base_revision, empty_preview.base_revision)
        self.assertEqual(arc.adopt_supplement(fresh_preview, []), 8)
        arc.close()

    def test_adopt_rejects_blocks_that_differ_from_preview(self) -> None:
        arc, blocks, enc = self._fill(8)
        marker_name = self._marker_at(arc, blocks, 6)
        supplement = supplement_blocks(enc, 6, 3)
        preview = arc.preview_supplement(marker_name, supplement)
        tampered = [*supplement]
        tampered[1] = supplement_blocks(enc, 7, 1, tag=b"different")[0]
        with self.assertRaises(SupplementConflictError):
            arc.adopt_supplement(preview, tampered)
        with self.assertRaises(SupplementConflictError):
            arc.adopt_supplement(preview, supplement[:-1])
        self.assertEqual(arc.confirmed_prefix, 8)
        with arc.snapshot() as snap:
            self.assertEqual(len(snap.range_blocks()), 8)
        arc.close()

    def test_adopt_requires_preview_object(self) -> None:
        arc, _blocks, _enc = self._fill(4)
        arc.create_marker("cut")
        with self.assertRaises(TypeError):
            arc.adopt_supplement("not-a-preview", [b"\x82"])  # type: ignore[arg-type]
        arc.close()

    def test_marker_conflicts_after_its_prefix_is_rewritten(self) -> None:
        arc, blocks, _enc = self._fill(8)
        marker_six_name = self._marker_at(arc, blocks, 6)
        marker_four_name = self._marker_at(arc, blocks, 4)
        enc_at_four = encoder_after(blocks[:4])
        sup_from_four = supplement_blocks(enc_at_four, 4, 2, tag=b"from-four")
        arc.adopt_supplement(
            arc.preview_supplement(marker_four_name, sup_from_four),
            sup_from_four,
        )
        # The seq-6 marker described a prefix the correction rewrote.
        with self.assertRaises(MarkerConflictError):
            arc.preview_supplement(marker_six_name, [b"\x82"])
        stale = SupplementPreview(
            marker_name=marker_six_name,
            marker_seq=6,
            base_revision=0,
            base_gen_id=1,
            base_end_seq=8,
            blocks=(),
        )
        with self.assertRaises(MarkerConflictError):
            arc.adopt_supplement(stale, [])
        # The marker at seq 4 remains usable.
        again = arc.preview_supplement(marker_four_name, sup_from_four)
        self.assertEqual(again.marker_seq, 4)
        arc.close()

    def test_marker_on_superseded_generation_conflicts(self) -> None:
        arc, blocks, enc = self._fill(10)
        late_name = "late"
        arc.create_marker(late_name)  # seq 10 on gen 1
        early_name = self._marker_at(arc, blocks, 5)
        supplement = supplement_blocks(enc, 5, 2)
        arc.adopt_supplement(arc.preview_supplement(early_name, supplement), supplement)
        with self.assertRaises(MarkerConflictError):
            arc.preview_supplement(late_name, [b"\x82"])
        arc.close()

    def test_only_markers_describing_rewritten_prefixes_are_invalidated(self) -> None:
        arc, blocks, enc = self._fill(12)
        # Markers at several points along the original chain.
        name_four = self._marker_at(arc, blocks, 4)
        name_six = self._marker_at(arc, blocks, 6)
        arc.create_marker("tail")  # seq 12, marker name is "tail"
        name_tail = "tail"
        # Correct from seq 6: the seq-4 marker survives, the rest do not.
        sup = supplement_blocks(encoder_after(blocks[:6]), 6, 2, tag=b"fix")
        arc.adopt_supplement(arc.preview_supplement(name_six, sup), sup)

        # The adoption marker and the earlier marker stay usable.
        self.assertEqual(arc.preview_supplement(name_four, []).marker_seq, 4)
        self.assertEqual(arc.preview_supplement(name_six, sup).marker_seq, 6)
        # The tail marker described a rewritten prefix and is now rejected.
        with self.assertRaises(MarkerConflictError):
            arc.preview_supplement(name_tail, [b"\x82"])
        with sqlite3.connect(self.path) as conn:
            states = dict(
                conn.execute("SELECT name, invalidated FROM markers ORDER BY name").fetchall(),
            )
            self.assertEqual(states[name_four], 0)
            self.assertEqual(states[name_six], 0)
            self.assertEqual(states[name_tail], 1)
        # Even after another unrelated append, the surviving markers work and
        # their previews are version-checked.
        arc.append_block(make_blocks(1, base=arc.confirmed_prefix)[0])
        self.assertEqual(arc.preview_supplement(name_four, []).marker_seq, 4)
        arc.close()

    def test_marker_exactly_at_branch_point_survives(self) -> None:
        arc, blocks, enc = self._fill(10)
        at_branch = self._marker_at(arc, blocks, 5)
        after_branch = self._marker_at(arc, blocks, 7)
        sup = supplement_blocks(encoder_after(blocks[:5]), 5, 3, tag=b"fix")
        arc.adopt_supplement(arc.preview_supplement(at_branch, sup), sup)
        # seq == branch point is part of the retained prefix.
        self.assertEqual(arc.preview_supplement(at_branch, sup).marker_seq, 5)
        with self.assertRaises(MarkerConflictError):
            arc.preview_supplement(after_branch, [b"\x82"])
        arc.close()

    # -- snapshots and garbage collection ----------------------------------

    def test_old_snapshots_keep_complete_view_through_adoption_and_compaction(self) -> None:
        arc, blocks, enc = self._fill(10, checkpoint_every=4)
        old_snap = arc.snapshot(pin_start=1)
        original_digests = {seq: old_snap.digest(seq) for seq in range(1, 11)}
        reference = Decoder()
        original_headers = [reference.decode(b, raw=True) for b in blocks]

        marker_name = self._marker_at(arc, blocks, 6)
        supplement = supplement_blocks(enc, 6, 5)  # longer replacement tail
        arc.adopt_supplement(arc.preview_supplement(marker_name, supplement), supplement)
        self.assertEqual(arc.confirmed_prefix, 11)

        # Interleave compaction while both views are alive.
        arc.compact()
        new_snap = arc.snapshot()
        self.assertEqual(new_snap.prefix, 11)
        expected = decode_chain(blocks[:6] + supplement)
        for seq in range(1, 12):
            self.assertEqual(new_snap.headers(seq), expected[seq - 1])
        new_snap.close()

        # The old snapshot still sees the complete original version, including
        # the corrected-away tail blocks 7..10 with their original bytes.
        self.assertEqual(old_snap.prefix, 10)
        self.assertEqual(len(old_snap.range_blocks()), 10)
        for seq, digest in original_digests.items():
            self.assertEqual(old_snap.digest(seq), digest)
        for seq in range(1, 11):
            self.assertEqual(old_snap.headers(seq), original_headers[seq - 1])
        with self.assertRaises(SnapshotOutOfRangeError):
            old_snap.block(11)
        old_snap.close()
        arc.close()

    def test_superseded_tail_is_reclaimed_only_after_snapshots_release(self) -> None:
        arc, blocks, enc = self._fill(10)
        snap = arc.snapshot()
        marker_name = self._marker_at(arc, blocks, 6)
        supplement = supplement_blocks(enc, 6, 3)
        arc.adopt_supplement(arc.preview_supplement(marker_name, supplement), supplement)

        # While the old snapshot is live, its pin keeps the old tail blocks.
        arc.compact()
        with sqlite3.connect(self.path) as conn:
            old_tail = conn.execute(
                "SELECT COUNT(*) FROM blocks WHERE gen_id = 1 AND seq > 6",
            ).fetchone()[0]
            self.assertEqual(old_tail, 4)
        snap.close()

        # Once released, the unreferenced shadowed tail is garbage collected.
        arc.compact()
        with sqlite3.connect(self.path) as conn:
            old_tail = conn.execute(
                "SELECT COUNT(*) FROM blocks WHERE gen_id = 1 AND seq > 6",
            ).fetchone()[0]
            self.assertEqual(old_tail, 0)
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM blocks WHERE gen_id = 2").fetchone()[0],
                3,
            )
        with arc.snapshot() as fresh:
            self.assertEqual(fresh.prefix, 9)
            expected = decode_chain(blocks[:6] + supplement)
            for seq in range(1, 10):
                self.assertEqual(fresh.headers(seq), expected[seq - 1])
        arc.close()

    def test_compaction_with_live_pins_keeps_snapshot_version(self) -> None:
        arc, blocks, enc = self._fill(10)
        pinned = arc.snapshot(pin_start=7)
        marker_name = self._marker_at(arc, blocks, 6)
        supplement = supplement_blocks(enc, 6, 2)
        arc.adopt_supplement(arc.preview_supplement(marker_name, supplement), supplement)
        # The pin reads gen 1 seq 7..10; shadow reclamation must spare them.
        arc.compact()
        self.assertEqual([r.seq for r in pinned.range_blocks()], list(range(1, 11)))
        self.assertEqual(pinned.digest(10), hashlib.sha256(blocks[9]).digest())
        pinned.close()
        arc.compact()
        with sqlite3.connect(self.path) as conn:
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM blocks WHERE gen_id = 1 AND seq > 6").fetchone()[0],
                0,
            )
        arc.close()

    def test_invalidated_marker_does_not_keep_orphan_generation_alive(self) -> None:
        # Two chained corrections, then a correction that branches before the
        # middle generation so it becomes an orphan.
        arc, blocks, enc = self._fill(10)
        first_name = self._marker_at(arc, blocks, 8)
        sup_one = supplement_blocks(enc, 8, 2, tag=b"one")
        arc.adopt_supplement(arc.preview_supplement(first_name, sup_one), sup_one)
        middle_marker = arc.create_marker("middle")  # seq 10 on gen 2
        earlier_name = self._marker_at(arc, blocks, 4)
        enc_at_four = encoder_after(blocks[:4])
        sup_early = supplement_blocks(enc_at_four, 4, 3, tag=b"early")
        arc.adopt_supplement(arc.preview_supplement(earlier_name, sup_early), sup_early)

        with self.assertRaises(MarkerConflictError):
            arc.preview_supplement("middle", [b"\x82"])
        with sqlite3.connect(self.path) as conn:
            self.assertIsNotNone(
                conn.execute("SELECT 1 FROM generations WHERE gen_id = 2").fetchone(),
            )
        arc.compact()
        with sqlite3.connect(self.path) as conn:
            # Generation 2 is unreachable and its invalidated marker no longer
            # protects it; the whole orphan is gone.
            self.assertIsNone(conn.execute("SELECT 1 FROM generations WHERE gen_id = 2").fetchone())
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM blocks WHERE gen_id = 2").fetchone()[0],
                0,
            )
        arc.close()

    def test_chained_corrections_build_a_generation_chain(self) -> None:
        arc, blocks, enc = self._fill(10)
        arc.create_marker("one")  # seq 10
        sup_one = supplement_blocks(enc, 10, 2, tag=b"one")
        arc.adopt_supplement(arc.preview_supplement("one", sup_one), sup_one)
        self.assertEqual(arc.confirmed_prefix, 12)

        arc.create_marker("two")  # seq 12 on gen 2
        enc_two = encoder_after(blocks[:10] + sup_one)
        sup_two = supplement_blocks(enc_two, 12, 4, tag=b"two")
        arc.adopt_supplement(arc.preview_supplement("two", sup_two), sup_two)
        self.assertEqual(arc.confirmed_prefix, 16)

        with sqlite3.connect(self.path) as conn:
            chain = conn.execute(
                "SELECT gen_id, parent_gen, base_seq, end_seq FROM generations ORDER BY gen_id",
            ).fetchall()
            self.assertEqual(chain, [(1, None, 0, 10), (2, 1, 10, 12), (3, 2, 12, 16)])

        expected = decode_chain(blocks[:10] + sup_one + sup_two)
        with arc.snapshot() as snap:
            self.assertEqual(len(snap.range_blocks()), 16)
            for seq in range(1, 17):
                self.assertEqual(snap.headers(seq), expected[seq - 1])
        # The first marker's prefix remains the visible shared prefix.
        self.assertEqual(arc.preview_supplement("one", sup_one).marker_seq, 10)
        arc.close()

    def test_repeated_compaction_and_reopen_after_many_corrections(self) -> None:
        arc, blocks, enc = self._fill(12, checkpoint_every=4)
        current_blocks = list(blocks)
        for round_index in range(4):
            base_seq = 3 + round_index * 2
            if base_seq == arc.confirmed_prefix:
                marker_name = f"m{round_index}"
                arc.create_marker(marker_name)
            else:
                marker_name = self._marker_at(arc, current_blocks, base_seq)
            base_enc = encoder_after(current_blocks[:base_seq])
            sup = supplement_blocks(base_enc, base_seq, 2, tag=f"r{round_index}".encode())
            arc.adopt_supplement(arc.preview_supplement(marker_name, sup), sup)
            current_blocks = current_blocks[:base_seq] + sup
            arc.compact()
        arc.close()

        expected = decode_chain(current_blocks)
        with HeaderArchive.open(self.path) as reopened:
            self.assertEqual(reopened.confirmed_prefix, len(current_blocks))
            with reopened.snapshot() as snap:
                for seq in range(1, len(current_blocks) + 1):
                    self.assertEqual(snap.headers(seq), expected[seq - 1])
            follow = supplement_blocks(encoder_after(current_blocks), len(current_blocks), 1, tag=b"final")
            self.assertEqual(reopened.append_block(follow[0]), len(current_blocks) + 1)

    # -- lifecycle and corruption ------------------------------------------

    def test_correction_refused_on_closed_or_failed_archive(self) -> None:
        arc, _blocks, _enc = self._fill(4)
        arc.create_marker("cut")
        arc.close()
        with self.assertRaises(ArchiveClosedError):
            arc.preview_supplement("cut", [b"\x82"])
        with self.assertRaises(ArchiveClosedError):
            arc.create_marker("late")

        poisoned = HeaderArchive.open(self.tmp / "poisoned")
        for block in make_blocks(3):
            poisoned.append_block(block)
        poisoned.create_marker("cut")
        with self.assertRaises(Exception):
            poisoned.append_block(b"\xfe\x7f\x7f\x7f\x00")
        with self.assertRaises(ArchiveClosedError):
            poisoned.preview_supplement("cut", [b"\x82"])
        with self.assertRaises(ArchiveClosedError):
            poisoned.adopt_supplement(
                SupplementPreview("cut", 3, 0, 1, 3, ()),
                [],
            )

    def test_digests_headers_and_context_belong_to_same_version_after_reopen(self) -> None:
        arc, blocks, enc = self._fill(8)
        marker_name = self._marker_at(arc, blocks, 6)
        supplement = supplement_blocks(enc, 6, 4)
        arc.adopt_supplement(arc.preview_supplement(marker_name, supplement), supplement)
        arc.close()

        with HeaderArchiveSnapshot(self.path) as snap:
            for index, block in enumerate(supplement, start=7):
                record = snap.block(index)
                self.assertEqual(record.digest, hashlib.new(DIGEST_ALGORITHM, block).digest())
                self.assertEqual(record.raw_len, len(block))
        with HeaderArchive.open(self.path) as reopened:
            enc_two = encoder_after(blocks[:6] + supplement)
            indexed = enc_two.encode([(b":method", b"GET"), (b"x-source", b"corrected10-x")])
            self.assertEqual(reopened.append_block(indexed), 11)

    def test_adoption_publishes_revision_and_current_gen_meta(self) -> None:
        arc, blocks, enc = self._fill(6)
        arc.create_marker("cut")
        before = arc._revision  # noqa: SLF001
        sup = supplement_blocks(enc, 6, 2)
        preview = arc.preview_supplement("cut", sup)
        self.assertEqual(preview.base_revision, before)
        arc.adopt_supplement(preview, sup)
        self.assertEqual(arc._revision, before + 1)  # noqa: SLF001
        with sqlite3.connect(self.path) as conn:
            self.assertEqual(
                int(conn.execute("SELECT value FROM meta WHERE key='revision'").fetchone()[0]),
                before + 1,
            )
            self.assertEqual(
                int(conn.execute("SELECT value FROM meta WHERE key='current_gen'").fetchone()[0]),
                2,
            )
            self.assertEqual(
                int(conn.execute("SELECT value FROM meta WHERE key='confirmed_prefix'").fetchone()[0]),
                8,
            )
        arc.close()

    def test_adoption_commit_failure_rolls_back_entirely(self) -> None:
        import sqlite3 as sqlite3_mod

        arc, blocks, enc = self._fill(8)
        marker_name = self._marker_at(arc, blocks, 6)
        supplement = supplement_blocks(enc, 6, 2)
        arc.preview_supplement(marker_name, supplement)
        real_conn = arc._conn  # noqa: SLF001
        assert real_conn is not None

        class FailingConnection:
            def __getattr__(self, name: str):
                return getattr(real_conn, name)

            def __enter__(self):
                return real_conn.__enter__()

            def __exit__(self, *exc: object):
                return real_conn.__exit__(*exc)

            def execute(self, sql: str, *args: object, **kwargs: object):
                if sql.lstrip().startswith("INSERT INTO generations"):
                    msg = "injected adoption failure"
                    raise sqlite3_mod.OperationalError(msg)
                return real_conn.execute(sql, *args, **kwargs)

        arc._conn = FailingConnection()  # type: ignore[assignment]  # noqa: SLF001
        try:
            preview = arc.preview_supplement(marker_name, supplement)
            with self.assertRaises(Exception):
                arc.adopt_supplement(preview, supplement)
        finally:
            arc._conn = real_conn  # noqa: SLF001

        # The archive is fully usable at the pre-adoption version.
        self.assertEqual(arc.confirmed_prefix, 8)
        with arc.snapshot() as snap:
            self.assertEqual(len(snap.range_blocks()), 8)
            self.assertEqual(snap.digest(8), hashlib.sha256(blocks[7]).digest())
        # A fresh preview still works and the adoption can be retried.
        preview = arc.preview_supplement(marker_name, supplement)
        self.assertEqual(arc.adopt_supplement(preview, supplement), 8)
        arc.close()

    def _build_corrected_archive(self, path: Path, n: int = 6, marker_seq: int = 4) -> tuple[HeaderArchive, list[bytes], Encoder]:
        arc, blocks, enc = self._fill(n, path=path)
        marker_name = self._marker_at(arc, blocks, marker_seq)
        sup = supplement_blocks(enc, marker_seq, 2)
        arc.adopt_supplement(arc.preview_supplement(marker_name, sup), sup)
        arc.close()
        return arc, blocks, enc

    def test_marker_off_chain_without_invalidation_flag_conflicts(self) -> None:
        # A marker row on a generation outside the visible chain (e.g. a
        # manually orphaned branch) must conflict via the chain walk, not only
        # via the invalidated flag.
        arc, blocks, enc = self._fill(8)
        marker_name = self._marker_at(arc, blocks, 5)
        sup = supplement_blocks(enc, 5, 2)
        arc.adopt_supplement(arc.preview_supplement(marker_name, sup), sup)
        # Point the marker at a non-existent generation.
        with sqlite3.connect(self.path) as conn:
            conn.execute("UPDATE markers SET gen_id = 999 WHERE name = ?", (marker_name,))
            conn.commit()
        with self.assertRaises(MarkerConflictError):
            arc.preview_supplement(marker_name, [b"\x82"])
        arc.close()

    def test_marker_seq_outside_segment_range_conflicts(self) -> None:
        arc, blocks, enc = self._fill(8)
        marker_name = self._marker_at(arc, blocks, 5)
        sup = supplement_blocks(enc, 5, 2)
        arc.adopt_supplement(arc.preview_supplement(marker_name, sup), sup)
        # Same generation but a sequence beyond what it stores.
        with sqlite3.connect(self.path) as conn:
            conn.execute("UPDATE markers SET seq = 999 WHERE name = ?", (marker_name,))
            conn.commit()
        with self.assertRaises(MarkerConflictError):
            arc.preview_supplement(marker_name, [b"\x82"])
        arc.close()

    def test_replay_gap_in_generation_is_corruption(self) -> None:
        # Force the root generation's checkpoint to lag, then drop a replay row.
        arc, blocks, enc = self._fill(8, checkpoint_every=3)
        marker_name = self._marker_at(arc, blocks, 5)
        sup = supplement_blocks(enc, 5, 2)
        arc.adopt_supplement(arc.preview_supplement(marker_name, sup), sup)
        arc.close()
        with sqlite3.connect(self.path) as conn:
            # Push the root checkpoint backwards so blocks 4..5 must replay.
            conn.execute("UPDATE checkpoint SET seq = 3 WHERE gen_id = 1")
            conn.execute("DELETE FROM blocks WHERE gen_id = 1 AND seq = 5")
            conn.execute("DELETE FROM headers WHERE gen_id = 1 AND block_seq = 5")
            conn.commit()
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchive.open(self.path).close()

    def test_current_gen_meta_mismatch_is_corruption(self) -> None:
        arc, blocks, enc = self._fill(8)
        marker_name = self._marker_at(arc, blocks, 5)
        sup = supplement_blocks(enc, 5, 2)
        arc.adopt_supplement(arc.preview_supplement(marker_name, sup), sup)
        arc.close()
        with sqlite3.connect(self.path) as conn:
            conn.execute("UPDATE meta SET value = '1' WHERE key = 'current_gen'")
            conn.commit()
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchive.open(self.path).close()

    def test_fully_shadowed_segment_is_skipped_during_restore(self) -> None:
        # Two corrections branch from the same ancestor so the middle
        # generation becomes fully shadowed; reopen must still succeed via the
        # surviving boundary checkpoint.
        arc, blocks, enc = self._fill(10, checkpoint_every=3)
        first = self._marker_at(arc, blocks, 8)
        sup_one = supplement_blocks(enc, 8, 2, tag=b"one")
        arc.adopt_supplement(arc.preview_supplement(first, sup_one), sup_one)
        earlier = self._marker_at(arc, blocks, 4)
        enc_at_four = encoder_after(blocks[:4])
        sup_early = supplement_blocks(enc_at_four, 4, 3, tag=b"early")
        arc.adopt_supplement(arc.preview_supplement(earlier, sup_early), sup_early)
        # Generation 2 is now an orphan; compact reaps it, leaving a chain whose
        # ancestor gen 1 has a boundary checkpoint at the branch point.
        arc.compact()
        arc.close()
        with HeaderArchive.open(self.path) as reopened:
            self.assertEqual(reopened.confirmed_prefix, 7)
            with reopened.snapshot() as snap:
                self.assertEqual(len(snap.range_blocks()), 7)

    def test_replay_decode_failure_is_corruption(self) -> None:
        arc, blocks, enc = self._fill(8, checkpoint_every=3)
        arc.close()
        with sqlite3.connect(self.path) as conn:
            conn.execute("UPDATE checkpoint SET seq = 3 WHERE gen_id = 1")
            conn.execute(
                "UPDATE blocks SET raw = ? WHERE gen_id = 1 AND seq = 5",
                (b"\xfe\x7f\x7f\x7f\x00",),
            )
            conn.commit()
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchive.open(self.path).close()

    def test_stale_preview_with_shifted_marker_seq_conflicts(self) -> None:
        arc, blocks, enc = self._fill(8)
        marker_name = self._marker_at(arc, blocks, 5)
        sup = supplement_blocks(enc, 5, 2)
        preview = arc.preview_supplement(marker_name, sup)
        # Rewrite the marker's recorded seq without bumping the revision, to
        # hit the marker-moved check specifically.
        with sqlite3.connect(self.path) as conn:
            conn.execute("UPDATE markers SET seq = 4 WHERE name = ?", (marker_name,))
            conn.commit()
        with self.assertRaises(SupplementConflictError):
            arc.adopt_supplement(preview, sup)
        arc.close()

    def test_corrupted_generation_chain_is_rejected_on_open(self) -> None:
        corruptions = (
            ("UPDATE generations SET parent_gen = 2 WHERE gen_id = 2", ArchiveCorruptedError),
            ("DELETE FROM generations WHERE gen_id = 2", ArchiveCorruptedError),
            ("UPDATE generations SET base_seq = 99 WHERE gen_id = 2", ArchiveCorruptedError),
            ("DELETE FROM checkpoint WHERE gen_id = 2", ArchiveCorruptedError),
            ("DELETE FROM generations", ArchiveCorruptedError),
            ("UPDATE generations SET end_seq = -1 WHERE gen_id = 2", ArchiveCorruptedError),
            ("UPDATE meta SET value = '99' WHERE key = 'current_gen'", ArchiveCorruptedError),
            ("UPDATE checkpoint SET seq = 999 WHERE gen_id = 2", ArchiveCorruptedError),
            # Point the head at a parent id that has no generation row.
            ("UPDATE generations SET parent_gen = 77 WHERE gen_id = 2", ArchiveCorruptedError),
            # Branch point outside the parent's stored range.
            ("UPDATE generations SET base_seq = 50 WHERE gen_id = 2", ArchiveCorruptedError),
            # Shrink the parent so the child's branch point leaves its range,
            # while each generation's own base/end stays internally valid.
            ("UPDATE generations SET end_seq = 2 WHERE gen_id = 1", ArchiveCorruptedError),
        )
        for index, (sql, expected) in enumerate(corruptions):
            with self.subTest(sql=sql):
                sub = self.tmp / f"corrupt-{index}"
                self._build_corrected_archive(sub)
                with sqlite3.connect(sub) as conn:
                    conn.execute(sql)
                    conn.commit()
                with self.assertRaises(expected):
                    HeaderArchive.open(sub).close()

    def test_snapshot_opened_after_adoption_reads_new_version_only(self) -> None:
        arc, blocks, enc = self._fill(8)
        marker_name = self._marker_at(arc, blocks, 6)
        sup = supplement_blocks(enc, 6, 1)
        arc.adopt_supplement(arc.preview_supplement(marker_name, sup), sup)
        with HeaderArchiveSnapshot(self.path) as snap:
            self.assertEqual(snap.prefix, 7)
            self.assertEqual(snap.digest(7), hashlib.sha256(sup[0]).digest())
            expected = decode_chain(blocks[:6] + sup)
            self.assertEqual(snap.headers(7), expected[6])
        arc.close()

    def test_header_table_restore_helper_state_roundtrip(self) -> None:
        enc = Encoder()
        enc.header_table_size = 512
        for i in range(5):
            enc.encode([(b"x-name", f"x-value-{i}".encode())])
        maxsize, resized, entries = enc.header_table.dynamic_state()
        table = HeaderTable()
        table.restore_dynamic_state(maxsize, resized, entries)
        self.assertEqual(table.dynamic_state(), (maxsize, resized, entries))

    # -- crash recovery ----------------------------------------------------

    def test_kill_during_adoption_leaves_one_complete_version(self) -> None:
        blocks = make_blocks(40, large=True)
        with HeaderArchive.open(self.path, checkpoint_every=5) as arc:
            for block in blocks:
                arc.append_block(block)
            arc.create_marker("cut")

        ready = self.tmp / "ready"
        src = str(Path(__file__).resolve().parents[1] / "src")
        tests_dir = str(Path(__file__).parent)
        script = "\n".join(
            [
                "import sys, time",
                f"sys.path.insert(0, {src!r})",
                f"sys.path.insert(0, {tests_dir!r})",
                "from hpack import Decoder, Encoder, HeaderArchive",
                "from test_archive import make_blocks",
                "dec = Decoder()",
                "for b in make_blocks(40, large=True):",
                "    dec.decode(b, raw=True)",
                "enc = Encoder()",
                "enc.header_table.restore_dynamic_state(*dec.header_table.dynamic_state())",
                "sup = [",
                "    enc.encode([(b':method', b'GET'), (b'x-source', f'fix-{i}'.encode())])",
                "    for i in range(30)",
                "]",
                f"with HeaderArchive.open({str(self.path)!r}) as arc:",
                "    preview = arc.preview_supplement('cut', sup)",
                f"    open({str(ready)!r}, 'w').close()",
                "    arc.adopt_supplement(preview, sup)",
                "    time.sleep(20)",
            ],
        )
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 20
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(ready.exists())
        time.sleep(0.1)
        proc.kill()
        proc.wait(timeout=10)

        # Exactly one complete, internally consistent version is visible and
        # the archive can continue appending against it.
        with HeaderArchive.open(self.path) as reopened:
            prefix = reopened.confirmed_prefix
            self.assertIn(prefix, (40, 70))
            with reopened.snapshot() as snap:
                seqs = [r.seq for r in snap.range_blocks()]
                self.assertEqual(seqs, list(range(1, prefix + 1)))
                self.assertEqual(len(snap.range_headers()), prefix)
            follow = make_blocks(1, base=prefix)
            self.assertEqual(reopened.append_block(follow[0]), prefix + 1)


if __name__ == "__main__":
    unittest.main()
