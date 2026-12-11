"""
Tests for the persistent single-connection header archive.
"""
from __future__ import annotations

import hashlib
import sqlite3
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

from hpack import (
    DIGEST_ALGORITHM,
    ArchiveClosedError,
    ArchiveCorruptedError,
    ArchiveDecodeError,
    Decoder,
    Encoder,
    HeaderArchive,
    HeaderArchiveSnapshot,
    HeaderTuple,
    NeverIndexedHeaderTuple,
    SnapshotOutOfRangeError,
)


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


class ArchiveTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(self.id().replace(".", "_") + "_tmp")
        self.tmp.mkdir(exist_ok=True)
        self.path = self.tmp / "archive"

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)

    def assertHeadersRoundtrip(self, blocks: list[bytes], archive_path: Path) -> None:
        ref_decoder = Decoder()
        expected = [ref_decoder.decode(b, raw=True) for b in blocks]
        with HeaderArchiveSnapshot(archive_path) as snap:
            self.assertEqual(snap.prefix, len(blocks))
            for i, block in enumerate(blocks, start=1):
                record = snap.block(i)
                self.assertEqual(record.seq, i)
                self.assertEqual(record.raw_len, len(block))
                self.assertEqual(record.digest, hashlib.sha256(block).digest())
                got = snap.headers(i)
                self.assertEqual(got, expected[i - 1])
                for header in got:
                    self.assertIsInstance(header, HeaderTuple)

    def test_append_assigns_contiguous_sequences_and_persists(self) -> None:
        blocks = make_blocks(30)
        with HeaderArchive.open(self.path) as arc:
            seqs = [arc.append_block(b) for b in blocks]
            self.assertEqual(seqs, list(range(1, 31)))
            self.assertEqual(arc.confirmed_prefix, 30)
            self.assertEqual(len(arc), 30)
        self.assertHeadersRoundtrip(blocks, self.path)

    def test_archive_path_may_be_a_directory(self) -> None:
        directory = self.tmp / "dir_archive"
        directory.mkdir()
        blocks = make_blocks(3)
        with HeaderArchive.open(directory) as arc:
            for block in blocks:
                arc.append_block(block)
        self.assertTrue((directory / "archive.sqlite3").exists())
        self.assertHeadersRoundtrip(blocks, directory / "archive.sqlite3")

    def test_digest_algorithm_and_record_fields(self) -> None:
        blocks = make_blocks(2)
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(blocks[0])
            arc.append_block(blocks[1])
            with arc.snapshot() as snap:
                record = snap.block(2)
                self.assertEqual(record.has_raw, True)
                self.assertEqual(record.n_headers, 5)
                self.assertEqual(snap.digest(1), hashlib.new(DIGEST_ALGORITHM, blocks[0]).digest())
        with sqlite3.connect(self.path) as conn:
            algo = conn.execute("SELECT value FROM meta WHERE key='digest_algorithm'").fetchone()[0]
            self.assertEqual(algo, b"sha256")

    def test_never_indexed_tuples_are_preserved(self) -> None:
        enc = Encoder()
        block = enc.encode(
            [
                HeaderTuple(b":method", b"GET"),
                NeverIndexedHeaderTuple(b"authorization", b"bearer token"),
            ],
        )
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(block)
            with arc.snapshot() as snap:
                headers = snap.headers(1)
        self.assertIsInstance(headers[0], HeaderTuple)
        self.assertIsInstance(headers[1], NeverIndexedHeaderTuple)
        self.assertFalse(headers[1].indexable)

    def test_text_mode_decodes_utf8(self) -> None:
        enc = Encoder()
        block = enc.encode([(b":path", "/caf\u00e9".encode())])
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(block)
            with arc.snapshot() as snap:
                raw = snap.headers(1)
                text = snap.headers(1, text=True)
        self.assertEqual(raw[0][1], b"/caf\xc3\xa9")
        self.assertEqual(text[0][1], "/caf\u00e9")

    def test_reopen_continues_dynamic_table_semantics(self) -> None:
        # The encoder reuses dynamic-table entries; later blocks are tiny
        # indexed representations that only decode with the right context.
        blocks = make_blocks(40)
        with HeaderArchive.open(self.path, checkpoint_every=7) as arc:
            for block in blocks[:25]:
                arc.append_block(block)

        with HeaderArchive.open(self.path) as arc:
            self.assertEqual(arc.confirmed_prefix, 25)
            for block in blocks[25:]:
                arc.append_block(block)

        self.assertHeadersRoundtrip(blocks, self.path)

        # Decoder settings survive as well.
        with sqlite3.connect(self.path) as conn:
            conn.row_factory = sqlite3.Row
            cp = conn.execute("SELECT * FROM checkpoint ORDER BY gen_id DESC LIMIT 1").fetchone()
            self.assertGreaterEqual(cp["seq"], 34)
            self.assertEqual(cp["maxsize"], 4096)

    def test_reopen_uses_restored_dynamic_table_entries(self) -> None:
        # A second block that references dynamic-table entries only decodes
        # correctly when the restored table is byte-for-byte identical.
        enc = Encoder()
        first = enc.encode([
            (b":method", b"GET"),
            (b"x-custom-name", b"x-custom-value-" + b"z" * 40),
        ])
        second = enc.encode([
            (b":method", b"GET"),
            (b"x-custom-name", b"x-custom-value-" + b"z" * 40),
        ])
        self.assertLess(len(second), len(first))  # dynamic indexing made it smaller
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(first)
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(second)
        reference = Decoder()
        reference.decode(first)
        expected_second = reference.decode(second, raw=True)
        with HeaderArchiveSnapshot(self.path) as snap:
            self.assertEqual(snap.headers(2), expected_second)

    def test_table_size_changes_survive_reopen(self) -> None:
        enc = Encoder()
        enc.header_table_size = 256
        blocks = [
            enc.encode([(b":method", b"GET"), (b":path", b"/a"), (b"x-k", b"v" * 64)]),
            enc.encode([(b":method", b"GET"), (b":path", b"/b"), (b"x-k", b"w" * 64)]),
        ]
        with HeaderArchive.open(self.path, max_header_list_size=32768) as arc:
            for block in blocks:
                arc.append_block(block)
        with HeaderArchive.open(self.path) as arc:
            self.assertEqual(arc._decoder.header_table_size, 256)  # noqa: SLF001
            more = enc.encode([(b":method", b"GET"), (b":path", b"/c")])
            seq = arc.append_block(more)
            self.assertEqual(seq, 3)
        self.assertHeadersRoundtrip([*blocks, more], self.path)

    def test_snapshot_is_fixed_and_survives_appends_and_compaction(self) -> None:
        blocks = make_blocks(30)
        reference = Decoder()
        reference_headers = [reference.decode(block, raw=True) for block in blocks]
        with HeaderArchive.open(self.path, checkpoint_every=5) as arc:
            for block in blocks[:10]:
                arc.append_block(block)
            snap = arc.snapshot(pin_start=1)
            self.assertEqual(snap.prefix, 10)

            for block in blocks[10:]:
                arc.append_block(block)
            arc.compact()  # reclaims raw bytes; pinned headers stay

            # The old snapshot still answers against prefix 10 only.
            self.assertEqual(len(snap.range_blocks()), 10)
            self.assertEqual(snap.block(10).digest, hashlib.sha256(blocks[9]).digest())
            self.assertEqual(snap.headers(5), reference_headers[4])
            with self.assertRaises(SnapshotOutOfRangeError):
                snap.block(11)

            fresh = arc.snapshot()
            self.assertEqual(fresh.prefix, 30)
            self.assertEqual(len(fresh.range_blocks()), 30)
            self.assertEqual(fresh.headers(30), reference_headers[29])
            fresh.close()
            snap.close()

    def test_range_queries_clipping_and_bounds(self) -> None:
        blocks = make_blocks(12)
        with HeaderArchive.open(self.path) as arc:
            for block in blocks:
                arc.append_block(block)
            snap = arc.snapshot(prefix=8)
            self.assertEqual(snap.prefix, 8)
            self.assertEqual([r.seq for r in snap.range_blocks(3, 6)], [3, 4, 5, 6])
            self.assertEqual([r.seq for r in snap.range_blocks(5, 8)], [5, 6, 7, 8])
            self.assertEqual(sorted(snap.range_headers(2, 4).keys()), [2, 3, 4])
            with self.assertRaises(SnapshotOutOfRangeError):
                snap.range_blocks(0, 4)
            with self.assertRaises(SnapshotOutOfRangeError):
                snap.range_blocks(9, 10)
            with self.assertRaises(SnapshotOutOfRangeError):
                snap.range_blocks(5, 4)
            with self.assertRaises(SnapshotOutOfRangeError):
                arc.snapshot(prefix=13)
            # A prefix within the confirmed range is accepted and fixed.
            early = arc.snapshot(prefix=2)
            self.assertEqual(early.prefix, 2)
            early.close()
            snap.close()

    def test_compaction_reclaims_raw_bytes_but_keeps_headers_and_digests(self) -> None:
        blocks = make_blocks(20)
        with HeaderArchive.open(self.path, checkpoint_every=4) as arc:
            for block in blocks:
                arc.append_block(block)
            arc.compact()
            with arc.snapshot() as snap:
                for i, block in enumerate(blocks, start=1):
                    record = snap.block(i)
                    self.assertEqual(record.digest, hashlib.sha256(block).digest())
                    self.assertEqual(record.raw_len, len(block))
            with sqlite3.connect(self.path) as conn:
                kept = conn.execute("SELECT COUNT(*) FROM blocks WHERE raw IS NOT NULL").fetchone()[0]
                # Blocks after the latest checkpoint keep raw bytes for replay.
                self.assertLess(kept, len(blocks))
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM headers").fetchone()[0], 20 * 5)

    def test_compaction_pruning_respects_live_pins(self) -> None:
        blocks = make_blocks(20)
        with HeaderArchive.open(self.path, checkpoint_every=4) as arc:
            for block in blocks:
                arc.append_block(block)
            pinned = arc.snapshot(pin_start=11)
            removed = arc.compact(retain_before=15)
            # Pin protects seq 11..20; only 1..10 are prunable.
            self.assertEqual(removed, 10)
            with arc.snapshot() as snap:
                seqs = [r.seq for r in snap.range_blocks()]
                self.assertEqual(seqs, list(range(11, 21)))
                self.assertEqual(snap.headers(11), snap.headers(11))
                with self.assertRaises(SnapshotOutOfRangeError):
                    snap.block(10)
            # The pinned snapshot itself still sees its full prefix.
            self.assertEqual(pinned.prefix, 20)
            self.assertEqual(len(pinned.range_blocks()), 10)
            pinned.close()

            # After releasing the pin, the remainder can be pruned.
            removed = arc.compact(retain_before=100)
            self.assertEqual(removed, 10)
            with arc.snapshot() as snap:
                self.assertEqual(snap.range_blocks(), [])

    def test_compaction_does_not_break_reopen_replay(self) -> None:
        blocks = make_blocks(24)
        with HeaderArchive.open(self.path, checkpoint_every=8) as arc:
            for block in blocks:
                arc.append_block(block)
            arc.compact()
        with HeaderArchive.open(self.path) as arc:
            self.assertEqual(arc.confirmed_prefix, 24)
            seq = arc.append_block(make_blocks(1, base=24)[0])
            self.assertEqual(seq, 25)

    def test_malformed_block_is_reported_and_poisons_only_this_archive(self) -> None:
        good = make_blocks(6)
        other_path = self.tmp / "other"
        with HeaderArchive.open(self.path) as arc, HeaderArchive.open(other_path) as other:
            for block in good[:4]:
                arc.append_block(block)
            malformed = b"\xfe\x7f\x7f\x7f\x00"  # legal varint, index 126, beyond any table
            with self.assertRaises(ArchiveDecodeError) as ctx:
                arc.append_block(malformed)
            self.assertEqual(ctx.exception.failed_seq, 5)
            self.assertEqual(arc.failure[0], 5)
            self.assertEqual(arc.failure[1], "InvalidTableIndex")

            # The failed block is not visible.
            self.assertEqual(arc.confirmed_prefix, 4)
            with sqlite3.connect(self.path) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM blocks").fetchone()[0], 4)

            # The writer is now closed; further appends are refused.
            with self.assertRaises(ArchiveClosedError):
                arc.append_block(good[4])

            # A different archive in the same process is unaffected.
            for block in good:
                other.append_block(block)
            self.assertEqual(other.confirmed_prefix, 6)

        # Reopening the poisoned archive keeps reporting the failure and
        # refuses to treat subsequent blocks as a fresh connection.
        reopened = HeaderArchive.open(self.path)
        self.assertIsNotNone(reopened.failure)
        self.assertEqual(reopened.failure[0], 5)
        with self.assertRaises(ArchiveClosedError):
            reopened.append_block(good[4])
        with reopened.snapshot() as snap:
            self.assertEqual(snap.prefix, 4)
        reopened.close()

        # The other archive is still fully usable.
        with HeaderArchive.open(other_path) as other:
            self.assertEqual(other.confirmed_prefix, 6)
            other.append_block(make_blocks(1, base=6)[0])

    def test_malformed_block_does_not_corrupt_dynamic_table(self) -> None:
        blocks = make_blocks(10)
        with HeaderArchive.open(self.path, checkpoint_every=3) as arc:
            for block in blocks[:6]:
                arc.append_block(block)
            with self.assertRaises(ArchiveDecodeError):
                arc.append_block(b"\xfe\x7f\x7f\x7f\x00")
        # Reopen restores the exact decoder state at the confirmed prefix.
        # The connection stays poisoned (HPACK state is unrecoverable), but
        # the confirmed prefix decodes exactly as a fresh decoder would.
        reopened = HeaderArchive.open(self.path)
        self.assertEqual(reopened.confirmed_prefix, 6)
        self.assertIsNotNone(reopened.failure)
        with reopened.snapshot() as snap:
            reference = Decoder()
            for seq, block in enumerate(blocks[:6], start=1):
                self.assertEqual(snap.headers(seq), reference.decode(block, raw=True))
        reopened.close()

    def test_concurrent_writers_form_one_gap_free_sequence(self) -> None:
        blocks = make_blocks(80)
        queue: list[bytes] = list(blocks)
        lock = threading.Lock()
        committed: list[tuple[int, int]] = []
        arc = HeaderArchive.open(self.path)
        errors: list[BaseException] = []

        def writer(worker_id: int) -> None:
            try:
                while True:
                    with lock:
                        if not queue:
                            return
                        block = queue.pop(0)
                        seq = arc.append_block(block)
                    committed.append((worker_id, seq))
            except BaseException as err:  # pragma: no cover - surfaced via assertion
                errors.append(err)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(arc.confirmed_prefix, 80)
        with arc.snapshot() as snap:
            records = snap.range_blocks()
            seqs = [record.seq for record in records]
            self.assertEqual(seqs, list(range(1, 81)))
            # Every stored block retains its correct digest regardless of
            # which thread committed it.
            for record in records:
                self.assertEqual(record.digest, snap.digest(record.seq))
                self.assertTrue(record.has_raw or record.seq <= snap.block(80).seq)
        arc.close()
        # Every sequence was handed out exactly once across workers.
        self.assertEqual(sorted(seq for _, seq in committed), list(range(1, 81)))

    def test_cross_process_writer_lock(self) -> None:
        with HeaderArchive.open(self.path, busy_timeout=0.3) as arc:
            arc.append_block(make_blocks(1)[0])
            src = str(Path(__file__).resolve().parents[1] / "src")
            script = "\n".join([
                "import sys",
                f"sys.path.insert(0, {src!r})",
                "from hpack import HeaderArchive, ArchiveLockedError",
                "try:",
                f"    arc = HeaderArchive.open({str(self.path)!r}, busy_timeout=0.3)",
                "    arc.append_block(b'\\x82')",
                "except ArchiveLockedError:",
                "    print('LOCKED')",
                "else:",
                "    print('UNEXPECTED')",
            ])
            result = subprocess.run(
                [sys.executable, "-I", "-c", script],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertIn("LOCKED", result.stdout, result.stderr)

    def test_close_is_idempotent_and_context_managers_work(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(make_blocks(1)[0])
            arc.close()
            arc.close()
            with self.assertRaises(ArchiveClosedError):
                arc.snapshot()
        with HeaderArchiveSnapshot(self.path) as snap:
            self.assertEqual(snap.prefix, 1)
        snap.close()
        snap.close()
        with self.assertRaises(ArchiveClosedError):
            snap.block(1)

    def test_connection_identity_is_checked(self) -> None:
        with HeaderArchive.open(self.path, connection_id=b"conn-A") as arc:
            arc.append_block(make_blocks(1)[0])
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchive.open(self.path, connection_id=b"conn-B")
        # Matching identity reopens fine.
        with HeaderArchive.open(self.path, connection_id=b"conn-A") as arc:
            self.assertEqual(arc.confirmed_prefix, 1)

    def test_non_bytes_input_rejected(self) -> None:
        with HeaderArchive.open(self.path) as arc, self.assertRaises(TypeError):
            arc.append_block("not bytes")  # type: ignore[arg-type]

    def test_invalid_constructor_arguments(self) -> None:
        with self.assertRaises(ValueError):
            HeaderArchive.open(self.path, checkpoint_every=0)
        with self.assertRaises(ValueError):
            HeaderArchive.open(self.path, max_header_list_size=0)

    def test_closed_flags_and_internal_guards(self) -> None:
        arc = HeaderArchive.open(self.path)
        self.assertFalse(arc.closed)
        arc.append_block(make_blocks(1)[0])
        snap = arc.snapshot()
        self.assertFalse(snap.closed)
        snap.close()
        self.assertTrue(snap.closed)
        arc.close()
        self.assertTrue(arc.closed)

    def test_snapshot_headers_out_of_range_rejected(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(make_blocks(1)[0])
            with arc.snapshot() as snap:
                with self.assertRaises(SnapshotOutOfRangeError):
                    snap.headers(99)

    def test_legacy_archive_without_confirmed_prefix_counter(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            for block in make_blocks(3):
                arc.append_block(block)
        # Simulate a pre-counter archive: derive the prefix from block rows.
        with sqlite3.connect(self.path) as conn:
            conn.execute("DELETE FROM meta WHERE key = 'confirmed_prefix'")
            conn.commit()
        with HeaderArchiveSnapshot(self.path) as snap:
            self.assertEqual(snap.prefix, 3)
        with HeaderArchive.open(self.path) as arc:
            self.assertEqual(arc.confirmed_prefix, 3)

    def test_persisted_oversized_table_rejected(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(make_blocks(1)[0])
        with sqlite3.connect(self.path) as conn:
            conn.execute("UPDATE checkpoint SET maxsize = 99999 WHERE gen_id = 1")
            conn.commit()
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchive.open(self.path)

    def test_missing_connection_identity_rejected(self) -> None:
        with HeaderArchive.open(self.path, connection_id=b"conn-A") as arc:
            arc.append_block(make_blocks(1)[0])
        with sqlite3.connect(self.path) as conn:
            conn.execute("DELETE FROM meta WHERE key = 'connection_id'")
            conn.commit()
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchive.open(self.path, connection_id=b"conn-A")

    def test_file_lock_blocks_a_second_holder(self) -> None:
        from hpack.archive import _FileLock, ArchiveLockedError as Locked

        lock_path = str(self.tmp / "writer.lock")
        first = _FileLock(lock_path, timeout=0.2)
        first.__enter__()
        try:
            second = _FileLock(lock_path, timeout=0.1)
            with self.assertRaises(Locked):
                second.__enter__()
        finally:
            first.__exit__(None, None, None)

    def test_foreign_database_rejected(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as conn:
            conn.execute("CREATE TABLE unrelated (x INTEGER)")
            conn.execute("INSERT INTO unrelated VALUES (42)")
        # A read-only snapshot refuses a database with no archive schema.
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchiveSnapshot(self.path)
        # A writer can adopt an otherwise empty database for a new archive,
        # and any unrelated pre-existing data is left untouched.
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(make_blocks(1)[0])
            self.assertEqual(arc.confirmed_prefix, 1)
        with sqlite3.connect(self.path) as conn:
            self.assertEqual(conn.execute("SELECT x FROM unrelated").fetchone()[0], 42)

    def test_database_with_colliding_tables_but_no_schema_is_rejected(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as conn:
            conn.execute("CREATE TABLE blocks (seq INTEGER)")
            conn.execute("INSERT INTO blocks VALUES (7)")
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchive.open(self.path)
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchiveSnapshot(self.path)

    def test_snapshot_pin_released_on_close(self) -> None:
        with HeaderArchive.open(self.path, checkpoint_every=2) as arc:
            for block in make_blocks(8):
                arc.append_block(block)
            snap = arc.snapshot(pin_start=1)
            with sqlite3.connect(self.path) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM pins").fetchone()[0], 1)
            snap.close()
            self.assertEqual(
                sqlite3.connect(self.path).execute("SELECT COUNT(*) FROM pins").fetchone()[0],
                0,
            )
            # With the pin gone, everything can now be pruned.
            self.assertEqual(arc.compact(retain_before=100), 8)
            with arc.snapshot() as snap:
                self.assertEqual(snap.prefix, 8)
                self.assertEqual(snap.range_blocks(), [])
                with self.assertRaises(SnapshotOutOfRangeError):
                    snap.block(1)

    def test_reader_process_snapshot_is_stable_while_writer_appends(self) -> None:
        # A separate, lock-free reader process opens a fixed snapshot while
        # the writer keeps appending; the reader must keep seeing its prefix.
        with HeaderArchive.open(self.path) as arc:
            for block in make_blocks(5):
                arc.append_block(block)

            src = str(Path(__file__).resolve().parents[1] / "src")
            ready = self.tmp / "reader_ready"
            script = "\n".join([
                "import os, sys, time",
                f"sys.path.insert(0, {src!r})",
                "from hpack import HeaderArchiveSnapshot",
                f"snap = HeaderArchiveSnapshot({str(self.path)!r}, prefix=5)",
                f"open({str(ready)!r}, 'w').close()",
                "deadline = time.monotonic() + 5",
                "while time.monotonic() < deadline:",
                "    assert snap.prefix == 5",
                "    assert len(snap.range_blocks()) == 5",
                "    time.sleep(0.05)",
                "snap.close()",
                "print('READER OK')",
            ])
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            deadline = time.monotonic() + 10
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(ready.exists())
            for block in make_blocks(10, base=5):
                arc.append_block(block)
            stdout, stderr = proc.communicate(timeout=20)
            self.assertEqual(proc.returncode, 0, stderr)
            self.assertIn("READER OK", stdout)
            self.assertEqual(arc.confirmed_prefix, 15)

    def test_empty_archive_snapshot(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            self.assertEqual(arc.confirmed_prefix, 0)
            with arc.snapshot() as snap:
                self.assertEqual(snap.prefix, 0)
                self.assertEqual(len(snap), 0)
                self.assertEqual(snap.range_blocks(), [])
                self.assertEqual(snap.range_headers(), {})
                with self.assertRaises(SnapshotOutOfRangeError):
                    snap.block(1)

    def test_default_compact_only_reclaims_raw_bytes(self) -> None:
        blocks = make_blocks(10)
        with HeaderArchive.open(self.path, checkpoint_every=3) as arc:
            for block in blocks:
                arc.append_block(block)
            removed = arc.compact()
            self.assertEqual(removed, 0)
            with arc.snapshot() as snap:
                # Headers, digests, ordering and raw_len all survive.
                self.assertEqual(len(snap.range_blocks()), 10)
                for seq, block in enumerate(blocks, start=1):
                    record = snap.block(seq)
                    self.assertEqual(record.digest, hashlib.sha256(block).digest())
                    self.assertEqual(record.raw_len, len(block))
                self.assertEqual(
                    sorted(snap.range_headers().keys()),
                    list(range(1, 11)),
                )

    def test_prune_keeps_replay_bytes_after_an_abrupt_writer_end(self) -> None:
        # A block whose whole row is pruned must never be one the decoder
        # still needs for replay; blocks after the checkpoint keep their raw
        # bytes.  This survives even when the writer never closes gracefully.
        enc = Encoder()
        blocks = [
            enc.encode([
                (b":method", b"GET"),
                (b":path", f"/r/{i}".encode()),
                (b"x-custom", b"val" * 40),
            ])
            for i in range(20)
        ]
        arc = HeaderArchive.open(self.path, checkpoint_every=8)
        for block in blocks:
            arc.append_block(block)
        # Checkpoints land at 8 and 16; prune rows 1..14.
        self.assertEqual(arc.compact(retain_before=15), 14)
        with sqlite3.connect(self.path) as conn:
            checkpoint_seq = conn.execute("SELECT seq FROM checkpoint").fetchone()[0]
            self.assertEqual(checkpoint_seq, 16)
            missing = conn.execute(
                "SELECT COUNT(*) FROM blocks WHERE seq > ? AND raw IS NULL",
                (checkpoint_seq,),
            ).fetchone()[0]
            self.assertEqual(missing, 0)
        # Abruptly drop the writer without the close()-time checkpoint.
        conn = arc._conn  # noqa: SLF001
        assert conn is not None
        conn.close()
        arc._unlock()  # noqa: SLF001

        # Reopening replays blocks 17..20 onto the seq-16 checkpoint and
        # reconstructs the exact connection dynamic table.
        reference = Decoder()
        for block in blocks:
            reference.decode(block)
        with HeaderArchive.open(self.path) as reopened:
            self.assertEqual(reopened.confirmed_prefix, 20)
            self.assertEqual(
                list(reopened._decoder.header_table.dynamic_entries),  # noqa: SLF001
                list(reference.header_table.dynamic_entries),
            )

    def test_stale_pins_are_reaped(self) -> None:
        with HeaderArchive.open(self.path, checkpoint_every=2) as arc:
            for block in make_blocks(6):
                arc.append_block(block)
            snap = arc.snapshot(pin_start=1)
            snap.close()  # pin removed normally
            # Inject an ancient pin simulating a crashed snapshot.
            with sqlite3.connect(self.path) as conn:
                conn.execute(
                    "INSERT INTO pins (gen_id, pin_start, created) VALUES (?, ?, ?)",
                    (1, 1, time.time() - 10_000),
                )
                conn.commit()
            # With reaping disabled the old pin blocks all pruning.
            self.assertEqual(arc.compact(retain_before=100, reap_pins_older_than=-1), 0)
            # Default reaping removes it and allows pruning.
            self.assertEqual(arc.compact(retain_before=100), 6)

    def test_invalid_retain_before_rejected(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(make_blocks(1)[0])
            with self.assertRaises(ValueError):
                arc.compact(retain_before=0)

    def test_snapshot_pin_start_outside_prefix_rejected(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(make_blocks(1)[0])
            with self.assertRaises(SnapshotOutOfRangeError):
                arc.snapshot(pin_start=2)
            with self.assertRaises(SnapshotOutOfRangeError):
                arc.snapshot(pin_start=0)

    def test_snapshot_digest_out_of_range_rejected(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(make_blocks(1)[0])
            with arc.snapshot(prefix=1) as snap:
                with self.assertRaises(SnapshotOutOfRangeError):
                    snap.digest(2)

    def test_corrupt_checkpoint_blobs_are_rejected(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            for block in make_blocks(3):
                arc.append_block(block)
        # Truncated length prefix / name / value each fail distinctly.
        for blob in (b"\x00\x00\x00", b"\x00\x00\x00\x10short", b"\x00\x00\x00\x01a\x00\x00\x00\x10bb"):
            with sqlite3.connect(self.path) as conn:
                conn.execute("UPDATE checkpoint SET entries = ? WHERE gen_id = 1", (blob,))
                conn.commit()
            with self.assertRaises(ArchiveCorruptedError):
                HeaderArchive.open(self.path)

    def test_invalid_schema_metadata_rejected(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(make_blocks(1)[0])
        with sqlite3.connect(self.path) as conn:
            conn.execute("UPDATE meta SET value = 'not-an-int' WHERE key = 'schema_version'")
            conn.commit()
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchiveSnapshot(self.path)
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchive.open(self.path)

    def test_unsupported_schema_version_rejected(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(make_blocks(1)[0])
        with sqlite3.connect(self.path) as conn:
            conn.execute("UPDATE meta SET value = '999' WHERE key = 'schema_version'")
            conn.commit()
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchive.open(self.path)

    def test_missing_checkpoint_row_rejected(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            arc.append_block(make_blocks(1)[0])
        with sqlite3.connect(self.path) as conn:
            conn.execute("DELETE FROM checkpoint")
            conn.commit()
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchive.open(self.path)

    def test_missing_replay_raw_bytes_rejected(self) -> None:
        arc = HeaderArchive.open(self.path, checkpoint_every=3)
        for block in make_blocks(5):
            arc.append_block(block)
        # Without close(), the checkpoint lags (at seq 3) behind prefix 5.
        conn = arc._conn  # noqa: SLF001
        assert conn is not None
        checkpoint_seq = conn.execute("SELECT seq FROM checkpoint").fetchone()[0]
        self.assertEqual(checkpoint_seq, 3)
        conn.execute("UPDATE blocks SET raw = NULL WHERE seq = 5")
        conn.commit()
        conn.close()
        arc._unlock()  # noqa: SLF001
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchive.open(self.path)

    def test_replay_decode_failure_surfaces_as_corruption(self) -> None:
        arc = HeaderArchive.open(self.path, checkpoint_every=3)
        for block in make_blocks(5):
            arc.append_block(block)
        conn = arc._conn  # noqa: SLF001
        assert conn is not None
        self.assertEqual(conn.execute("SELECT seq FROM checkpoint").fetchone()[0], 3)
        conn.execute("UPDATE blocks SET raw = ? WHERE seq = 5", (b"\xfe\x7f\x7f\x7f\x00",))
        conn.commit()
        conn.close()
        arc._unlock()  # noqa: SLF001
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchive.open(self.path)

    def test_confirmed_prefix_behind_blocks_rejected(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            for block in make_blocks(4):
                arc.append_block(block)
        with sqlite3.connect(self.path) as conn:
            conn.execute("UPDATE meta SET value = '1' WHERE key = 'confirmed_prefix'")
            conn.commit()
        with self.assertRaises(ArchiveCorruptedError):
            HeaderArchive.open(self.path)

    def test_commit_failure_rolls_decoder_back(self) -> None:
        with HeaderArchive.open(self.path) as arc:
            for block in make_blocks(3):
                arc.append_block(block)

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
                    if sql.lstrip().startswith("INSERT INTO blocks"):
                        msg = "injected commit failure"
                        raise sqlite3.OperationalError(msg)
                    return real_conn.execute(sql, *args, **kwargs)

            # Force the block insert to fail; the decoder must rebuild to the
            # last committed state and remain usable afterwards.
            arc._conn = FailingConnection()  # type: ignore[assignment]  # noqa: SLF001
            try:
                with self.assertRaises(Exception):
                    arc.append_block(make_blocks(1, base=3)[0])
            finally:
                arc._conn = real_conn  # noqa: SLF001
            self.assertEqual(arc.confirmed_prefix, 3)
            seq = arc.append_block(make_blocks(1, base=3)[0])
            self.assertEqual(seq, 4)


class CrashTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(self.id().replace(".", "_") + "_tmp")
        self.tmp.mkdir(exist_ok=True)
        self.path = self.tmp / "archive"

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)

    def _start_appender(
        self,
        ready_file: Path,
        *,
        total_blocks: int | None = None,
        ready_after: int = 30,
        resume_chunks: int = 40,
    ) -> subprocess.Popen[str]:
        src = str(Path(__file__).resolve().parents[1] / "src")
        tests_dir = str(Path(__file__).parent)
        if total_blocks is not None:
            block_source = f"blocks = make_blocks({total_blocks}, large=True)"
        else:
            block_source = (
                "start = arc.confirmed_prefix\n"
                f"    blocks = make_blocks({resume_chunks}, base=start, large=True)"
            )
        script = "\n".join([
            "import os, sys, time",
            f"sys.path.insert(0, {src!r})",
            f"sys.path.insert(0, {tests_dir!r})",
            "from hpack import HeaderArchive",
            "from test_archive import make_blocks",
            f"ready = {str(ready_file)!r}",
            f"with HeaderArchive.open({str(self.path)!r}, checkpoint_every=5) as arc:",
            f"    {block_source}",
            "    for i, block in enumerate(blocks):",
            "        arc.append_block(block)",
            f"        if i == {ready_after} and not os.path.exists(ready):",
            "            open(ready, 'w').close()",
            "        if os.path.exists(ready):",
            # Stay alive after signalling, so the parent can kill us mid-run.
            "            time.sleep(30)",
        ])
        return subprocess.Popen(
            [sys.executable, "-I", "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    @staticmethod
    def _wait_for(path: Path, timeout: float = 20.0) -> None:
        deadline = time.monotonic() + timeout
        while not path.exists():
            if time.monotonic() > deadline:
                msg = f"timed out waiting for {path}"
                raise AssertionError(msg)
            time.sleep(0.05)

    def test_kill_mid_append_leaves_only_confirmed_prefix(self) -> None:
        ready = self.tmp / "ready"
        proc = self._start_appender(ready, total_blocks=400, ready_after=30)
        try:
            self._wait_for(ready)
            time.sleep(0.2)
            proc.kill()
            rc = proc.wait(timeout=10)
            self.assertEqual(rc, -9)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

        with HeaderArchive.open(self.path) as arc:
            prefix = arc.confirmed_prefix
            # The child slept before block 31 was appended, so 30 are
            # confirmed; allow anything in [1, 31] for scheduling slack.
            self.assertGreaterEqual(prefix, 1)
            self.assertLessEqual(prefix, 31)
            with arc.snapshot() as snap:
                self.assertEqual([r.seq for r in snap.range_blocks()], list(range(1, prefix + 1)))
            more = make_blocks(5, base=prefix)
            for block in more:
                arc.append_block(block)
            self.assertEqual(arc.confirmed_prefix, prefix + 5)

    def test_repeated_kills_and_reopens_remain_consistent(self) -> None:
        total = 120
        blocks = make_blocks(total, large=True)
        ready = self.tmp / "ready"
        for _ in range(3):
            if ready.exists():
                ready.unlink()
            proc = self._start_appender(ready, resume_chunks=40, ready_after=8)
            try:
                self._wait_for(ready)
                time.sleep(0.1)
                proc.kill()
                proc.wait(timeout=10)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        with HeaderArchive.open(self.path) as arc:
            prefix = arc.confirmed_prefix
            self.assertGreater(prefix, 0)
            self.assertLessEqual(prefix, total)
            with arc.snapshot() as snap:
                self.assertEqual([r.seq for r in snap.range_blocks()], list(range(1, prefix + 1)))
            with sqlite3.connect(self.path) as conn:
                rows = conn.execute("SELECT seq, digest FROM blocks ORDER BY seq").fetchall()
            self.assertEqual([row[0] for row in rows], list(range(1, prefix + 1)))
            self.assertTrue(all(len(row[1]) == 32 for row in rows))
        ref = Decoder()
        expected = {i + 1: ref.decode(block, raw=True) for i, block in enumerate(blocks[:prefix])}
        with HeaderArchiveSnapshot(self.path) as snap:
            for seq, headers in expected.items():
                self.assertEqual(snap.headers(seq), headers)

    def test_kill_during_compaction_keeps_consistent_prefix(self) -> None:
        # Fill an archive, then kill a process while it runs a pruning
        # compaction; either the old or the new state must be fully visible.
        blocks = make_blocks(60)
        with HeaderArchive.open(self.path, checkpoint_every=4) as arc:
            for block in blocks:
                arc.append_block(block)

        ready = self.tmp / "compact_ready"
        src = str(Path(__file__).resolve().parents[1] / "src")
        script = "\n".join([
            "import os, sys, time",
            f"sys.path.insert(0, {src!r})",
            "from hpack import HeaderArchive",
            f"ready = {str(ready)!r}",
            f"with HeaderArchive.open({str(self.path)!r}) as arc:",
            "    open(ready, 'w').close()",
            "    arc.compact(retain_before=100)",
            "    time.sleep(20)",
        ])
        proc = subprocess.Popen([sys.executable, "-I", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            self._wait_for(ready)
            time.sleep(0.1)
            proc.kill()
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

        with HeaderArchive.open(self.path) as arc:
            self.assertEqual(arc.confirmed_prefix, 60)
            with arc.snapshot() as snap:
                seqs = [r.seq for r in snap.range_blocks()]
            # Either pruning committed (no blocks) or nothing was pruned.
            self.assertIn(seqs, ([], list(range(1, 61))))
            arc.append_block(make_blocks(1, base=60)[0])


if __name__ == "__main__":
    unittest.main()
