"""
Standalone worker for the multi-prefix capture session's scale acceptance test.

It runs in its own process (launched by ``test_capture_large.py``) and builds
4,096 candidate prefixes on demand.  Each prefix adds three shared 4 KiB header
values and one unique short value to a 16 KiB dynamic table; the prefixes are
split into two table-depth classes so some captured blocks are only compatible
with a subset of them.  RSS is measured immediately before the first prefix is
received; the process peak (``VmHWM``) minus that baseline must stay within the
32 MiB budget.

Usage::

    python -I capture_large_worker.py <spec-file>

The spec file is JSON with the keys:

``prefix_count``
    Number of candidate prefixes to register (4096 in the acceptance run).
``shallow_count``
    How many prefixes use the shallow (four-entry) dynamic table; the rest use
    a deeper table that can resolve one additional dynamic index.
``block_count``
    Number of captured blocks to feed (32).
``max_table_size`` / ``max_header_list_size``
    Shared session limits.
``bad_block``
    Latin-1 text of a block rejected by every candidate at the injected
    position, followed by a valid replacement block.
``bad_at``
    Zero-based index among the valid blocks where the bad block is attempted
    first; the replacement occupies that recorded position.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from hpack import BlockRejectedError, CaptureSession, Encoder


def _read_rss() -> tuple[int, int]:
    rss = hwm = 0
    with open("/proc/self/status", encoding="ascii") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1])
    return rss, hwm


def _build_prefix(unique_value: bytes, *, deep: bool, max_table_size: int) -> list[bytes]:
    encoder = Encoder()
    encoder.header_table_size = max_table_size
    blocks: list[bytes] = []
    # Three shared 4 KiB header values.
    for index in range(3):
        blocks.append(encoder.encode([(f"x-shared-{index}".encode(), b"v" * 4096)]))
    # One prefix-specific short value, always the most recent dynamic entry.
    blocks.append(encoder.encode([(b"x-unique", unique_value)]))
    if deep:
        # Deep prefixes carry one more short entry, so their table reaches a
        # dynamic index the shallow prefixes cannot resolve.
        blocks.append(encoder.encode([(b"x-extra", unique_value + b"-x")]))
    return blocks


def main(spec_path: str) -> int:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    prefix_count = int(spec["prefix_count"])
    shallow_count = int(spec["shallow_count"])
    block_count = int(spec["block_count"])
    max_table_size = int(spec["max_table_size"])
    max_header_list_size = int(spec["max_header_list_size"])
    bad_block = spec["bad_block"].encode("latin-1")
    bad_at = int(spec["bad_at"])

    # Baseline: an interpreter that has imported hpack but has not received a
    # single candidate prefix yet.
    baseline_rss, _ = _read_rss()

    session = CaptureSession(
        max_table_size=max_table_size,
        max_header_list_size=max_header_list_size,
    )

    # Prefixes are delivered on demand, split into shallow and deep classes.
    for candidate in range(prefix_count):
        unique = f"u{candidate:04x}".encode("ascii")
        deep = candidate >= shallow_count
        assert session.add_prefix(
            candidate,
            _build_prefix(unique, deep=deep, max_table_size=max_table_size),
        ) is True
    assert len(session.compatible_prefixes) == prefix_count

    # Dynamic layout after the prefix:
    #   shallow: indices 62..65 (four entries, index 62 = unique value)
    #   deep:    indices 62..66 (five entries, index 66 = x-extra)
    # A block referencing dynamic index 66 therefore only decodes under the
    # deep prefixes, eliminating every shallow candidate in one step.
    eliminate_shallow = bytes([0xC2])  # indexed representation, index 66

    blocks: list[bytes] = []
    eliminated = False
    for index in range(block_count):
        modulo = index % 5
        if modulo == 0:
            # The compatibility split must happen before any block mutates the
            # dynamic tables: deep prefixes resolve index 66, shallow ones fail.
            blocks.append(eliminate_shallow)
            eliminated = True
        elif modulo == 1:
            # Reference each surviving prefix's unique entry (index 62): valid
            # for all of them but a different header under every prefix.
            blocks.append(bytes([0xBE]))
        elif modulo == 2:
            # A static-table reference every prefix decodes identically.
            blocks.append(bytes([0x82 + modulo]))
        elif modulo == 3:
            # An incremental literal with a literal name: identical headers
            # everywhere, while updating every surviving dynamic table.
            encoder = Encoder()
            blocks.append(encoder.encode([(f"x-block-{index}".encode(), b"literal")]))
        else:
            # A never-indexed literal: no table mutation, never-indexed flag.
            blocks.append(b"\x10\x01x\x03niv")
    assert eliminated

    # Inject the bad block before its designated position.  It must be rejected
    # wholesale (every surviving prefix fails), leaving the position waiting and
    # the candidate set untouched; the valid replacement is then accepted.
    rejected_at = None
    live_before: set | None = None
    for index, block in enumerate(blocks):
        if index == bad_at:
            recorded_before = session.recorded_block_count
            live_before = set(session.compatible_prefixes)
            try:
                session.feed_block(bad_block)
            except BlockRejectedError as error:
                rejected_at = error.position
            else:
                msg = "bad block was unexpectedly accepted"
                raise AssertionError(msg)
            assert session.recorded_block_count == recorded_before
            assert set(session.compatible_prefixes) == live_before
        session.feed_block(block)

    assert session.recorded_block_count == block_count
    assert rejected_at == bad_at + 1

    # After the first split block, exactly the deep prefixes remain.
    deep_ids = set(range(shallow_count, prefix_count))
    assert set(session.compatible_prefixes) == deep_ids

    # Full review pass: every recorded block answers with groups whose member
    # prefixes are still live, and the unique-entry blocks carry one distinct
    # interpretation per surviving prefix.
    review = session.query_all()
    assert len(review) == block_count
    live = set(session.compatible_prefixes)
    for position, groups in enumerate(review, start=1):
        members: set = set()
        for group in groups:
            assert group.prefixes  # empty groups never survive a query
            assert set(group.prefixes) <= live
            members.update(group.prefixes)
        assert members == live, f"block {position} members diverge from the live set"

    # The first unique-entry block (position 2, immediately after the split)
    # resolves index 62 to each surviving (deep) prefix's distinct x-extra
    # value: one group per surviving prefix.  Later table mutations may
    # converge the readings.
    first_unique = session.query_block(2)
    assert len(first_unique) == len(live)
    assert {group.interpretation.fields[0].value for group in first_unique} == {
        f"u{candidate:04x}-x".encode("ascii") for candidate in live
    }

    # Field metadata spot checks on a never-indexed block (positions 5, 10, ...).
    groups = session.query_block(5)
    field = groups[0].interpretation.fields[0]
    assert field.name == b"x"
    assert field.value == b"niv"
    assert field.never_indexed is True
    assert field.position == 0
    assert field.ordinal == 0

    # A rejected position stays fillable: a bad attempt at the new position
    # changes nothing, then a valid block is accepted.
    try:
        session.feed_block(b"\xbf\xff\x7e")
    except BlockRejectedError:
        pass
    else:
        msg = "expected the trailing bad block to be rejected"
        raise AssertionError(msg)
    assert session.recorded_block_count == block_count
    session.feed_block(bytes([0x84]))
    assert session.recorded_block_count == block_count + 1

    _, peak_hwm = _read_rss()
    print(json.dumps({
        "status": "ok",
        "baseline_rss_kib": baseline_rss,
        "peak_hwm_kib": peak_hwm,
        "rss_delta_kib": peak_hwm - baseline_rss,
        "prefix_count": prefix_count,
        "shallow_count": shallow_count,
        "deep_count": prefix_count - shallow_count,
        "recorded_blocks": session.recorded_block_count,
        "live_prefixes": len(session.compatible_prefixes),
        "rejected_at": rejected_at,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
