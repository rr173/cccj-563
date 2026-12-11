"""
Acceptance test for judging a partially captured HPACK stream against 4,096
on-demand candidate prefixes.

The scenario runs in a *separate* process (see ``capture_large_worker.py``) so
the RSS baseline is measured on an interpreter that has imported ``hpack`` but
has not yet received a single prefix.  From that baseline until the full review
of every recorded block finishes, the peak RSS (``VmHWM``) may grow by at most
32 MiB.

The worker registers 4,096 prefixes against a 16 KiB dynamic-table limit, each
adding three shared 4 KiB header values plus one unique short value, feeds 32
captured blocks (some only compatible with a subset of prefixes), rejects a bad
block that fails under every candidate and fills the same position afterwards,
and finally re-queries every block's interpretation groups.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

PREFIX_COUNT = 4096
SHALLOW_COUNT = 3072
BLOCK_COUNT = 32
MAX_TABLE_SIZE = 16 * 1024
MAX_HEADER_LIST_SIZE = 256 * 1024
MAX_RSS_GROWTH_KIB = 32 * 1024
WORKER = Path(__file__).with_name("capture_large_worker.py")

pytestmark = pytest.mark.skipif(
    not Path("/proc/self/status").exists(),
    reason="RSS acceptance test relies on Linux /proc accounting",
)


def _run_worker(spec: dict, tmp_path: Path) -> dict:
    spec_path = tmp_path / "capture-spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-I", str(WORKER), str(spec_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok", payload
    return payload


def test_4096_prefixes_within_rss_budget_and_semantics(tmp_path: Path) -> None:
    payload = _run_worker(
        {
            "prefix_count": PREFIX_COUNT,
            "shallow_count": SHALLOW_COUNT,
            "block_count": BLOCK_COUNT,
            "max_table_size": MAX_TABLE_SIZE,
            "max_header_list_size": MAX_HEADER_LIST_SIZE,
            # A truncated literal: every candidate must reject it.
            "bad_block": "\x00\x05ab",
            "bad_at": 7,
        },
        tmp_path,
    )

    # Every prefix was registered and the deep class survives the split block.
    assert payload["prefix_count"] == PREFIX_COUNT
    assert payload["live_prefixes"] == PREFIX_COUNT - SHALLOW_COUNT
    assert payload["recorded_blocks"] == BLOCK_COUNT + 1
    assert payload["rejected_at"] == 8

    # The hard RSS requirement: baseline is before any prefix is received.
    assert payload["rss_delta_kib"] <= MAX_RSS_GROWTH_KIB, payload


def test_invalid_huffman_bad_block_is_rejected_at_scale(tmp_path: Path) -> None:
    # Literal name, Huffman marker set, length 1, invalid Huffman byte.
    payload = _run_worker(
        {
            "prefix_count": 256,
            "shallow_count": 128,
            "block_count": BLOCK_COUNT,
            "max_table_size": MAX_TABLE_SIZE,
            "max_header_list_size": MAX_HEADER_LIST_SIZE,
            "bad_block": "\x00\x81\xff",
            "bad_at": 0,
        },
        tmp_path,
    )
    assert payload["rejected_at"] == 1
    assert payload["recorded_blocks"] == BLOCK_COUNT + 1
    assert payload["rss_delta_kib"] <= MAX_RSS_GROWTH_KIB, payload
