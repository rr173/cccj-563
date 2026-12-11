"""
Acceptance test for streaming export of a single 96 MiB header value.

The compressed blocks are generated in this (parent) process and written to
disk, then decoded in a *separate* exporter process that reads them as
fragments of at most 64 KiB -- input therefore originates out of process, as
on a real capture terminal.  From the moment the child starts reading the
block until it returns, its peak RSS (``VmHWM``) may grow by at most 32 MiB
relative to the RSS measured just before streaming began.

Four scenarios are covered: a legal block and a block whose trailing field is
corrupt, each with the large value allowed and not allowed for export.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hpack import HPACKDecodingError, StreamingHeaderExporter
from hpack.hpack import encode_integer

LARGE_VALUE_SIZE = 96 * 1024 * 1024
FRAGMENT_SIZE = 64 * 1024
MAX_RSS_GROWTH_KIB = 32 * 1024
WORKER = Path(__file__).with_name("stream_export_worker.py")

pytestmark = pytest.mark.skipif(
    not Path("/proc/self/status").exists(),
    reason="RSS acceptance test relies on Linux /proc accounting",
)


def _large_value_pattern(size: int) -> bytes:
    return bytes((j % 251 for j in range(size)))


def _encode_7bit_integer(value: int) -> bytes:
    if value < 127:
        return bytes([value])
    out = bytearray([127])
    value -= 127
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def _write_literal_block(
    path: Path,
    *,
    name: bytes,
    value_size: int,
    never_indexed: bool,
    trailing: bytes = b"",
) -> str:
    """Stream a literal HPACK block with a huge raw value straight to disk."""
    digest = hashlib.sha256()
    with open(path, "wb") as handle:
        handle.write(b"\x10" if never_indexed else b"\x00")
        handle.write(bytes([len(name)]))
        handle.write(name)
        handle.write(_encode_7bit_integer(value_size))
        written = 0
        pattern = _large_value_pattern(value_size)
        view = memoryview(pattern)
        while written < value_size:
            chunk = view[written : written + FRAGMENT_SIZE]
            handle.write(chunk)
            digest.update(chunk)
            written += len(chunk)
        handle.write(trailing)
    return digest.hexdigest()


def _run_worker(spec: dict, tmp_path: Path) -> dict:
    spec_path = tmp_path / "spec.json"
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


@pytest.mark.parametrize("never_indexed", [False, True])
@pytest.mark.parametrize("allowed", [False, True])
def test_96mib_value_rss_budget_and_semantics(
    tmp_path: Path,
    never_indexed: bool,
    allowed: bool,
) -> None:
    name = b"x-big"
    valid_block = tmp_path / "valid.hpack"
    corrupt_block = tmp_path / "corrupt.hpack"
    digest = _write_literal_block(
        valid_block,
        name=name,
        value_size=LARGE_VALUE_SIZE,
        never_indexed=never_indexed,
    )
    # A legal block plus a trailing, corrupted indexed-header representation
    # whose table index is out of range.
    with open(valid_block, "rb") as src, open(corrupt_block, "wb") as dst:
        while True:
            chunk = src.read(FRAGMENT_SIZE)
            if not chunk:
                break
            dst.write(chunk)
        dst.write(b"\xbe\x3f")

    allowed_names = [name.decode("latin-1")] if allowed else ["x-other"]
    expected_fields = (
        [{
            "name": name.decode("latin-1"),
            "value_sha256": digest,
            "value_length": LARGE_VALUE_SIZE,
            "never_indexed": never_indexed,
        }]
        if allowed
        else []
    )

    # --- Legal block: standalone, complete, independently decodable --------
    valid_destination = tmp_path / "valid-export.hpack"
    payload = _run_worker(
        {
            "block_file": str(valid_block),
            "destination": str(valid_destination),
            "allowed_names": allowed_names,
            "max_header_list_size": LARGE_VALUE_SIZE + 1024,
            "expect_success": True,
            "expected_fields": expected_fields,
        },
        tmp_path,
    )
    assert valid_destination.exists()
    assert payload["rss_delta_kib"] <= MAX_RSS_GROWTH_KIB, payload

    # --- Corrupt block: no destination, explicit decode error --------------
    corrupt_destination = tmp_path / "corrupt-export.hpack"
    payload = _run_worker(
        {
            "block_file": str(corrupt_block),
            "destination": str(corrupt_destination),
            "allowed_names": allowed_names,
            "max_header_list_size": LARGE_VALUE_SIZE + 1024,
            "expect_success": False,
            "expected_fields": [],
        },
        tmp_path,
    )
    assert not corrupt_destination.exists()
    assert payload["error_type"] in {"InvalidTableIndex", "InvalidTableIndexError"}
    assert payload["rss_delta_kib"] <= MAX_RSS_GROWTH_KIB, payload


def test_corrupt_block_can_be_resubmitted_in_process(tmp_path: Path) -> None:
    """After a corrupt 96 MiB block, the same exporter accepts the recapture."""
    name = b"x-big"
    block = tmp_path / "block.hpack"
    corrupt = tmp_path / "corrupt.hpack"
    digest = _write_literal_block(block, name=name, value_size=LARGE_VALUE_SIZE, never_indexed=True)
    with open(block, "rb") as src, open(corrupt, "wb") as dst:
        shutil.copyfileobj(src, dst, FRAGMENT_SIZE)
        dst.write(b"\xbe\x3f")

    exporter = StreamingHeaderExporter(
        allowed_names=[name],
        max_header_list_size=LARGE_VALUE_SIZE + 1024,
    )
    bad_destination = tmp_path / "bad.hpack"
    with open(corrupt, "rb") as handle:
        with pytest.raises(HPACKDecodingError):
            exporter.export_block(
                iter(lambda: handle.read(FRAGMENT_SIZE), b""),
                bad_destination,
            )
    assert not bad_destination.exists()

    good_destination = tmp_path / "good.hpack"
    with open(block, "rb") as handle:
        exporter.export_block(
            iter(lambda: handle.read(FRAGMENT_SIZE), b""),
            good_destination,
        )

    # Verify the standalone export without buffering it whole: parse the small
    # literal header, then stream and hash just the 96 MiB value.  The full
    # independent Decoder round trip is covered in the subprocess test above.
    value_length_encoding = bytes(encode_integer(LARGE_VALUE_SIZE, 7))
    header = b"\x10" + bytes(encode_integer(len(name), 7)) + name + value_length_encoding
    with open(good_destination, "rb") as handle:
        assert handle.read(len(header)) == header
        hasher = hashlib.sha256()
        value_total = 0
        while True:
            chunk = handle.read(FRAGMENT_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
            value_total += len(chunk)
    assert value_total == LARGE_VALUE_SIZE
    assert hasher.hexdigest() == digest
