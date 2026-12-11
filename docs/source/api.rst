hpack API
=========

This document provides the HPACK API.

.. autoclass:: hpack.Encoder
   :members: header_table_size, encode

.. autoclass:: hpack.Decoder
   :members: header_table_size, decode

.. autoclass:: hpack.HeaderTuple
   :members: indexable

.. autoclass:: hpack.NeverIndexedHeaderTuple
   :members: indexable

Streaming header export
-----------------------

.. autoclass:: hpack.StreamingHeaderExporter
   :members: export_block

.. autoclass:: hpack.StreamingHeaderError

.. autoclass:: hpack.HPACKError

.. autoclass:: hpack.HPACKDecodingError

.. autoclass:: hpack.InvalidTableIndexError

.. autoclass:: hpack.InvalidTableIndex

.. autoclass:: hpack.OversizedHeaderListError

.. autoclass:: hpack.InvalidTableSizeError

Multi-prefix capture interpretation
-----------------------------------

.. autoclass:: hpack.CaptureSession
   :members: add_prefix, feed_block, query_block, query_all, compatible_prefixes, recorded_block_count, pending_position

.. autoclass:: hpack.InterpretedField
   :members:

.. autoclass:: hpack.BlockInterpretation
   :members:

.. autoclass:: hpack.InterpretationGroup
   :members:

.. autoclass:: hpack.CaptureError

.. autoclass:: hpack.PrefixDecodeError
   :members: prefix_id, block_index, cause

.. autoclass:: hpack.BlockRejectedError
   :members: position, errors, reasons

.. autoclass:: hpack.NoCompatiblePrefixesError

.. autoclass:: hpack.UnknownBlockError
   :members: position, recorded

Persistent header archives
--------------------------

.. autoclass:: hpack.HeaderArchive
   :members: open, close, closed, confirmed_prefix, failure, append_block, snapshot, compact, create_marker, preview_supplement, adopt_supplement

.. autoclass:: hpack.HeaderArchiveSnapshot
   :members: close, closed, prefix, block, digest, range_blocks, range_headers, headers

.. autoclass:: hpack.BlockRecord
   :members:

.. autoclass:: hpack.Marker
   :members:

.. autoclass:: hpack.SupplementPreview
   :members:

.. autoclass:: hpack.SupplementBlock
   :members:

.. autoclass:: hpack.ArchiveError

.. autoclass:: hpack.ArchiveClosedError

.. autoclass:: hpack.ArchiveLockedError

.. autoclass:: hpack.ArchiveDecodeError
   :members: failed_seq, cause

.. autoclass:: hpack.ArchiveCorruptedError

.. autoclass:: hpack.SnapshotOutOfRangeError

.. autoclass:: hpack.MarkerExistsError

.. autoclass:: hpack.MarkerNotFoundError

.. autoclass:: hpack.MarkerConflictError

.. autoclass:: hpack.SupplementDecodeError
   :members: marker_name, failed_seq, cause

.. autoclass:: hpack.SupplementConflictError
