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

.. autoclass:: hpack.HPACKError

.. autoclass:: hpack.HPACKDecodingError

.. autoclass:: hpack.InvalidTableIndexError

.. autoclass:: hpack.InvalidTableIndex

.. autoclass:: hpack.OversizedHeaderListError

.. autoclass:: hpack.InvalidTableSizeError

Persistent header archives
--------------------------

.. autoclass:: hpack.HeaderArchive
   :members: open, close, closed, confirmed_prefix, failure, append_block, snapshot, compact

.. autoclass:: hpack.HeaderArchiveSnapshot
   :members: close, closed, prefix, block, digest, range_blocks, range_headers, headers

.. autoclass:: hpack.BlockRecord
   :members:

.. autoclass:: hpack.ArchiveError

.. autoclass:: hpack.ArchiveClosedError

.. autoclass:: hpack.ArchiveLockedError

.. autoclass:: hpack.ArchiveDecodeError
   :members: failed_seq, cause

.. autoclass:: hpack.ArchiveCorruptedError

.. autoclass:: hpack.SnapshotOutOfRangeError
