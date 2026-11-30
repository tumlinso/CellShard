# CSHARD02 appendable extents

The serve daemon uses this little-endian profile as a derived index over one
read-only optimized bucketed Sliced-ELL CSH5 archive. The legacy CSHARD01
archive uses its own reader and byte contract.

RDS tiles use the `CSHARD03` profile. It retains the commit slots, source
binding, directories, checksums, and 16-bit local row IDs described below.
Each value occupies eight bytes and preserves the original binary64 bits.
The RDS daemon prepares complete 128-row tiles, including the final shorter
tile. It retains stored zeros and publishes tiles only after the backing RDS
has passed full validation.

## Commit records and catalog

Two 120-byte commit records occupy the starts of separate 4 KiB blocks at
offsets 0 and 4096. Each record contains the magic, sequence, source stamp,
catalog length, extent directory offset and entry count, catalog and directory
CRC32C values, endian tag, reserved word, and record CRC32C. Source binding
uses device and inode, archive length and change times, and canonical generation.
Restart checks the current source stamp before exposing the catalog.

The catalog starts at byte 8192 and contains matrix dimensions, partition
row offsets and payload lengths, dataset row intervals, and length-delimited
dataset and ordered feature identifiers. The public `bind_catalog` function
returns views of those tables over caller-owned bytes.

The writer appends immutable tile payloads and a replacement directory, then
syncs them before publishing and syncing the alternate commit record. The
reader selects the newest valid commit whose referenced ranges fit in the
physical file. Its directory endpoint identifies the committed prefix.
Trailing bytes can remain after an interrupted append and are reusable by
the next writer. An exclusive file lock serializes writers.

## Tiles and reads

Tiles hold at most 2,048 consecutive canonical rows and stay inside a source
partition. Directory entries contain the first row, file offset, shape, and
feature-directory CRC32C. Each 64-byte-aligned tile starts with the sorted
directory of nonempty features. A feature record gives its ordinal, posting
start and count, and separate CRC32C values for its row IDs and values.
Packed unsigned 16-bit local row IDs follow the feature directory. The
parallel array of raw 16-bit FP16 values follows the row IDs. Local row IDs
within a feature are unique and ascending.

A request for a complete tile can size a panel from counts in its feature
directory. A clipped tile checks the selected row IDs. Assembly reads the
selected feature postings and restores the caller's panel order in CSR.
The initial source conversion keeps the archived value bits and omits
Sliced-ELL padding and explicit zeros, following the sparse export contract.
The source profile requires at most one nonzero entry for each row and
feature. A request that would prepare a tile with duplicates fails.

The daemon reports CSH5 matrix bytes read, extent bytes read, extent bytes
written, and socket reply bytes separately. Extent byte counts measure
successful reads and writes through its file descriptor. They include
directories and commit records accessed for the request. The committed quota
also includes alignment gaps. These counters measure logical file traffic
before any operating-system cache effects.
