//! The row map's checkpoint marker, `rowmap.ckpt`: `{next_id, keybytes_pos,
//! wal_offset}`, written tmp-then-rename with fsyncs. It is the map's commit
//! point: [`RowMap::open`](super::RowMap::open) trusts the append-only regions
//! only up to the lengths it records.

use std::io;
use std::path::Path;

pub(super) const MARKER_FILE: &str = "rowmap.ckpt";

pub(super) const MARKER_MAGIC: u64 = 0x4D494E4E414C524D; // "MINNALRM"
pub(super) const MARKER_VERSION: u32 = 1;
pub(super) const MARKER_SIZE: usize = 40;

pub(super) fn invalid(msg: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("row map: {msg}"))
}

/// Read `(next_id, keybytes_pos)` from the marker.
///
/// Returns `None` only when the marker file is **absent** (a never-checkpointed
/// map → start fresh). A marker that is present but corrupt — truncated, wrong
/// magic, or an unsupported version — is rejected with
/// [`io::ErrorKind::InvalidData`] rather than silently treated as fresh: a fresh
/// start would reset `next_id` to 0 and reissue dense IDs that existing field-
/// index bitmaps already use, corrupting the index. The marker is written via
/// tmp+rename+fsync, so a present marker is always whole — a malformed one means
/// real corruption.
pub(super) fn read_marker(path: &Path) -> io::Result<Option<(u64, usize)>> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    if bytes.len() < MARKER_SIZE {
        return Err(invalid(format!("marker truncated ({} bytes, need {MARKER_SIZE})", bytes.len())));
    }
    let magic = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    if magic != MARKER_MAGIC {
        return Err(invalid(format!("bad marker magic {magic:#018x}")));
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if version != MARKER_VERSION {
        return Err(invalid(format!("unsupported marker version {version} (expected {MARKER_VERSION})")));
    }
    let next_id = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    let keybytes_pos = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
    Ok(Some((next_id, keybytes_pos)))
}

pub(super) fn write_marker(dir: &Path, next_id: u64, keybytes_pos: u64, wal_offset: u64) -> io::Result<()> {
    let mut buf = [0u8; MARKER_SIZE];
    buf[0..8].copy_from_slice(&MARKER_MAGIC.to_le_bytes());
    buf[8..12].copy_from_slice(&MARKER_VERSION.to_le_bytes());
    buf[16..24].copy_from_slice(&next_id.to_le_bytes());
    buf[24..32].copy_from_slice(&keybytes_pos.to_le_bytes());
    buf[32..40].copy_from_slice(&wal_offset.to_le_bytes());

    let marker = dir.join(MARKER_FILE);
    let tmp = dir.join("rowmap.ckpt.tmp");
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&buf)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, &marker)?;
    // fsync the directory so the rename is durable.
    std::fs::File::open(dir)?.sync_all()
}
