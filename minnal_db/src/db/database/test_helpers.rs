//! Test-only: simulated crashes and power loss.

use super::*;
use crate::namespace::NamespaceId;

impl Database {
    /// Test-only: mark the database closed without flushing anything, so its
    /// `Drop` skips the flushes a clean close runs. See `AsyncDb::crash`.
    #[cfg(test)]
    pub(crate) fn mark_crashed(&self) {
        self.closed.store(true, std::sync::atomic::Ordering::SeqCst);
        // A crash test must see a missing `sync`: drop what a power loss would.
        self.vector_index_wal.lose_unsynced();
        // Each store flushes itself when dropped; a crash must not.
        for store in self.stores.read().values() {
            store.mark_crashed();
        }
    }

    /// Test-only: simulate a crash. Drops the database without the flushes a clean
    /// close runs, and closes every file. Use this, not `std::mem::forget`, which
    /// leaks each file until the test process exits. See `AsyncDb::crash`.
    #[cfg(test)]
    pub(crate) fn crash(self) {
        self.mark_crashed();
    }

    /// Open with main-WAL segments of `wal_segment_size` bytes, smaller than
    /// a config may name.
    #[cfg(test)]
    pub(crate) fn open_with_wal_segment_size(db_path: &Path, config: DbConfig, wal_segment_size: u64) -> Result<Self> {
        Self::open_with_wal_segment(db_path, config, u32::try_from(wal_segment_size).expect("a test segment size fits u32"))
    }

    /// Test hook: the key-stripe lock `key` takes in `namespace_id`.
    #[cfg(test)]
    pub(crate) fn stripe_of(&self, namespace_id: NamespaceId, key: &[u8]) -> usize {
        self.get_store(namespace_id).expect("namespace is open").stripe_of(key)
    }

    /// Test hook: copy this database's directory to `to` as a power loss
    /// would leave it — every log cut back to what was fsynced: the main WAL
    /// to its durable tail, each value-log bucket to its synced offset, the
    /// vector index WAL to its durable tail. Other files are written durably
    /// before anything depends on them (L0 files, metadata, markers), so they
    /// are copied whole.
    ///
    /// The caller must have stopped every writer and worker first
    /// (`Wal::freeze_commits` holds writers at the point a power loss would
    /// catch them), or the copy is not one moment.
    #[cfg(test)]
    pub(crate) fn power_loss_image(&self, to: &Path) -> std::io::Result<()> {
        let mut extents = self.wal.power_loss_extents();
        extents.extend(self.vector_index_wal.power_loss_extents());
        for store in self.stores.read().values() {
            for log in store.value_log.bucket_logs() {
                extents.push(log.power_loss_extent());
            }
        }
        fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
            std::fs::create_dir_all(to)?;
            for entry in std::fs::read_dir(from)? {
                let entry = entry?;
                let target = to.join(entry.file_name());
                if entry.file_type()?.is_dir() {
                    copy_dir(&entry.path(), &target)?;
                } else {
                    std::fs::copy(entry.path(), &target)?;
                }
            }
            Ok(())
        }
        copy_dir(&self.db_path, to)?;
        for (file, durable) in extents {
            let Ok(relative) = file.strip_prefix(&self.db_path) else { continue };
            let copy = to.join(relative);
            // Lose everything past what was fsynced, keeping the file's size:
            // a preallocated WAL segment then reads as zeros there, as it would
            // after the kernel lost those pages.
            if let Ok(f) = std::fs::OpenOptions::new().write(true).open(&copy) {
                let len = f.metadata()?.len();
                if len > durable {
                    f.set_len(durable)?;
                    f.set_len(len)?;
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn simulate_crash_with_wal_entries(&self, entries: Vec<WalEntry>) -> Result<()> {
        // The entries stand for acknowledged writes, so they are made durable as
        // a commit round would, then left unapplied, as a crash would leave them.
        let mut wal_metadata = self.wal_metadata.write();
        for entry in entries {
            let _ = self.wal.append_entry(&entry, &mut wal_metadata.tail)?;
        }
        let tail = wal_metadata.tail;
        drop(wal_metadata);
        self.wal.commit(tail, Duration::ZERO)?;
        self.flush_wal_metadata_internal()?;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn flush_all_namespaces(&self) -> Result<()> {
        let stores = self.stores.read();
        for kv_store in stores.values() {
            kv_store.flush_and_compact_all()?;
        }
        Ok(())
    }
}
