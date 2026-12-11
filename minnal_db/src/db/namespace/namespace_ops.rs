//! Creating, listing and removing namespaces.

use crate::db::database::{Database, LsmFlushObserverHub, OpenStoreLookup};
use crate::db::error::Result;
use crate::error::KVError;
use crate::namespace::{NamespaceId, NamespaceOptions};
use crate::storage::lsm::tree::LsmFlushObserver;

use log::warn;
use std::sync::Arc;

impl Database {
    /// The id of namespace `name`, created with the database's default bucket
    /// count if it does not exist.
    pub fn create_namespace(&self, name: &str) -> Result<NamespaceId> {
        self.namespace_id_or_create(name, &NamespaceOptions::default())
    }

    /// The id of namespace `name`, created with `options`' bucket count and TTL
    /// if it does not exist. An existing namespace must have the bucket count
    /// asked for, if one is ([`KVError::BucketCountMismatch`]); its TTL is the
    /// caller's to record (`AsyncDb::namespace_with`). The TTL worker, started
    /// by the facade, expires the records of a namespace with a TTL.
    pub fn namespace_id_or_create(&self, name: &str, options: &NamespaceOptions) -> Result<NamespaceId> {
        self.check_closed()?;
        if let Some(existing) = self.existing_namespace_id(name, options.buckets)? {
            return Ok(existing);
        }

        // Held until this function returns, so no one can observe the window
        // between the registry publish below and the `stores` insert at the end.
        let _create = self.namespace_create_lock.lock();

        // Again under the lock: two callers racing a brand-new name both found
        // it absent, and the loser would get "already exists" from the registry.
        if let Some(existing) = self.existing_namespace_id(name, options.buckets)? {
            return Ok(existing);
        }

        let (ns_id, buckets) = self.update_registry(|r| {
            let id = r.create(name, options.buckets)?;
            Ok((id, r.buckets(id).expect("a namespace just created has a bucket count")))
        })?;

        let ns_path = crate::layout::namespace_data_dir(&self.db_path, name);
        let dir_existed = ns_path.exists();
        let ttl = options.ttl.map(|(ttl, _)| ttl);
        let kv_store = match Self::open_store_files(&self.db_path, &self.config, ns_id, name, buckets, ttl) {
            Ok(store) => store,
            Err(e) => {
                // The registry is durable already: left there, the next open of
                // the database would try this store again, and fail the same way.
                if let Err(undo) = self.update_registry(|r| r.remove(name)) {
                    warn!("namespace '{name}': create failed and could not be undone in the registry: {undo:?}");
                }
                if !dir_existed {
                    let _ = std::fs::remove_dir_all(&ns_path);
                }
                return Err(e);
            }
        };
        self.prepare_opened_store(&kv_store);

        // Wire up flush observer
        let observer: Arc<dyn LsmFlushObserver> = Arc::new(LsmFlushObserverHub::new(
            ns_id,
            Arc::clone(&self.wal_flush_observer),
            Arc::clone(&self.vector_index_wal),
            Arc::clone(&kv_store.lsm_compaction_trigger),
        ));
        kv_store.set_flush_observer(Some(observer));

        // Wire compaction trigger if a worker is already running
        if let Some(sender) = self.lsm_compaction_sender.read().as_ref() {
            kv_store.set_compaction_trigger(sender.clone());
        }
        // Wake the field-index worker, if it is running.
        if let Some(waker) = self.index_apply_waker.read().as_ref() {
            kv_store.set_index_apply_wake(Some(Arc::clone(waker) as Arc<dyn crate::kv_store::index_set::IndexApplyWake>));
        }
        // Inherit the index-checkpoint backpressure valve if the worker is running.
        if let Some(trigger) = self.index_checkpoint_trigger.read().as_ref() {
            kv_store.set_index_checkpoint_trigger(Some(Arc::clone(trigger) as Arc<dyn crate::kv_store::index_set::CheckpointRequests>));
        }

        self.stores.write().insert(ns_id, Arc::new(kv_store));
        Ok(ns_id)
    }

    /// The id of namespace `name` if it exists, checked to have `buckets`
    /// buckets when that is given.
    fn existing_namespace_id(&self, name: &str, buckets: Option<usize>) -> Result<Option<NamespaceId>> {
        let registry = self.registry.read();
        let Some(id) = registry.get_id(name) else {
            return Ok(None);
        };
        let has = registry.buckets(id).expect("every namespace has a bucket count");
        match buckets {
            Some(requested) if requested != has => Err(KVError::BucketCountMismatch {
                namespace: name.to_owned(),
                has,
                requested,
            }),
            _ => Ok(Some(id)),
        }
    }

    /// List all namespaces (name, id)
    pub fn list_namespaces(&self) -> Vec<(String, NamespaceId)> {
        self.registry.read().list().into_iter().map(|(name, id)| (name.to_string(), id)).collect()
    }

    /// Get a namespace ID by name
    pub fn get_namespace_id(&self, name: &str) -> Option<NamespaceId> {
        self.registry.read().get_id(name)
    }

    /// `name`'s id and open store, from the registry and the store map alone:
    /// two in-memory reads that never wait. The one state it cannot answer is a
    /// namespace whose name is published but whose store `create_namespace` is
    /// still opening (or `remove_namespace` is taking down); that is
    /// [`OpenStoreLookup::NotReady`], and [`get_store`](Self::get_store) resolves
    /// it by waiting on `namespace_create_lock`.
    pub(crate) fn lookup_open_store(&self, name: &str) -> OpenStoreLookup {
        let Some(ns_id) = self.get_namespace_id(name) else {
            return OpenStoreLookup::Absent;
        };
        match self.stores.read().get(&ns_id) {
            Some(store) => OpenStoreLookup::Open(ns_id, Arc::clone(store)),
            None => OpenStoreLookup::NotReady,
        }
    }

    /// Check if a namespace exists
    pub fn namespace_exists(&self, name: &str) -> bool {
        self.registry.read().exists(name)
    }

    /// Remove a namespace, close its KVStore, and reclaim its on-disk storage.
    ///
    /// The step ordering is chosen so a crash at any point leaves a consistent
    /// state and, in particular, never confuses WAL recovery:
    ///
    /// 1. **Persist the registry deletion first.** From this point the namespace
    ///    is logically gone, and all of its on-disk files *and* WAL entries are
    ///    unreferenced. Recovery skips WAL entries whose namespace is absent from
    ///    the registry (see `recover_from_wal`), so the
    ///    later steps can fail or only partially complete without ever
    ///    resurrecting the deleted namespace's data.
    /// 2. **Flush, shut down, and drop the KVStore** so every file handle is
    ///    released before the files are removed.
    /// 3. **Mark the namespace's WAL entries Persisted** so WAL GC can reclaim
    ///    their segments — the clean-shutdown counterpart to recovery's skip.
    /// 4. **Delete the on-disk files.** This touches only `{db_path}/ns_{name}`
    ///    and `{db_path}/field-index/{ns_id}` — never the shared WAL, the WAL metadata,
    ///    or the registry — so WAL recovery for the surviving namespaces is
    ///    completely unaffected.
    pub fn remove_namespace(&self, name: &str) -> Result<NamespaceId> {
        self.check_closed()?;

        // Held to the end. Removing a namespace `create_namespace` is still
        // opening found no store to close, deleted the directory under the open,
        // and the create then published a store the registry does not list. A
        // create of the same name after step 1 opens the same path, so this also
        // has to cover the deletion in step 4.
        let _create = self.namespace_create_lock.lock();

        // (1) Durable point: once this returns, the namespace is gone from the
        // system catalog (including its TTL config, so the global TTL worker
        // stops scanning it) and recovery will skip its WAL entries.
        let ns_id = self.update_registry(|r| r.remove(name))?;

        // (2) Flush + close, then drop so the data directory's file handles are
        // released before we delete it.
        // On its own line: in an `if let` scrutinee the write guard would live to the
        // end of the block, and every namespace lookup in the database would wait out
        // this store's flush and compaction.
        let removed = self.stores.write().remove(&ns_id);
        if let Some(store) = removed {
            // Fold this namespace's final counters into the global accumulator so
            // engine-wide aggregates stay monotonic after the per-namespace
            // metrics disappear with the store.
            if let Some(m) = store.metrics() {
                self.metrics.add_snapshot(&m.snapshot());
            }
            store.set_flush_observer(None);
            let _ = store.shutdown();
            drop(store);
        }

        // (3) Stop tracking its flush progress. The store is gone, so it can
        // never flush again — left in place it would report un-flushed writes
        // forever, pinning the cut (and therefore WAL GC) at a stale offset that
        // nothing can ever advance. Its entries above the cut need no flush:
        // recovery skips entries of a namespace missing from the registry.
        self.wal_flush_observer.forget_namespace(ns_id);
        // Likewise for the vector index WAL, whose replay skips the dropped
        // namespace's records.
        self.vector_index_wal.forget_namespace(ns_id);

        // (4) Reclaim disk. Best-effort and independent of the WAL.
        self.remove_namespace_storage(ns_id, name);

        Ok(ns_id)
    }

    /// Delete the data directory of `name` left by an interrupted drop. A name
    /// the registry lists is left alone: its directory holds a live store's files.
    pub fn remove_unregistered_namespace_dir(&self, name: &str) -> Result<()> {
        self.check_closed()?;
        // The lock keeps a create of `name` from opening the directory meanwhile.
        let _create = self.namespace_create_lock.lock();
        if self.registry.read().exists(name) {
            return Ok(());
        }
        match std::fs::remove_dir_all(crate::layout::namespace_data_dir(&self.db_path, name)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }

    /// Delete a dropped namespace's on-disk files: its data directory
    /// (`{db_path}/ns_{name}`, holding the LSM SSTables and value log) and its
    /// index subtree (`{db_path}/field-index/{ns_id}`).
    ///
    /// Best-effort: failures are logged, not propagated. By the time this runs
    /// the registry entry is already gone, so any file left behind is
    /// unreferenced — it wastes disk but cannot affect correctness or recovery.
    /// This deliberately never touches the shared WAL or its metadata, so WAL
    /// replay for other namespaces is unaffected.
    fn remove_namespace_storage(&self, ns_id: NamespaceId, name: &str) {
        let ns_path = crate::layout::namespace_data_dir(&self.db_path, name);
        match std::fs::remove_dir_all(&ns_path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => warn!("[NAMESPACE] Failed to remove data dir {:?} for ns={}: {:?}", ns_path, ns_id, e),
        }
        if let Err(e) = self.index_manager.remove_namespace_path(ns_id) {
            warn!("[NAMESPACE] Failed to remove index dir for ns={}: {:?}", ns_id, e);
        }
    }
}
