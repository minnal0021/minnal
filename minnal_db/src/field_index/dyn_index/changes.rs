//! Changing which rows an index holds under which values.

use super::*;

impl DynFieldIndex {
    /// Record that `row_id` has `value` for this field: under each element of a
    /// list, or the *empty* entry for an empty one. A list field takes only
    /// [`IndexValue::List`]s, a single-value field only scalars.
    ///
    /// If this is the first row for `value`, its new slot's keymap entry is
    /// queued and written by the next [`spill`](Self::spill), with the bitmaps.
    ///
    /// # Errors
    /// Returns an error string on type mismatch (runtime type of `value` does
    /// not match the variant this index was created with), or when the value is
    /// too large to index — the keymap stores the serialised value with a `u32`
    /// length, so a value at or beyond 4 GiB is **rejected with a clean error**
    /// rather than truncated/corrupted deep in the store. (Only a `Str` value can
    /// reach the limit; `Bool`/`Int` are 1/8 bytes.) The caller can log and skip
    /// the field; the document itself is unaffected.
    pub fn insert(&mut self, value: &IndexValue, row_id: u128) -> Result<(), String> {
        self.insert_many(value, std::slice::from_ref(&row_id))
    }

    /// Record that every row in `row_ids` has `value` for this field.
    ///
    /// Changes the value's in-memory bitmap once for the whole batch. WAL
    /// replay uses this because it knows its whole key set before it writes.
    ///
    /// Same type-mismatch and size errors as [`insert`](Self::insert). An empty
    /// `row_ids` is a no-op.
    pub fn insert_many(&mut self, value: &IndexValue, row_ids: &[u128]) -> Result<(), String> {
        self.insert_rows(Some(value), row_ids)
    }

    /// [`insert_many`](Self::insert_many), or for `None` record that the rows'
    /// documents have no value for this field.
    pub fn insert_rows(&mut self, value: Option<&IndexValue>, row_ids: &[u128]) -> Result<(), String> {
        let result = self.insert_rows_unspilled(value, row_ids);
        if result.is_ok() {
            self.spill_if_over_budget();
        }
        result
    }

    fn insert_rows_unspilled(&mut self, value: Option<&IndexValue>, row_ids: &[u128]) -> Result<(), String> {
        let Some(value) = value else {
            self.insert_reserved(Reserved::Absent, row_ids);
            return Ok(());
        };
        self.check_value(value)?;
        if value.scalars().is_empty() {
            self.insert_reserved(Reserved::Empty, row_ids);
        }
        for scalar in value.scalars() {
            self.insert_scalar(scalar, row_ids)?;
        }
        Ok(())
    }

    /// Whether this field can hold `value`, checked whole before any of a
    /// list's elements is indexed, so a refused list leaves nothing behind.
    fn check_value(&self, value: &IndexValue) -> Result<(), String> {
        let is_list = matches!(value, IndexValue::List(_));
        let fits = |v: &IndexValue| {
            matches!(
                (self.value_type(), v),
                (IndexValueType::Bool, IndexValue::Bool(_)) | (IndexValueType::Int, IndexValue::Int(_)) | (IndexValueType::Str, IndexValue::Str(_))
            )
        };
        if is_list != self.list || !value.scalars().iter().all(fits) {
            let holds = IndexFieldType {
                value: self.value_type(),
                list: self.list,
            };
            return Err(format!("type mismatch: index holds {holds} values but received {value:?}"));
        }
        value.scalars().iter().try_for_each(|v| check_value_size(v, u32::MAX as usize))
    }

    /// Add rows under one scalar that [`check_value`](Self::check_value) passed.
    fn insert_scalar(&mut self, value: &IndexValue, row_ids: &[u128]) -> Result<(), String> {
        if row_ids.is_empty() {
            return Ok(());
        }
        match (&mut self.inner, value) {
            (DynFieldIndexInner::Bool(idx), IndexValue::Bool(v)) => {
                let prev = idx.next_slot();
                idx.insert_many(*v, row_ids);
                if idx.next_slot() != prev && self.keymap_store.is_some() {
                    let slot_id = idx.slot_id_for(v).unwrap();
                    self.keymap_pending.push((slot_id, serialize_bool(*v)));
                }
            }
            (DynFieldIndexInner::Int(idx), IndexValue::Int(v)) => {
                let prev = idx.next_slot();
                idx.insert_many(*v, row_ids);
                if idx.next_slot() != prev && self.keymap_store.is_some() {
                    let slot_id = idx.slot_id_for(v).unwrap();
                    self.keymap_pending.push((slot_id, serialize_int(*v)));
                }
            }
            (DynFieldIndexInner::Str(idx), IndexValue::Str(v)) => {
                let prev = idx.next_slot();
                idx.insert_many(v.clone(), row_ids);
                if idx.next_slot() != prev && self.keymap_store.is_some() {
                    let slot_id = idx.slot_id_for(v).unwrap();
                    self.keymap_pending.push((slot_id, serialize_str(v)));
                }
            }
            _ => {
                return Err(format!(
                    "type mismatch: index holds {:?} values but received {:?}",
                    self.value_type(),
                    value
                ));
            }
        }
        Ok(())
    }

    /// Apply one row's `change` **without** the hard-limit spill every other
    /// write method ends with, for a caller that applies several changes and
    /// spills once after: the store's write path applies the changes writes
    /// queued (`kv_store/index_queue.rs`), then calls
    /// [`spill_if_over_budget`](Self::spill_if_over_budget). Errors as the
    /// matching method's.
    pub fn apply_without_spill(&mut self, row_id: u128, change: RowChange<'_>) -> Result<(), String> {
        let rows = std::slice::from_ref(&row_id);
        match change {
            RowChange::Update { old, new } => {
                if old == new {
                    return Ok(());
                }
                self.move_row(old, new, row_id)
            }
            RowChange::Set(value) => {
                self.remove_all_for_rows_unspilled(rows);
                self.insert_rows_unspilled(value, rows)
            }
            RowChange::Insert(value) => self.insert_rows_unspilled(value, rows),
            RowChange::Remove(value) => {
                self.remove_value(value, row_id);
                Ok(())
            }
            RowChange::RemoveAll => {
                self.remove_all_for_rows_unspilled(rows);
                Ok(())
            }
        }
    }

    /// Take the row out of `old`'s entries and put it under `new`'s, leaving
    /// alone the values both lists hold.
    fn move_row(&mut self, old: Option<&IndexValue>, new: Option<&IndexValue>, row_id: u128) -> Result<(), String> {
        let (Some(IndexValue::List(old_values)), Some(IndexValue::List(new_values))) = (old, new) else {
            self.remove_value(old, row_id);
            return self.insert_rows_unspilled(new, &[row_id]);
        };
        if old_values.is_empty() || new_values.is_empty() || self.check_value(&IndexValue::List(new_values.clone())).is_err() {
            self.remove_value(old, row_id);
            return self.insert_rows_unspilled(new, &[row_id]);
        }
        for gone in old_values.iter().filter(|v| !new_values.contains(v)) {
            self.remove_inner(gone, row_id);
        }
        for added in new_values.iter().filter(|v| !old_values.contains(v)) {
            self.insert_scalar(added, &[row_id])?;
        }
        Ok(())
    }

    /// Take the row out of every entry `value` puts it under.
    fn remove_value(&mut self, value: Option<&IndexValue>, row_id: u128) -> bool {
        match value {
            None => self.remove_reserved(Reserved::Absent, row_id),
            Some(IndexValue::List(values)) if values.is_empty() => self.remove_reserved(Reserved::Empty, row_id),
            Some(value) => return value.scalars().iter().fold(true, |ok, v| self.remove_inner(v, row_id) & ok),
        }
        true
    }

    /// Whether the shared overlay budget is over its hard limit, so the next
    /// [`spill_if_over_budget`](Self::spill_if_over_budget) would spill.
    pub fn over_hard_limit(&self) -> bool {
        self.overlay_budget().over_hard()
    }

    /// Enforce the overlay budget's hard limit: when the shared budget is over
    /// it after this field's write, spill this field before returning. Every
    /// write path (the store's write path, WAL replay, reindex) goes through
    /// these methods, so the bound holds wherever the index is changed; the
    /// store's write path calls it itself, once per batch of queued changes
    /// ([`apply_without_spill`](Self::apply_without_spill)).
    pub fn spill_if_over_budget(&mut self) {
        if self.overlay_budget().over_hard() && self.overlay_bytes() > 0 {
            let started = std::time::Instant::now();
            self.spill();
            self.overlay_budget().note_hard_spill(started.elapsed());
        }
    }

    /// Scalar update: make `value` the **only** value `row_id` holds for this
    /// field, clearing it from every other bucket first.
    ///
    /// This is the safe single-call API for single-valued fields: it is
    /// [`remove_all_for_row`](Self::remove_all_for_row) followed by
    /// [`insert`](Self::insert), so the row ends up under exactly one value and
    /// the caller cannot forget the clear step that a bare `insert` requires.
    /// For a list field `value` is the whole new list.
    ///
    /// # Errors
    /// Returns the same type-mismatch error as [`insert`](Self::insert). The row
    /// has already been cleared from all buckets when this returns `Err`, so a
    /// type mismatch leaves the field with no value for the row.
    pub fn set(&mut self, value: &IndexValue, row_id: u128) -> Result<(), String> {
        self.remove_all_for_row(row_id);
        self.insert(value, row_id)
    }

    /// Targeted scalar update when the caller knows `row_id`'s **previous** value
    /// for this field: move the row from `old`'s bucket to `new`'s.
    ///
    /// This is `O(1)` — it touches at most the two affected buckets — unlike
    /// [`set`](Self::set) / [`remove_all_for_row`](Self::remove_all_for_row),
    /// which scan **every** value bucket to find the row (`O(distinct values)`,
    /// painful for high-cardinality fields). The document layer already has the
    /// old document, so it can supply `old` and avoid the scan.
    ///
    /// Cases: `old == new` is a no-op (value unchanged); `None` is an absent
    /// field, so `new = None` moves the row to the *absent* entry and
    /// `old = None` takes it out of there (harmless for a row not in it). Between
    /// two lists only the values that differ are touched. Use this
    /// only when `old` is **known correct** — if it is stale the row would be
    /// left in its real old bucket; callers that can't be sure should fall back
    /// to [`set`](Self::set) / [`remove_all_for_row`](Self::remove_all_for_row).
    ///
    /// # Errors
    /// Type mismatch from the `new` insert (same as [`insert`](Self::insert));
    /// the `old` removal has already happened when this returns `Err`.
    pub fn update(&mut self, old: Option<&IndexValue>, new: Option<&IndexValue>, row_id: u128) -> Result<(), String> {
        if old == new {
            return Ok(());
        }
        let result = self.move_row(old, new, row_id);
        self.spill_if_over_budget();
        result
    }

    /// Remove `row_id` from the bucket for `value`.
    ///
    /// If the value's bitmap becomes empty, its slot (and keymap entry) is
    /// freed at the next [`spill`](Self::spill).
    ///
    /// Returns `false` on type mismatch.
    pub fn remove(&mut self, value: &IndexValue, row_id: u128) -> bool {
        let removed = self.remove_value(Some(value), row_id);
        self.spill_if_over_budget();
        removed
    }

    fn remove_inner(&mut self, value: &IndexValue, row_id: u128) -> bool {
        match (&mut self.inner, value) {
            (DynFieldIndexInner::Bool(idx), IndexValue::Bool(v)) => {
                idx.remove(*v, row_id);
                true
            }
            (DynFieldIndexInner::Int(idx), IndexValue::Int(v)) => {
                idx.remove(*v, row_id);
                true
            }
            (DynFieldIndexInner::Str(idx), IndexValue::Str(v)) => {
                idx.remove(v.clone(), row_id);
                true
            }
            _ => false,
        }
    }

    /// Remove `row_id` from every value bucket it appears in.
    ///
    /// Slots whose bitmaps become empty are freed at the next
    /// [`spill`](Self::spill).
    pub fn remove_all_for_row(&mut self, row_id: u128) {
        self.remove_all_for_rows(std::slice::from_ref(&row_id));
    }

    /// Clear every row in `row_ids` from every bucket it occupies.
    ///
    /// One membership probe and at most one change per bucket for the whole
    /// batch; the single-row form probes every bucket once per row. Used by WAL
    /// replay, which clears its whole affected row set in one go.
    pub fn remove_all_for_rows(&mut self, row_ids: &[u128]) {
        self.remove_all_for_rows_unspilled(row_ids);
        self.spill_if_over_budget();
    }

    fn remove_all_for_rows_unspilled(&mut self, row_ids: &[u128]) {
        match &mut self.inner {
            DynFieldIndexInner::Bool(idx) => idx.remove_all_for_rows(row_ids),
            DynFieldIndexInner::Int(idx) => idx.remove_all_for_rows(row_ids),
            DynFieldIndexInner::Str(idx) => idx.remove_all_for_rows(row_ids),
        };
    }

    /// Call `f` with bitmaps that together hold every row whose document has a
    /// value for the field, an empty list included: all of them but the absent
    /// ones ([`absent_rows`](Self::absent_rows)).
    pub fn for_each_bitmap(&self, mut f: impl FnMut(&RoaringBitmap)) {
        if self.list {
            f(&self.reserved_rows(Reserved::Empty));
        }
        match &self.inner {
            DynFieldIndexInner::Bool(fi) => {
                for (_, bm) in fi.iter() {
                    f(&bm);
                }
            }
            DynFieldIndexInner::Int(fi) => {
                for (_, bm) in fi.iter() {
                    f(&bm);
                }
            }
            DynFieldIndexInner::Str(fi) => {
                for (_, bm) in fi.iter() {
                    f(&bm);
                }
            }
        }
    }
}

// ── Value serialisation helpers ────────────────────────────────────────────
//
// Each value type has a simple byte encoding used in the keymap BlobStore.
// Format:
//   Bool → 1B  (0x00 or 0x01)
//   Int  → 8B  LE i64
//   Str  → raw UTF-8 bytes

#[inline]
/// Byte length the value occupies in the keymap store (its serialised form).
fn value_blob_len(value: &IndexValue) -> usize {
    match value {
        IndexValue::Bool(_) => 1,
        IndexValue::Int(_) => 8,
        IndexValue::Str(s) => s.len(),
        IndexValue::List(values) => values.iter().map(value_blob_len).sum(),
    }
}

/// Reject an indexed value whose serialised form exceeds `max_bytes` (the keymap
/// store's `u32` length limit in production). Returns a clean error instead of
/// letting the length truncate to `u32` and corrupt the store. `max_bytes` is a
/// parameter so the bound can be exercised in tests without a multi-GiB value.
pub(super) fn check_value_size(value: &IndexValue, max_bytes: usize) -> Result<(), String> {
    let len = value_blob_len(value);
    if len > max_bytes {
        return Err(format!("indexed field value of {len} bytes exceeds the {max_bytes}-byte index limit"));
    }
    Ok(())
}

fn serialize_bool(v: bool) -> Vec<u8> {
    vec![u8::from(v)]
}

#[inline]
fn serialize_int(v: i64) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}

#[inline]
fn serialize_str(v: &str) -> Vec<u8> {
    v.as_bytes().to_vec()
}
