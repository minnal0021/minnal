//! Listing a field's values with the number of rows under each.

use std::ops::Bound;

use super::FieldIndex;

impl<V: Ord + Clone> FieldIndex<V> {
    /// Up to `limit` values above `after`, in order, each with its number of
    /// rows.
    ///
    /// Counting reads every container of each value listed, one at a time.
    pub fn values_after(&self, after: Option<&V>, limit: usize) -> Vec<(V, usize)> {
        let start = after.map_or(Bound::Unbounded, Bound::Excluded);
        self.ordering
            .range((start, Bound::Unbounded))
            .take(limit)
            .map(|(value, &slot)| (value.clone(), self.row_count(slot)))
            .collect()
    }

    /// Rows in `slot_id`'s current bitmap: the overlay's changed containers over
    /// the stored ones, as `load_bitmap` puts them together.
    fn row_count(&self, slot_id: u128) -> usize {
        let changed = self.overlay.get(&slot_id).map(|ch| &ch.containers);
        let stored: usize = self
            .stored_dir(slot_id)
            .into_iter()
            .filter(|e| !changed.is_some_and(|c| c.contains_key(&e.key)))
            .filter_map(|e| self.stored_container(slot_id, e))
            .map(|c| c.cardinality())
            .sum();
        let overlaid: usize = changed.map_or(0, |c| c.values().flatten().map(|c| c.cardinality()).sum());
        stored + overlaid
    }
}
