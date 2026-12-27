//! Listing the values an indexed field has across a store's documents.

use super::*;
use crate::{IndexValue, QueryOutcome};

/// One value of an indexed field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldValue {
    /// The value; for a list field, one element of the lists.
    pub value: IndexValue,
    /// How many documents have it.
    pub docs: usize,
}

/// A page of [`DocStore::field_values`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldValuesPage {
    /// The values, in order: numbers by size, strings by their bytes.
    pub values: Vec<FieldValue>,
    /// Pass as `after` for the next page. `None` when there are no more values.
    pub next: Option<IndexValue>,
    /// Whether the index is known to be incomplete, because it is still being
    /// built or has lost updates. Values may then be missing and counts too low,
    /// as for a query that reports the field in [`Page::degraded_fields`].
    pub degraded: bool,
}

impl DocStore {
    /// Up to `limit` of the values that documents have in the indexed `field`,
    /// starting above `after`, each with its number of documents.
    ///
    /// Documents without the field, or with an empty list, are under no value.
    /// Like a query, this answers from the index, which lags writes slightly
    /// ([`sync_field_indexes`](Self::sync_field_indexes)). Writes between two
    /// pages can change the counts, but no value that is there throughout is
    /// skipped or listed twice.
    ///
    /// The values are ordered by value, not by count: to find the most common
    /// ones, read every page.
    pub async fn field_values(
        &self,
        namespace: &str,
        field: &str,
        after: Option<IndexValue>,
        limit: usize,
    ) -> Result<FieldValuesPage, DocStoreError> {
        let schema = self.load_schema(namespace)?;
        let ns_id = schema.ns_id.ok_or_else(|| DocStoreError::MissingNsId {
            namespace: namespace.to_owned(),
        })?;
        let not_found = || DocStoreError::IndexNotFound {
            namespace: namespace.to_owned(),
            field: field.to_owned(),
        };
        if !schema.indices.iter().any(|s| s.field == field) {
            return Err(not_found());
        }
        let fields = self.db.list_index_fields(ns_id);
        let field_id = fields.iter().find(|f| f.field_name == field).ok_or_else(not_found)?.field_id;

        // One more than asked for tells whether there is a next page.
        let limit = limit.max(1);
        let (mut values, gap) = self
            .db
            .field_index_values(ns_id, field_id, after, limit.saturating_add(1))
            .await?
            .ok_or_else(not_found)?;
        let more = values.len() > limit;
        values.truncate(limit);

        let outcome = QueryOutcome {
            degraded_fields: if gap { vec![field_id] } else { vec![] },
            touched_fields: vec![field_id],
            ..Default::default()
        };
        Ok(FieldValuesPage {
            next: values.last().filter(|_| more).map(|(v, _)| v.clone()),
            values: values.into_iter().map(|(value, docs)| FieldValue { value, docs }).collect(),
            degraded: !self.degraded_field_names(ns_id, &outcome).is_empty(),
        })
    }
}
