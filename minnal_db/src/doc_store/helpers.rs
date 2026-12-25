//! Shared helpers used across the `DocStore` impl modules.

use crate::namespace::NamespaceId;
use std::sync::Arc;

use crate::doc_store::error::DocStoreError;
use crate::doc_store::schema::{DocStoreSchema, IndexSpec, IndexType, KeyType};
use crate::{AsyncDb, ExtractorFn, IndexFieldType, IndexValue, IndexValueType, RowIdFn, RowToKeyFn};

// ── Helpers ───────────────────────────────────────────────────────────────────

/// What `spec`'s field holds, as the index engine names it.
pub(super) fn field_type(spec: &IndexSpec) -> IndexFieldType {
    IndexFieldType {
        value: match spec.index_type {
            IndexType::Bool => IndexValueType::Bool,
            IndexType::Int => IndexValueType::Int,
            IndexType::Str => IndexValueType::Str,
        },
        list: spec.list,
    }
}

/// Build the extractor closure that reads `spec`'s field from a JSON document.
///
/// A value the index cannot hold (another type, or a list with such a value in
/// it) reads as absent. Writes are checked against the schema, so only a
/// document written before the index was added can have one.
pub(super) fn json_extractor(spec: &IndexSpec) -> ExtractorFn {
    let IndexSpec { field, index_type, list, .. } = spec.clone();
    let scalar = move |v: &serde_json::Value| match index_type {
        IndexType::Bool => v.as_bool().map(IndexValue::Bool),
        IndexType::Int => v.as_i64().map(IndexValue::Int),
        IndexType::Str => v.as_str().map(|s| IndexValue::Str(s.to_string())),
    };
    Arc::new(move |bytes: &[u8]| {
        let doc: serde_json::Value = serde_json::from_slice(bytes).ok()?;
        let value = doc.get(&field)?;
        if !list {
            return scalar(value);
        }
        let values: Option<Vec<IndexValue>> = value.as_array()?.iter().map(scalar).collect();
        values.map(IndexValue::list)
    })
}

/// Concatenate the specified embedding fields from a document into a single
/// text string for embedding.  Each field contributes `"field_name: value\n"`.
/// Fields that are absent or not strings are silently skipped.
#[cfg(feature = "semantic-search")]
pub(super) fn build_embedding_text(doc: &serde_json::Value, fields: &[String]) -> String {
    fields
        .iter()
        .filter_map(|f| doc.get(f)?.as_str().map(|v| format!("{f}: {v}")))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Activate all field indices defined in `schema` for namespace `ns_id`.
///
/// Also registers a [`RowIdFn`] + [`RowToKeyFn`] pair for `U64` keys, so
/// their row IDs are the key values. `U128`, `Uuid` and `Str` keys register
/// nothing and take dense row IDs from the namespace's `RowMap` — see below.
///
/// Called at open for every created store, and by a store's creation; a field
/// already active is left as it is, so a creation run again is safe.
pub(super) async fn activate_indices(db: &AsyncDb, ns_id: NamespaceId, schema: &DocStoreSchema) -> Result<(), DocStoreError> {
    // Register the row-ID functions FIRST — before activating any field index.
    //
    // `activate_field_index` replays the WAL tail and resolves each affected
    // key's row ID through the store's *current* resolver. The resolver
    // precedence is RowIdFn > dense RowMap, so if the custom key-derived
    // RowIdFn is not yet installed, replay would fall back to the RowMap and
    // index those WAL-tail keys under dense IDs that disagree with
    // the key-derived IDs used by prior persisted entries and all future writes
    // — mixing two row-ID schemes in one field index (stale hits, wrong key
    // resolution). The engine documents this ordering requirement on
    // `Database::set_row_id_fn`; honour it here.
    //
    // Only `U64` keys derive their row ID from the key. `U128` and `Uuid` keys
    // could (their bytes fit a u128 exactly), but random keys such as v4 UUIDs
    // would scatter the rows: a bitmap container covers 65,536 consecutive row
    // IDs, so every document would get a container of its own in every value's
    // bitmap. Measured on 250k uuid-keyed documents: 33 MB of bitmap data for
    // a two-value field (about 64 KB with dense IDs, estimated), and per-value container
    // directories that grow with the document count, so every index spill
    // rewrote them whole. The dense `RowMap` packs rows into few containers and
    // still resolves `row_id -> key` in O(1) from its id array.
    //
    // `Str` keys are variable length and can be up to MAX_STR_KEY_LEN bytes, so
    // they are NOT injective into a u128 and get no function pair: they fall
    // through to the dense `RowMap`, which compares full key bytes (so distinct
    // keys never share a row ID) and answers the reverse `row_id -> key` lookup
    // in O(1) from its id array. Deriving an ID from the key bytes here instead
    // would be actively unsafe — the fixed-width closure below slices `k[..8]`,
    // which would panic on a shorter key and silently truncate a longer one into
    // a colliding row ID.
    let fns: Option<(RowIdFn, RowToKeyFn)> = match schema.key_type {
        KeyType::U64 => Some((
            std::sync::Arc::new(|k: &[u8]| {
                let arr: [u8; 8] = k[..8].try_into().unwrap_or_default();
                u64::from_be_bytes(arr) as u128
            }),
            std::sync::Arc::new(|id: u128| (id as u64).to_be_bytes().to_vec()),
        )),
        KeyType::U128 | KeyType::Uuid | KeyType::Str => None,
    };
    if let Some((row_id_fn, row_to_key_fn)) = fns {
        db.set_row_id_fn(ns_id, row_id_fn, row_to_key_fn).await.map_err(DocStoreError::Db)?;
    }

    for spec in &schema.indices {
        // register_index_field is idempotent — returns existing field_id on restart
        let field_id = db.register_index_field(ns_id, &spec.field, field_type(spec))?;
        // Already active: a create run again in this process (a supervised
        // restart). Activating again would map the field's files a second time.
        if db.field_index_distinct_count(ns_id, field_id).is_some() {
            continue;
        }
        let extractor = json_extractor(spec);
        db.activate_field_index(ns_id, field_id, field_type(spec), extractor).await?;
    }

    Ok(())
}
