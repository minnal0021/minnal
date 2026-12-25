//! The typed values a field index holds.
//!
//! [`IndexValue`] and [`IndexValueType`] are the bridge between the caller's
//! document model and the typed [`FieldIndex<V>`](crate::field_index::FieldIndex).
//! The caller (DocStore or KVStore index hooks) extracts a field value from raw
//! bytes and returns an [`IndexValue`]; the database layer then dispatches to the
//! correct [`DynFieldIndex`](crate::field_index::DynFieldIndex) variant.

/// A typed field value extracted from a document: one scalar, or the list of
/// scalars a list field holds. An *absent* field is no value at all
/// (`Option::None` wherever one is optional), which is not the same as an empty
/// list.
///
/// `Eq`/`Hash` are derived so callers can group rows by value before writing —
/// WAL replay does this to write each value's bitmap once instead of once per
/// row. Every scalar is plain and hashable, so there is no float-equality
/// hazard in deriving them.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IndexValue {
    Bool(bool),
    Int(i64),
    Str(String),
    /// Every value of a list field ([`IndexFieldType::list`]), all scalars of the
    /// field's type. Build it with [`IndexValue::list`], so that two lists with
    /// the same values compare equal.
    List(Vec<IndexValue>),
}

impl IndexValue {
    /// The list holding `values`, sorted and without duplicates: a list field
    /// indexes which values a document has, not their order or repetition.
    pub fn list(values: impl IntoIterator<Item = IndexValue>) -> Self {
        let mut values: Vec<IndexValue> = values.into_iter().collect();
        values.sort_unstable();
        values.dedup();
        Self::List(values)
    }

    /// The scalars of this value: itself, or a list's elements.
    pub(crate) fn scalars(&self) -> &[IndexValue] {
        match self {
            Self::List(values) => values,
            scalar => std::slice::from_ref(scalar),
        }
    }
}

/// Discriminant for the value type stored in a [`DynFieldIndex`](crate::field_index::DynFieldIndex).
///
/// Used when creating a new field index so the correct variant is allocated
/// before any values are inserted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum IndexValueType {
    Bool,
    Int,
    Str,
}

/// What an indexed field holds: values of one type, one per document or a list
/// of them. An [`IndexValueType`] converts into the single-value field of that
/// type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexFieldType {
    /// The type of the value, or of each element of the list.
    pub value: IndexValueType,
    /// Whether the field holds a list ([`IndexValue::List`]).
    pub list: bool,
}

impl IndexFieldType {
    /// A field holding a list of `value`s.
    pub fn list_of(value: IndexValueType) -> Self {
        Self { value, list: true }
    }
}

impl From<IndexValueType> for IndexFieldType {
    fn from(value: IndexValueType) -> Self {
        Self { value, list: false }
    }
}

impl std::fmt::Display for IndexFieldType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.list {
            write!(f, "list of {:?}", self.value)
        } else {
            write!(f, "{:?}", self.value)
        }
    }
}
