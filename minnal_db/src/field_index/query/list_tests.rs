//! `CONTAINS`, `CONTAINS ANY`, `CONTAINS ALL` and `IS MISSING`.

use std::sync::Arc;

use parking_lot::RwLock;

use super::{QueryError, SchemaMap, parse_and_evaluate};
use crate::field_index::{DynFieldIndex, FieldId, IndexFieldType, IndexValue, IndexValueType};

type Fields = Vec<(&'static str, Arc<RwLock<DynFieldIndex>>)>;

fn add(idx: &mut DynFieldIndex, row: u128, value: Option<IndexValue>) {
    idx.insert_rows(value.as_ref(), &[row]).unwrap();
}

/// Rows 1 to 5: `tags` is [a, b], [b], [], absent, [a, c]; `year` is 1, 2, 3, 4,
/// absent; `any` and `is` are as `year`, to have fields named like the words.
fn fields() -> Fields {
    let strs = |v: &[&str]| Some(IndexValue::list(v.iter().map(|s| IndexValue::Str((*s).to_owned()))));
    let mut tags = DynFieldIndex::new(IndexFieldType::list_of(IndexValueType::Str));
    for (row, v) in [strs(&["a", "b"]), strs(&["b"]), strs(&[]), None, strs(&["a", "c"])]
        .into_iter()
        .enumerate()
    {
        add(&mut tags, row as u128 + 1, v);
    }
    let mut out: Fields = vec![("tags", Arc::new(RwLock::new(tags)))];
    for name in ["year", "any", "is"] {
        let mut idx = DynFieldIndex::new(IndexValueType::Int);
        for row in 1..=5 {
            add(&mut idx, row, (row < 5).then_some(IndexValue::Int(row as i64)));
        }
        out.push((name, Arc::new(RwLock::new(idx))));
    }
    out
}

fn run(query: &str) -> Result<Vec<u128>, QueryError> {
    let fields = fields();
    let schema: SchemaMap = fields.iter().enumerate().map(|(i, (n, _))| ((*n).to_owned(), i as FieldId)).collect();
    let get = |id: FieldId| fields.get(id as usize).map(|(_, idx)| Arc::clone(idx));
    parse_and_evaluate(query, &schema, &get).map(|bm| bm.iter().collect())
}

#[test]
fn list_operators_and_missing() {
    for (query, want) in [
        ("tags CONTAINS 'a'", vec![1, 5]),
        ("tags contains 'zzz'", vec![]),
        ("tags CONTAINS ANY ('a', 'zzz', 'b')", vec![1, 2, 5]),
        ("tags CONTAINS ALL ('a', 'b')", vec![1]),
        ("tags CONTAINS ALL ('a')", vec![1, 5]),
        ("tags CONTAINS ALL ('a', 'zzz')", vec![]),
        ("tags IS MISSING", vec![4]),
        ("year is missing", vec![5]),
        ("tags CONTAINS 'a' AND year = 1", vec![1]),
        ("tags IS MISSING OR year IS MISSING", vec![4, 5]),
        // A document that does not say is in neither answer; an empty list is.
        ("NOT tags CONTAINS 'a'", vec![2, 3]),
        ("NOT tags CONTAINS ANY ('a', 'b')", vec![3]),
        ("NOT tags CONTAINS ALL ('a', 'b')", vec![2, 3, 5]),
        ("NOT tags CONTAINS 'a' OR tags IS MISSING", vec![2, 3, 4]),
        ("NOT tags IS MISSING", vec![1, 2, 3, 5]),
        ("NOT NOT tags IS MISSING", vec![4]),
        ("NOT (tags CONTAINS 'a' OR tags IS MISSING)", vec![2, 3]),
        // The words are operators only where one can stand.
        ("any = 2", vec![2]),
        ("is IS MISSING", vec![5]),
        ("is = 3 AND any > 1", vec![3]),
    ] {
        assert_eq!(run(query).unwrap(), want, "{query}");
    }
}

#[test]
fn an_operator_for_the_other_kind_of_field_is_refused() {
    for op in ["=", "!=", "<", "<=", ">", ">="] {
        let query = format!("tags {op} 'a'");
        let err = run(&query).unwrap_err();
        assert!(matches!(&err, QueryError::ListField { field, .. } if field == "tags"), "{query}: {err}");
        assert!(err.to_string().contains("CONTAINS"), "{err}");
    }
    assert!(matches!(run("tags IN ('a')"), Err(QueryError::ListField { .. })));
    for query in ["year CONTAINS 1", "year CONTAINS ANY (1)", "year CONTAINS ALL (1, 2)"] {
        assert!(matches!(run(query), Err(QueryError::NotAListField { .. })), "{query}");
    }
    // Refused wherever it stands, even where AND would not have to look.
    assert!(matches!(run("year = 99 AND tags = 'a'"), Err(QueryError::ListField { .. })));
}

#[test]
fn malformed_list_queries_are_errors() {
    assert!(matches!(run("tags CONTAINS 1"), Err(QueryError::TypeMismatch { .. })));
    assert!(matches!(run("tags CONTAINS ALL ('a', 1)"), Err(QueryError::TypeMismatch { .. })));
    assert!(matches!(run("nope IS MISSING"), Err(QueryError::UnknownField { .. })));
    for query in [
        "tags IS",
        "tags IS 'a'",
        "tags CONTAINS",
        "tags CONTAINS ANY 'a'",
        "tags CONTAINS ALL",
        "tags HAS 'a'",
    ] {
        assert!(matches!(run(query), Err(QueryError::Syntax { .. })), "{query}: {:?}", run(query));
    }
    assert!(run("tags CONTAINS ANY ()").is_err());
}
