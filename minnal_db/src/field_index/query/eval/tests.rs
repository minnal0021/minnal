//! Queries over in-memory indexes: operators, `NOT`, validation and limits.

use super::*;
use crate::field_index::dyn_index::DynFieldIndex;
use crate::field_index::value::{IndexValue, IndexValueType};

fn make_int_index(entries: &[(i64, u128)]) -> Arc<RwLock<DynFieldIndex>> {
    let mut idx = DynFieldIndex::new(IndexValueType::Int);
    for &(v, row) in entries {
        idx.insert(&IndexValue::Int(v), row).unwrap();
    }
    Arc::new(RwLock::new(idx))
}

fn make_str_index(entries: &[(&str, u128)]) -> Arc<RwLock<DynFieldIndex>> {
    let mut idx = DynFieldIndex::new(IndexValueType::Str);
    for &(v, row) in entries {
        idx.insert(&IndexValue::Str(v.into()), row).unwrap();
    }
    Arc::new(RwLock::new(idx))
}

fn make_bool_index(entries: &[(bool, u128)]) -> Arc<RwLock<DynFieldIndex>> {
    let mut idx = DynFieldIndex::new(IndexValueType::Bool);
    for &(v, row) in entries {
        idx.insert(&IndexValue::Bool(v), row).unwrap();
    }
    Arc::new(RwLock::new(idx))
}

fn schema(fields: &[(&str, FieldId)]) -> SchemaMap {
    fields.iter().map(|&(n, id)| (n.to_string(), id)).collect()
}

#[test]
fn test_int_eq() {
    let age_idx = make_int_index(&[(25, 1), (30, 2), (25, 3)]);
    let s = schema(&[("age", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&age_idx)) } else { None };

    let bm = parse_and_evaluate("age = 25", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![1, 3]);
}

#[test]
fn test_int_gt() {
    let age_idx = make_int_index(&[(10, 1), (20, 2), (30, 3)]);
    let s = schema(&[("age", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&age_idx)) } else { None };

    let bm = parse_and_evaluate("age > 15", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![2, 3]);
}

#[test]
fn test_str_eq() {
    let status_idx = make_str_index(&[("active", 1), ("inactive", 2), ("active", 3)]);
    let s = schema(&[("status", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&status_idx)) } else { None };

    let bm = parse_and_evaluate("status = 'active'", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![1, 3]);
}

#[test]
fn test_str_eq_non_ascii_unicode() {
    // End-to-end: a non-ASCII value indexed as stored must match when queried
    // with the same literal — broken when the lexer mangled UTF-8 byte-wise.
    let name_idx = make_str_index(&[("மின்னல்", 1), ("lightning", 2), ("⚡", 3), ("மின்னல்", 4)]);
    let s = schema(&[("name", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&name_idx)) } else { None };

    let bm = parse_and_evaluate("name = 'மின்னல்'", &s, &get_index).unwrap();
    assert_eq!(bm.iter().collect::<Vec<u128>>(), vec![1, 4]);

    let bm = parse_and_evaluate("name = '⚡'", &s, &get_index).unwrap();
    assert_eq!(bm.iter().collect::<Vec<u128>>(), vec![3]);
}

#[test]
fn test_bool_eq() {
    let active_idx = make_bool_index(&[(true, 1), (false, 2), (true, 3)]);
    let s = schema(&[("active", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&active_idx)) } else { None };

    let bm = parse_and_evaluate("active = true", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![1, 3]);
}

#[test]
fn and_intersects_rows_matching_both_predicates() {
    let age_idx = make_int_index(&[(25, 1), (30, 2), (25, 3)]);
    let status_idx = make_str_index(&[("active", 1), ("active", 2), ("inactive", 3)]);
    let s = schema(&[("age", 0), ("status", 1)]);
    let get_index = |id: FieldId| match id {
        0 => Some(Arc::clone(&age_idx)),
        1 => Some(Arc::clone(&status_idx)),
        _ => None,
    };

    // age = 25 AND status = 'active' → only row 1
    let bm = parse_and_evaluate("age = 25 AND status = 'active'", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![1]);
}

#[test]
fn or_unions_rows_matching_either_predicate() {
    let age_idx = make_int_index(&[(10, 1), (50, 2), (80, 3)]);
    let s = schema(&[("age", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&age_idx)) } else { None };

    let bm = parse_and_evaluate("age < 20 OR age > 70", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![1, 3]);
}

#[test]
fn not_returns_rows_not_matching_predicate() {
    let status_idx = make_str_index(&[("active", 1), ("inactive", 2), ("active", 3)]);
    let s = schema(&[("status", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&status_idx)) } else { None };

    let bm = parse_and_evaluate("NOT status = 'active'", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![2]);
}

#[test]
fn test_in_integers() {
    let age_idx = make_int_index(&[(10, 1), (20, 2), (30, 3), (40, 4)]);
    let s = schema(&[("age", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&age_idx)) } else { None };

    let bm = parse_and_evaluate("age IN (10, 30)", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![1, 3]);
}

#[test]
fn test_in_strings() {
    let status_idx = make_str_index(&[("a", 1), ("b", 2), ("c", 3)]);
    let s = schema(&[("status", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&status_idx)) } else { None };

    let bm = parse_and_evaluate("status IN ('a', 'c')", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![1, 3]);
}

#[test]
fn and_binds_tighter_than_or_changes_result_set() {
    // `a = 1 OR b = 2 AND c = 3` must evaluate as `a = 1 OR (b = 2 AND c = 3)`.
    // Row 1 matches a=1 only; row 2 matches b=2 AND c=3; row 3 matches b=2
    // but not c=3. Correct precedence ⇒ {1, 2}. The old equal-precedence
    // grouping `(a = 1 OR b = 2) AND c = 3` would instead yield {2}.
    let a = make_int_index(&[(1, 1), (9, 2), (9, 3)]);
    let b = make_int_index(&[(9, 1), (2, 2), (2, 3)]);
    let c = make_int_index(&[(9, 1), (3, 2), (9, 3)]);
    let s = schema(&[("a", 0), ("b", 1), ("c", 2)]);
    let get_index = |id: FieldId| match id {
        0 => Some(Arc::clone(&a)),
        1 => Some(Arc::clone(&b)),
        2 => Some(Arc::clone(&c)),
        _ => None,
    };

    let bm = parse_and_evaluate("a = 1 OR b = 2 AND c = 3", &s, &get_index).unwrap();
    assert_eq!(bm.iter().collect::<Vec<u128>>(), vec![1, 2]);

    // Explicit parentheses still force the other grouping → {2}.
    let bm = parse_and_evaluate("(a = 1 OR b = 2) AND c = 3", &s, &get_index).unwrap();
    assert_eq!(bm.iter().collect::<Vec<u128>>(), vec![2]);
}

#[test]
fn test_unknown_field_error() {
    let s: SchemaMap = HashMap::new();
    let get_index = |_: FieldId| None;
    let err = parse_and_evaluate("missing = 1", &s, &get_index).unwrap_err();
    assert!(matches!(err, QueryError::UnknownField { .. }));
}

#[test]
fn test_inactive_field_error() {
    let s = schema(&[("age", 0)]);
    let get_index = |_: FieldId| None; // no active index
    let err = parse_and_evaluate("age = 1", &s, &get_index).unwrap_err();
    assert!(matches!(err, QueryError::InactiveField { .. }));
}

#[test]
fn test_type_mismatch_error() {
    let age_idx = make_int_index(&[(25, 1)]);
    let s = schema(&[("age", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&age_idx)) } else { None };
    // Passing a string to an int field
    let err = parse_and_evaluate("age = 'hello'", &s, &get_index).unwrap_err();
    assert!(matches!(err, QueryError::TypeMismatch { .. }));
}

#[test]
fn test_bool_unsupported_op() {
    let active_idx = make_bool_index(&[(true, 1)]);
    let s = schema(&[("active", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&active_idx)) } else { None };
    let err = parse_and_evaluate("active > true", &s, &get_index).unwrap_err();
    assert!(matches!(err, QueryError::UnsupportedOp { .. }));
}

#[test]
fn test_and_short_circuit_returns_empty_for_valid_query() {
    // A fully-valid query whose left operand matches nothing still returns an
    // empty bitmap (the AND short-circuit), without erroring.
    let age_idx = make_int_index(&[(99, 1)]);
    let active_idx = make_bool_index(&[(true, 1)]);
    let s = schema(&[("age", 0), ("active", 1)]);
    let get_index = |id: FieldId| match id {
        0 => Some(Arc::clone(&age_idx)),
        1 => Some(Arc::clone(&active_idx)),
        _ => None,
    };
    // age = 5 matches nothing; right operand is valid → Ok(empty).
    let bm = parse_and_evaluate("age = 5 AND active = true", &s, &get_index).unwrap();
    assert!(bm.is_empty());
}

// ── Validation runs over the whole AST, regardless of short-circuiting ──────
//
// Even when the left operand of an AND matches nothing (so the right operand's
// bitmap is never computed), an invalid right operand must still error — query
// validity is data-independent. Regression for the AND short-circuit that used
// to hide unknown/inactive/type-invalid/unsupported right-hand predicates.

#[test]
fn test_and_empty_left_still_errors_on_unknown_right_field() {
    let age_idx = make_int_index(&[(99, 1)]);
    let s = schema(&[("age", 0)]); // `missing` is not in the schema
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&age_idx)) } else { None };
    // age = 5 is empty, but `missing` is an unknown field → UnknownField.
    let err = parse_and_evaluate("age = 5 AND missing = 1", &s, &get_index).unwrap_err();
    assert!(matches!(err, QueryError::UnknownField { .. }), "got: {err:?}");
}

#[test]
fn test_and_empty_left_still_errors_on_inactive_right_field() {
    let age_idx = make_int_index(&[(99, 1)]);
    // `status` is a known field but has no active index.
    let s = schema(&[("age", 0), ("status", 1)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&age_idx)) } else { None };
    let err = parse_and_evaluate("age = 5 AND status = 'x'", &s, &get_index).unwrap_err();
    assert!(matches!(err, QueryError::InactiveField { .. }), "got: {err:?}");
}

#[test]
fn test_and_empty_left_still_errors_on_type_mismatch_right() {
    let age_idx = make_int_index(&[(99, 1)]);
    let label_idx = make_str_index(&[("a", 1)]);
    let s = schema(&[("age", 0), ("label", 1)]);
    let get_index = |id: FieldId| match id {
        0 => Some(Arc::clone(&age_idx)),
        1 => Some(Arc::clone(&label_idx)),
        _ => None,
    };
    // age = 5 is empty; `label` is a string field but the value is an int.
    let err = parse_and_evaluate("age = 5 AND label = 1", &s, &get_index).unwrap_err();
    assert!(matches!(err, QueryError::TypeMismatch { .. }), "got: {err:?}");
}

#[test]
fn test_and_empty_left_still_errors_on_unsupported_op_right() {
    let age_idx = make_int_index(&[(99, 1)]);
    let active_idx = make_bool_index(&[(true, 1)]);
    let s = schema(&[("age", 0), ("active", 1)]);
    let get_index = |id: FieldId| match id {
        0 => Some(Arc::clone(&age_idx)),
        1 => Some(Arc::clone(&active_idx)),
        _ => None,
    };
    // age = 5 is empty; `active > true` is an unsupported op on a bool field.
    let err = parse_and_evaluate("age = 5 AND active > true", &s, &get_index).unwrap_err();
    assert!(matches!(err, QueryError::UnsupportedOp { .. }), "got: {err:?}");
}

#[test]
fn test_nested_and_empty_left_still_errors_on_deep_invalid_right() {
    // Short-circuit also must not hide an invalid predicate nested deeper in
    // the right subtree: age = 5 AND (active = true AND missing = 1).
    let age_idx = make_int_index(&[(99, 1)]);
    let active_idx = make_bool_index(&[(true, 1)]);
    let s = schema(&[("age", 0), ("active", 1)]);
    let get_index = |id: FieldId| match id {
        0 => Some(Arc::clone(&age_idx)),
        1 => Some(Arc::clone(&active_idx)),
        _ => None,
    };
    let err = parse_and_evaluate("age = 5 AND (active = true AND missing = 1)", &s, &get_index).unwrap_err();
    assert!(matches!(err, QueryError::UnknownField { .. }), "got: {err:?}");
}

#[test]
fn test_grouped_or_and() {
    // (age < 20 OR age > 80) AND active = true
    let age_idx = make_int_index(&[(10, 1), (50, 2), (90, 3)]);
    let active_idx = make_bool_index(&[(true, 1), (true, 2), (true, 3)]);
    let s = schema(&[("age", 0), ("active", 1)]);
    let get_index = |id: FieldId| match id {
        0 => Some(Arc::clone(&age_idx)),
        1 => Some(Arc::clone(&active_idx)),
        _ => None,
    };
    let bm = parse_and_evaluate("(age < 20 OR age > 80) AND active = true", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![1, 3]);
}

// ── NOT universe tests ─────────────────────────────────────────────────────

#[test]
fn not_excludes_rows_missing_the_field_documented_contract() {
    // Contract (document-store, not SQL — see parse_and_evaluate rustdoc):
    // `NOT status = 'x'` matches rows that HAVE a status value other than 'x';
    // rows with no status field are excluded. Rows 1 and 2 have a status;
    // row 3 has none. NOT status = 'a' ⇒ {2} only (NOT {1}, and row 3 dropped
    // for lacking the field), never {2, 3}.
    let status_idx = make_str_index(&[("a", 1), ("b", 2)]);
    let other_idx = make_int_index(&[(7, 3)]); // row 3 has only `other`, no status
    let s = schema(&[("status", 0), ("other", 1)]);
    let get_index = |id: FieldId| match id {
        0 => Some(Arc::clone(&status_idx)),
        1 => Some(Arc::clone(&other_idx)),
        _ => None,
    };
    let bm = parse_and_evaluate("NOT status = 'a'", &s, &get_index).unwrap();
    assert_eq!(bm.iter().collect::<Vec<u128>>(), vec![2], "row 3 (no status) must be excluded");
}

#[test]
fn test_not_universe_scoped_to_referenced_field() {
    // Row 4 exists only in age_idx, not in status_idx.
    // NOT status = 'active' should NOT include row 4 — it has no status.
    let status_idx = make_str_index(&[("active", 1), ("inactive", 2), ("active", 3)]);
    let age_idx = make_int_index(&[(25, 1), (30, 2), (25, 3), (40, 4)]);
    let s = schema(&[("status", 0), ("age", 1)]);
    let get_index = |id: FieldId| match id {
        0 => Some(Arc::clone(&status_idx)),
        1 => Some(Arc::clone(&age_idx)),
        _ => None,
    };
    let bm = parse_and_evaluate("NOT status = 'active'", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    // Only row 2 has a non-active status; row 4 lacks status entirely.
    assert_eq!(rows, vec![2]);
}

#[test]
fn test_not_compound_inner_collects_all_referenced_fields() {
    // NOT (status = 'active' AND age > 18)
    // Universe = rows with any status OR any age value = {1,2,3,4}
    // Inner match = rows where status='active' AND age>18
    let status_idx = make_str_index(&[("active", 1), ("inactive", 2), ("active", 3)]);
    let age_idx = make_int_index(&[(25, 1), (15, 2), (30, 3), (22, 4)]);
    let s = schema(&[("status", 0), ("age", 1)]);
    let get_index = |id: FieldId| match id {
        0 => Some(Arc::clone(&status_idx)),
        1 => Some(Arc::clone(&age_idx)),
        _ => None,
    };
    // status='active' AND age>18: rows 1 (active,25) and 3 (active,30) match
    // Universe (status OR age) = {1,2,3,4}
    // NOT = {2, 4}
    let bm = parse_and_evaluate("NOT (status = 'active' AND age > 18)", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![2, 4]);
}

#[test]
fn test_not_nested_not_collects_inner_fields() {
    // NOT (NOT status = 'active') is semantically active rows
    let status_idx = make_str_index(&[("active", 1), ("inactive", 2), ("active", 3)]);
    let s = schema(&[("status", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&status_idx)) } else { None };
    let bm = parse_and_evaluate("NOT (NOT status = 'active')", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![1, 3]);
}

#[test]
fn test_not_empty_inner_returns_full_universe() {
    // NOT on something that matches nothing → full universe
    let status_idx = make_str_index(&[("active", 1), ("inactive", 2), ("active", 3)]);
    let s = schema(&[("status", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&status_idx)) } else { None };
    let bm = parse_and_evaluate("NOT status = 'missing'", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    // "missing" matches no rows, so NOT = all rows with a status value
    assert_eq!(rows, vec![1, 2, 3]);
}

// ── Predicate coverage ─────────────────────────────────────────────────────

#[test]
fn test_int_lt() {
    let age_idx = make_int_index(&[(10, 1), (20, 2), (30, 3)]);
    let s = schema(&[("age", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&age_idx)) } else { None };
    let bm = parse_and_evaluate("age < 25", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![1, 2]);
}

#[test]
fn test_int_le() {
    let age_idx = make_int_index(&[(10, 1), (20, 2), (30, 3)]);
    let s = schema(&[("age", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&age_idx)) } else { None };
    let bm = parse_and_evaluate("age <= 20", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![1, 2]);
}

#[test]
fn test_int_ge() {
    let age_idx = make_int_index(&[(10, 1), (20, 2), (30, 3)]);
    let s = schema(&[("age", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&age_idx)) } else { None };
    let bm = parse_and_evaluate("age >= 20", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![2, 3]);
}

#[test]
fn test_int_ne() {
    let age_idx = make_int_index(&[(10, 1), (20, 2), (10, 3)]);
    let s = schema(&[("age", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&age_idx)) } else { None };
    let bm = parse_and_evaluate("age != 10", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![2]);
}

#[test]
fn test_str_ne() {
    let s_idx = make_str_index(&[("a", 1), ("b", 2), ("a", 3)]);
    let s = schema(&[("label", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&s_idx)) } else { None };
    let bm = parse_and_evaluate("label != 'a'", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![2]);
}

#[test]
fn test_bool_ne() {
    let idx = make_bool_index(&[(true, 1), (false, 2), (true, 3)]);
    let s = schema(&[("active", 0)]);
    let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&idx)) } else { None };
    let bm = parse_and_evaluate("active != true", &s, &get_index).unwrap();
    let rows: Vec<u128> = bm.iter().collect();
    assert_eq!(rows, vec![2]);
}

#[test]
fn a_maximally_complex_accepted_query_evaluates_within_a_small_stack() {
    // The parser's node budget is only a real guard if every query it
    // *accepts* can be walked by the recursive consumers (validate →
    // eval_expr → drop) without overflowing an ordinary stack. A max-size
    // flat AND chain is the worst case: no parens, so tree depth equals
    // node count. This test is the other half of the parser's
    // `long_flat_and_chain_is_rejected_by_the_node_budget` — together they
    // pin MAX_PARSE_NODES from both sides, so raising it fails here.
    let terms = (super::super::parser::MAX_PARSE_NODES as usize).div_ceil(2);
    let query = vec!["age = 25"; terms].join(" AND ");

    // 2 MiB is Rust's default thread stack, well under the main thread's
    // 8 MiB — so this catches a too-generous budget that the main thread
    // would happily absorb.
    let rows = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            let age_idx = make_int_index(&[(25, 1), (30, 2)]);
            let s = schema(&[("age", 0)]);
            let get_index = |id: FieldId| if id == 0 { Some(Arc::clone(&age_idx)) } else { None };
            let bm = parse_and_evaluate(&query, &s, &get_index).unwrap();
            bm.iter().collect::<Vec<u128>>()
        })
        .unwrap()
        .join()
        .unwrap();

    assert_eq!(rows, vec![1]);
}
