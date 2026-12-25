//! Recursive-descent query parser and evaluator.
//!
//! # Grammar
//!
//! ```text
//! query     = expr EOF
//! expr      = and ( "OR" and )*
//! and       = term ( "AND" term )*
//! term      = "NOT" term | "(" expr ")" | predicate
//! predicate = FIELD OP VALUE | FIELD "IS" "MISSING"
//! OP        = "=" | "!=" | "<" | "<=" | ">" | ">=" | "IN"
//!           | "CONTAINS" | "CONTAINS" "ANY" | "CONTAINS" "ALL"
//! VALUE     = string | integer | bool | "(" value_list ")"
//! ```
//!
//! Keywords (`AND`, `OR`, `NOT`, `IN`, `TRUE`, `FALSE`) are case-insensitive.
//! `CONTAINS`, `ANY`, `ALL`, `IS` and `MISSING` are too, and are read as operators
//! only where one can stand, so fields may have these names. The `CONTAINS`
//! operators are for list fields and the others for single-value ones.
//! String literals may be single- or double-quoted.
//!
//! # Quick start
//!
//! ```ignore
//! use minnal_db::field_index::query::{parse_and_evaluate, SchemaMap};
//!
//! // Build SchemaMap from NamespaceSchema::list_fields()
//! let schema: SchemaMap = [("age".to_string(), 0u64)].into();
//!
//! // Provide a closure that looks up the live DynFieldIndex by FieldId
//! let bitmap = parse_and_evaluate("age > 30 AND age < 50", &schema, &|id| {
//!     // return Some(Arc<RwLock<DynFieldIndex>>) or None
//!     todo!()
//! }).unwrap();
//! ```

mod error;
mod eval;
mod lexer;
#[cfg(test)]
mod list_tests;
mod parser;

pub use error::QueryError;
pub use eval::{SchemaMap, evaluate, parse_and_evaluate};
pub use parser::{Op, RawExpr, RawValue, parse};
