/// Query error type for parsing and evaluation failures.
#[derive(Debug, thiserror::Error)]
pub enum QueryError {
    /// Tokenizer or grammar error.
    #[error("syntax error at position {pos}: {msg}")]
    Syntax { pos: usize, msg: String },

    /// Field name not found in the namespace schema.
    #[error("unknown field '{name}'")]
    UnknownField { name: String },

    /// Field is registered in the schema but has no active in-memory index
    /// (call `activate_field_index` first).
    #[error("field '{field}' has no active index; call activate_field_index first")]
    InactiveField { field: String },

    /// Literal type in the query does not match the index value type.
    #[error("type mismatch on field '{field}': index holds {expected} values, query supplied {got}")]
    TypeMismatch {
        field: String,
        expected: &'static str,
        got: &'static str,
    },

    /// Operator is not valid for the field's value type (e.g. `<` on bool).
    #[error("operator '{op}' is not supported for {ty} fields")]
    UnsupportedOp { op: String, ty: &'static str },

    /// A single-value operator on a list field. Refused, since its answer would
    /// be wrong: the index finds `!=` by joining the documents of every *other*
    /// value, which holds documents that have this value too.
    #[error("operator '{op}' is not supported on list field '{field}'; use CONTAINS, CONTAINS ANY or CONTAINS ALL")]
    ListField { field: String, op: String },

    /// A `CONTAINS` operator on a field that holds one value.
    #[error("operator '{op}' is only for list fields, and '{field}' holds a single value; use =, != or IN")]
    NotAListField { field: String, op: String },

    /// IN list is syntactically present but empty.
    #[error("IN value list must not be empty")]
    EmptyInList,

    /// Expression exceeds the parser's complexity limits — too deeply nested,
    /// or too many terms.
    ///
    /// Both limits exist to keep the expression tree walkable with bounded
    /// stack: the parser, the evaluator and `RawExpr`'s own drop glue are all
    /// recursive, and a stack overflow aborts the process rather than
    /// unwinding. See `query::parser::MAX_PARSE_DEPTH` / `MAX_PARSE_NODES`.
    #[error("query is too complex: {msg}")]
    TooComplex { msg: String },
}

impl QueryError {
    /// Convenience constructor for syntax errors.
    pub(super) fn syntax(pos: usize, msg: impl Into<String>) -> Self {
        Self::Syntax { pos, msg: msg.into() }
    }
}
