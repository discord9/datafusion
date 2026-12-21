// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::logical_plan::producer::SubstraitProducer;
use datafusion::arrow::datatypes::{DataType, Field, TimeUnit};
use datafusion::common::{DFSchemaRef, plan_err};
use datafusion::logical_expr::{Expr, SortExpr};
use substrait::proto::sort_field::{SortDirection, SortKind};
use substrait::proto::{Expression, SortField};

// prost's default decode recursion limit is 100 nested messages. A conjunction
// sits two messages below Rel, each of its N - 1 AND levels adds three messages
// (Expression -> ScalarFunction -> FunctionArgument -> Expression), and the
// shallowest possible leaf adds one more, for at least 3 * N messages total.
// Left-folding more than 100 / 3 conjuncts (minus any wrapper conjunctions)
// can therefore never decode, while shorter lists keep their original shape.
const MAX_LEFT_FOLD_CONJUNCTS: usize = 100 / 3;

pub(crate) fn balanced_conjunction(
    expressions: impl IntoIterator<Item = Expr, IntoIter: ExactSizeIterator>,
    has_outer_conjunct: bool,
) -> Option<Expr> {
    let mut expressions = expressions.into_iter();
    let len = expressions.len();
    if len + usize::from(has_outer_conjunct) <= MAX_LEFT_FOLD_CONJUNCTS {
        expressions.reduce(Expr::and)
    } else {
        Some(build_balanced_and(&mut expressions, len))
    }
}

fn build_balanced_and(expressions: &mut impl Iterator<Item = Expr>, len: usize) -> Expr {
    if len == 1 {
        return expressions.next().expect("iterator length matches len");
    }
    let left_len = len / 2;
    let left = build_balanced_and(expressions, left_len);
    let right = build_balanced_and(expressions, len - left_len);
    left.and(right)
}

// Substrait wants a list of all field names, including nested fields from structs,
// also from within e.g. lists and maps. However, it does not want the list and map field names
// themselves - only proper structs fields are considered to have useful names.
pub(crate) fn flatten_names(
    field: &Field,
    skip_self: bool,
    names: &mut Vec<String>,
) -> datafusion::common::Result<()> {
    if !skip_self {
        names.push(field.name().to_string());
    }
    match field.data_type() {
        DataType::Struct(fields) => {
            for field in fields {
                flatten_names(field, false, names)?;
            }
            Ok(())
        }
        DataType::List(l) => flatten_names(l, true, names),
        DataType::LargeList(l) => flatten_names(l, true, names),
        DataType::Map(m, _) => match m.data_type() {
            DataType::Struct(key_and_value) if key_and_value.len() == 2 => {
                flatten_names(&key_and_value[0], true, names)?;
                flatten_names(&key_and_value[1], true, names)
            }
            _ => plan_err!("Map fields must contain a Struct with exactly 2 fields"),
        },
        _ => Ok(()),
    }?;
    Ok(())
}

pub(crate) fn substrait_sort_field(
    producer: &mut impl SubstraitProducer,
    sort: &SortExpr,
    schema: &DFSchemaRef,
) -> datafusion::common::Result<SortField> {
    let SortExpr {
        expr,
        asc,
        nulls_first,
    } = sort;
    let e = producer.handle_expr(expr, schema)?;
    let d = match (asc, nulls_first) {
        (true, true) => SortDirection::AscNullsFirst,
        (true, false) => SortDirection::AscNullsLast,
        (false, true) => SortDirection::DescNullsFirst,
        (false, false) => SortDirection::DescNullsLast,
    };
    Ok(SortField {
        expr: Some(e),
        sort_kind: Some(SortKind::Direction(d as i32)),
    })
}

pub(crate) fn to_substrait_precision(time_unit: &TimeUnit) -> i32 {
    match time_unit {
        TimeUnit::Second => 0,
        TimeUnit::Millisecond => 3,
        TimeUnit::Microsecond => 6,
        TimeUnit::Nanosecond => 9,
    }
}

/// Wraps an expression with a `not()` function.
pub(crate) fn negate(
    producer: &mut impl SubstraitProducer,
    expr: Expression,
) -> Expression {
    let function_anchor = producer.register_function("not".to_string());

    #[expect(deprecated)]
    Expression {
        rex_type: Some(substrait::proto::expression::RexType::ScalarFunction(
            substrait::proto::expression::ScalarFunction {
                function_reference: function_anchor,
                arguments: vec![substrait::proto::FunctionArgument {
                    arg_type: Some(substrait::proto::function_argument::ArgType::Value(
                        expr,
                    )),
                }],
                output_type: None,
                args: vec![],
                options: vec![],
            },
        )),
    }
}

#[cfg(test)]
pub(crate) mod test_util {
    use substrait::proto::Expression;
    use substrait::proto::expression::{RexType, ScalarFunction};
    use substrait::proto::function_argument::ArgType;

    pub(crate) fn value_arg(function: &ScalarFunction, index: usize) -> &Expression {
        match function.arguments[index].arg_type.as_ref() {
            Some(ArgType::Value(expr)) => expr,
            other => panic!("expected value argument, got {other:?}"),
        }
    }

    pub(crate) fn collect_conjuncts<'a>(
        expr: &'a Expression,
        and_anchor: u32,
        leaves: &mut Vec<&'a ScalarFunction>,
    ) {
        let Some(RexType::ScalarFunction(function)) = &expr.rex_type else {
            panic!("expected scalar function, got {expr:?}");
        };
        if function.function_reference != and_anchor {
            leaves.push(function);
            return;
        }
        for index in 0..function.arguments.len() {
            collect_conjuncts(value_arg(function, index), and_anchor, leaves);
        }
    }
}
