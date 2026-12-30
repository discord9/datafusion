// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::logical_plan::producer::{
    SubstraitProducer, to_substrait_literal_expr, to_substrait_type,
    to_substrait_type_from_field,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::datatype::FieldExt;
use datafusion::common::{
    DFSchemaRef, ScalarValue, internal_datafusion_err, not_impl_err, substrait_err,
};
use datafusion::logical_expr::{
    Between, BinaryExpr, Expr, ExprSchemable, Like, Operator, expr,
};
use substrait::proto::expression::{RexType, ScalarFunction};
use substrait::proto::function_argument::ArgType;
use substrait::proto::{Expression, FunctionArgument, Type};

pub fn from_scalar_function(
    producer: &mut impl SubstraitProducer,
    fun: &expr::ScalarFunction,
    schema: &DFSchemaRef,
) -> datafusion::common::Result<Expression> {
    let (_, output_field) = Expr::ScalarFunction(fun.clone()).to_field(schema)?;
    from_function(
        producer,
        fun.name(),
        &fun.args,
        output_field.data_type(),
        output_field.is_nullable(),
        schema,
    )
}

pub fn from_higher_order_function(
    producer: &mut impl SubstraitProducer,
    fun: &expr::HigherOrderFunction,
    schema: &DFSchemaRef,
) -> datafusion::common::Result<Expression> {
    let mut lambda_parameters = fun.lambda_parameters(schema)?.into_iter();

    let num_lambdas = fun
        .args
        .iter()
        .filter(|arg| matches!(arg, Expr::Lambda(_)))
        .count();

    if lambda_parameters.len() != num_lambdas {
        return substrait_err!(
            "{} returned {} lambdas but {num_lambdas} expected",
            fun.name(),
            lambda_parameters.len()
        );
    }

    let arguments = fun
        .args
        .iter()
        .map(|arg| {
            let arg = match arg {
                Expr::Lambda(l) => {
                    let lambda_parameters =
                        lambda_parameters.next().ok_or_else(|| {
                            internal_datafusion_err!(
                                "lambda_parameters len should have been checked above"
                            )
                        })?;

                    if l.params.len() > lambda_parameters.len() {
                        return substrait_err!(
                            "Lambda defined {} parameters ({}) but function {} supports only {}",
                            l.params.len(),
                            l.params.join(","),
                            fun.name(),
                            lambda_parameters.len()
                        )
                    }

                    let named_lambda_parameters =
                        std::iter::zip(&l.params, lambda_parameters)
                            .map(|(name, parameter)| parameter.renamed(name))
                            .collect();

                    producer.push_lambda_parameters(named_lambda_parameters)?;

                    let arg = producer.handle_lambda(l, schema);

                    producer.pop_lambda_parameters()?;

                    arg
                }
                _ => producer.handle_expr(arg, schema),
            }?;

            Ok(FunctionArgument {
                arg_type: Some(ArgType::Value(arg)),
            })
        })
        .collect::<datafusion::common::Result<_>>()?;

    let function_anchor = producer.register_function(fun.name().to_string());

    let (_, output_field) = Expr::HigherOrderFunction(fun.clone()).to_field(schema)?;
    let output_type = to_substrait_type(
        producer,
        output_field.data_type(),
        output_field.is_nullable(),
    )?;

    #[expect(deprecated)]
    Ok(Expression {
        rex_type: Some(RexType::ScalarFunction(ScalarFunction {
            function_reference: function_anchor,
            arguments,
            output_type: Some(output_type),
            options: vec![],
            args: vec![],
        })),
    })
}

fn from_function(
    producer: &mut impl SubstraitProducer,
    name: &str,
    args: &[Expr],
    output_type: &DataType,
    output_nullability: bool,
    schema: &DFSchemaRef,
) -> datafusion::common::Result<Expression> {
    let mut arguments: Vec<FunctionArgument> = Vec::with_capacity(args.len());
    for arg in args {
        arguments.push(FunctionArgument {
            arg_type: Some(ArgType::Value(producer.handle_expr(arg, schema)?)),
        });
    }

    let arguments = custom_argument_handler(name, arguments);
    let output_type = to_substrait_type(producer, output_type, output_nullability)?;

    let function_anchor = producer.register_function(name.to_string());
    #[expect(deprecated)]
    Ok(Expression {
        rex_type: Some(RexType::ScalarFunction(ScalarFunction {
            function_reference: function_anchor,
            arguments,
            output_type: Some(output_type),
            options: vec![],
            args: vec![],
        })),
    })
}

// Handle functions that require custom handling for their arguments (e.g. log)
pub fn custom_argument_handler(
    name: &str,
    args: Vec<FunctionArgument>,
) -> Vec<FunctionArgument> {
    match name {
        "log" => {
            if args.len() == 2 {
                let mut args = args;
                args.swap(0, 1);
                args
            } else {
                args
            }
        }
        _ => args,
    }
}

pub fn from_unary_expr(
    producer: &mut impl SubstraitProducer,
    expr: &Expr,
    schema: &DFSchemaRef,
) -> datafusion::common::Result<Expression> {
    let (fn_name, arg) = match expr {
        Expr::Not(arg) => ("not", arg),
        Expr::IsNull(arg) => ("is_null", arg),
        Expr::IsNotNull(arg) => ("is_not_null", arg),
        Expr::IsTrue(arg) => ("is_true", arg),
        Expr::IsFalse(arg) => ("is_false", arg),
        Expr::IsUnknown(arg) => ("is_unknown", arg),
        Expr::IsNotTrue(arg) => ("is_not_true", arg),
        Expr::IsNotFalse(arg) => ("is_not_false", arg),
        Expr::IsNotUnknown(arg) => ("is_not_unknown", arg),
        Expr::Negative(arg) => ("negate", arg),
        expr => not_impl_err!("Unsupported expression: {expr:?}")?,
    };
    let (_, output_field) = expr.to_field(schema)?;
    let output_type = to_substrait_type(
        producer,
        output_field.data_type(),
        output_field.is_nullable(),
    )?;
    to_substrait_unary_scalar_fn(producer, fn_name, arg, schema, &output_type)
}

pub fn from_binary_expr(
    producer: &mut impl SubstraitProducer,
    expr: &BinaryExpr,
    schema: &DFSchemaRef,
) -> datafusion::common::Result<Expression> {
    let BinaryExpr { left, op, right } = expr;
    let l = producer.handle_expr(left, schema)?;
    let r = producer.handle_expr(right, schema)?;
    let (_, output_field) = Expr::BinaryExpr(expr.clone()).to_field(schema)?;
    let output_type = to_substrait_type(
        producer,
        output_field.data_type(),
        output_field.is_nullable(),
    )?;
    Ok(make_binary_op_scalar_func(
        producer,
        &l,
        &r,
        *op,
        &output_type,
    ))
}

pub fn from_like(
    producer: &mut impl SubstraitProducer,
    like: &Like,
    schema: &DFSchemaRef,
) -> datafusion::common::Result<Expression> {
    let Like {
        negated,
        expr,
        pattern,
        escape_char,
        case_insensitive,
    } = like;
    // Greptime compatibility with pre-DF56 wire plans: consumers that predate
    // the `case_sensitivity` option ignore it and only recognize the legacy
    // `ilike` name, so ILIKE keeps that name. The third escape argument is
    // likewise accepted by old and DF56 consumers, keeping ESCAPE pushdown.
    // Options stay empty so the legacy name and option cannot duplicate or
    // contradict each other.
    let function_name = if *case_insensitive { "ilike" } else { "like" };
    // Substrait documents `output_type` as "Must be set to the return type of
    // the function, exactly as derived using the declaration in the extension",
    // and a consumer that reads it rejects the call when it is unset. The type
    // comes from the expression itself so that it matches what DataFusion
    // derives, rather than being restated here.
    let (_, output_field) = Expr::Like(like.clone()).to_field(schema)?;
    let output_type = to_substrait_type_from_field(producer, &output_field)?;

    let function_anchor = producer.register_function(function_name.to_string());
    let substrait_expr = producer.handle_expr(expr, schema)?;
    let substrait_pattern = producer.handle_expr(pattern, schema)?;
    let mut arguments = vec![
        FunctionArgument {
            arg_type: Some(ArgType::Value(substrait_expr)),
        },
        FunctionArgument {
            arg_type: Some(ArgType::Value(substrait_pattern)),
        },
    ];
    if let Some(escape_char) = escape_char {
        let escape_expr = to_substrait_literal_expr(
            producer,
            &ScalarValue::Utf8(Some(escape_char.to_string())),
        )?;
        arguments.push(FunctionArgument {
            arg_type: Some(ArgType::Value(escape_expr)),
        });
    }

    #[expect(deprecated)]
    let substrait_like = Expression {
        rex_type: Some(RexType::ScalarFunction(ScalarFunction {
            function_reference: function_anchor,
            arguments,
            output_type: Some(output_type.clone()),
            args: vec![],
            options: vec![],
        })),
    };

    if *negated {
        let function_anchor = producer.register_function("not".to_string());

        #[expect(deprecated)]
        Ok(Expression {
            rex_type: Some(RexType::ScalarFunction(ScalarFunction {
                function_reference: function_anchor,
                arguments: vec![FunctionArgument {
                    arg_type: Some(ArgType::Value(substrait_like)),
                }],
                // `not` yields the type its argument does.
                output_type: Some(output_type),
                args: vec![],
                options: vec![],
            })),
        })
    } else {
        Ok(substrait_like)
    }
}

/// Util to generate substrait [RexType::ScalarFunction] with one argument
fn to_substrait_unary_scalar_fn(
    producer: &mut impl SubstraitProducer,
    fn_name: &str,
    arg: &Expr,
    schema: &DFSchemaRef,
    output_type: &Type,
) -> datafusion::common::Result<Expression> {
    let function_anchor = producer.register_function(fn_name.to_string());
    let substrait_expr = producer.handle_expr(arg, schema)?;

    Ok(Expression {
        rex_type: Some(RexType::ScalarFunction(ScalarFunction {
            function_reference: function_anchor,
            arguments: vec![FunctionArgument {
                arg_type: Some(ArgType::Value(substrait_expr)),
            }],
            output_type: Some(output_type.clone()),
            options: vec![],
            ..Default::default()
        })),
    })
}

/// Return Substrait scalar function with two arguments
pub fn make_binary_op_scalar_func(
    producer: &mut impl SubstraitProducer,
    lhs: &Expression,
    rhs: &Expression,
    op: Operator,
    output_type: &Type,
) -> Expression {
    let function_anchor = producer.register_function(operator_to_name(op).to_string());
    #[expect(deprecated)]
    Expression {
        rex_type: Some(RexType::ScalarFunction(ScalarFunction {
            function_reference: function_anchor,
            arguments: vec![
                FunctionArgument {
                    arg_type: Some(ArgType::Value(lhs.clone())),
                },
                FunctionArgument {
                    arg_type: Some(ArgType::Value(rhs.clone())),
                },
            ],
            output_type: Some(output_type.clone()),
            args: vec![],
            options: vec![],
        })),
    }
}

pub fn from_between(
    producer: &mut impl SubstraitProducer,
    between: &Between,
    schema: &DFSchemaRef,
) -> datafusion::common::Result<Expression> {
    let Between {
        expr,
        negated,
        low,
        high,
    } = between;

    let expr = if *negated {
        // `expr NOT BETWEEN low AND high` can be translated into (expr < low OR high < expr)
        Expr::or(
            Expr::lt(*expr.clone(), *low.clone()),
            Expr::lt(*high.clone(), *expr.clone()),
        )
    } else {
        // `expr BETWEEN low AND high` can be translated into (low <= expr AND expr <= high)
        Expr::and(
            Expr::lt_eq(*low.clone(), *expr.clone()),
            Expr::lt_eq(*expr.clone(), *high.clone()),
        )
    };
    producer.handle_expr(&expr, schema)
}

pub fn operator_to_name(op: Operator) -> &'static str {
    match op {
        Operator::Eq => "equal",
        Operator::NotEq => "not_equal",
        Operator::Lt => "lt",
        Operator::LtEq => "lte",
        Operator::Gt => "gt",
        Operator::GtEq => "gte",
        Operator::Plus => "add",
        Operator::Minus => "subtract",
        Operator::Multiply => "multiply",
        Operator::Divide => "divide",
        Operator::Modulo => "modulus",
        Operator::And => "and",
        Operator::Or => "or",
        Operator::IsDistinctFrom => "is_distinct_from",
        Operator::IsNotDistinctFrom => "is_not_distinct_from",
        Operator::RegexMatch => "regex_match",
        Operator::RegexIMatch => "regex_imatch",
        Operator::RegexNotMatch => "regex_not_match",
        Operator::RegexNotIMatch => "regex_not_imatch",
        Operator::LikeMatch => "like_match",
        Operator::ILikeMatch => "like_imatch",
        Operator::NotLikeMatch => "like_not_match",
        Operator::NotILikeMatch => "like_not_imatch",
        Operator::BitwiseAnd => "bitwise_and",
        Operator::BitwiseOr => "bitwise_or",
        Operator::StringConcat => "str_concat",
        Operator::AtArrow => "at_arrow",
        Operator::ArrowAt => "arrow_at",
        Operator::Arrow => "arrow",
        Operator::LongArrow => "long_arrow",
        Operator::HashArrow => "hash_arrow",
        Operator::HashLongArrow => "hash_long_arrow",
        Operator::AtAt => "at_at",
        Operator::IntegerDivide => "integer_divide",
        Operator::HashMinus => "hash_minus",
        Operator::AtQuestion => "at_question",
        Operator::Question => "question",
        Operator::QuestionAnd => "question_and",
        Operator::QuestionPipe => "question_pipe",
        Operator::BitwiseXor => "bitwise_xor",
        Operator::BitwiseShiftRight => "bitwise_shift_right",
        Operator::BitwiseShiftLeft => "bitwise_shift_left",
        Operator::Colon => "colon",
    }
}

#[cfg(test)]
mod tests {
    use crate::logical_plan::consumer::{DefaultSubstraitConsumer, SubstraitConsumer};
    use crate::logical_plan::producer::{
        DefaultSubstraitProducer, SubstraitProducer, to_substrait_type,
    };
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::{DFSchema, DFSchemaRef};
    use datafusion::execution::SessionStateBuilder;
    use datafusion::logical_expr::{Expr, Like};
    use datafusion::prelude::{col, lit};
    use substrait::proto::Expression;
    use substrait::proto::expression::literal::LiteralType;
    use substrait::proto::expression::{RexType, ScalarFunction};
    use substrait::proto::function_argument::ArgType;

    fn like_schema() -> datafusion::common::Result<DFSchemaRef> {
        Ok(DFSchemaRef::new(DFSchema::try_from(Schema::new(vec![
            Field::new("s", DataType::Utf8, true),
        ]))?))
    }

    fn make_like(
        negated: bool,
        escape_char: Option<char>,
        case_insensitive: bool,
    ) -> Expr {
        Expr::Like(Like::new(
            negated,
            Box::new(col("s")),
            Box::new(lit("a!%")),
            escape_char,
            case_insensitive,
        ))
    }

    fn scalar_function(expr: &Expression) -> &ScalarFunction {
        let Some(RexType::ScalarFunction(call)) = expr.rex_type.as_ref() else {
            panic!("Substrait ScalarFunction expected")
        };
        call
    }

    /// Greptime fork compatibility: a plain LIKE keeps the DF56 two-argument
    /// `like` call, ILIKE keeps the pre-DF56 `ilike` name because older
    /// consumers ignore `case_sensitivity`, and an explicit ESCAPE keeps the
    /// legacy third string argument. The legacy name is not paired with a
    /// case-sensitivity option, and the DF56 consumer reads every form back
    /// with the same case sensitivity, escape and negation.
    #[tokio::test]
    async fn like_wire_format_is_consumed_with_same_semantics()
    -> datafusion::common::Result<()> {
        let state = SessionStateBuilder::default().build();
        let schema = like_schema()?;
        let mut type_producer = DefaultSubstraitProducer::new(&state);
        let expected_type =
            to_substrait_type(&mut type_producer, &DataType::Boolean, true)?;

        for case_insensitive in [false, true] {
            for escape_char in [None, Some('!')] {
                for negated in [false, true] {
                    let context = format!(
                        "case_insensitive={case_insensitive}, escape_char={escape_char:?}, negated={negated}"
                    );
                    let mut producer = DefaultSubstraitProducer::new(&state);
                    let substrait_expr = producer.handle_expr(
                        &make_like(negated, escape_char, case_insensitive),
                        &schema,
                    )?;
                    let extensions = producer.get_extensions();

                    let outer_call = scalar_function(&substrait_expr);
                    let inner_call = if negated {
                        assert_eq!(
                            extensions.functions.get(&outer_call.function_reference),
                            Some(&"not".to_string()),
                            "{context}"
                        );
                        assert!(outer_call.options.is_empty(), "{context}");
                        assert_eq!(
                            outer_call.output_type,
                            Some(expected_type.clone()),
                            "{context}"
                        );
                        let Some(ArgType::Value(inner)) =
                            outer_call.arguments[0].arg_type.as_ref()
                        else {
                            panic!(
                                "Substrait value argument expected inside `not`: {context}"
                            )
                        };
                        scalar_function(inner)
                    } else {
                        outer_call
                    };

                    let expected_name = if case_insensitive { "ilike" } else { "like" };
                    assert_eq!(
                        extensions.functions.get(&inner_call.function_reference),
                        Some(&expected_name.to_string()),
                        "{context}"
                    );
                    assert_eq!(
                        inner_call.options,
                        vec![],
                        "legacy name must not repeat or contradict case sensitivity: {context}"
                    );
                    assert_eq!(
                        inner_call.output_type,
                        Some(expected_type.clone()),
                        "{context}"
                    );
                    assert_eq!(
                        inner_call.arguments.len(),
                        if escape_char.is_some() { 3 } else { 2 },
                        "{context}"
                    );
                    if let Some(escape) = escape_char {
                        let Some(ArgType::Value(escape_expr)) =
                            inner_call.arguments[2].arg_type.as_ref()
                        else {
                            panic!(
                                "Substrait value argument expected for escape: {context}"
                            )
                        };
                        let Some(RexType::Literal(literal)) =
                            escape_expr.rex_type.as_ref()
                        else {
                            panic!("Substrait literal expected for escape: {context}")
                        };
                        assert_eq!(
                            literal.literal_type,
                            Some(LiteralType::String(escape.to_string())),
                            "{context}"
                        );
                    }

                    let consumer = DefaultSubstraitConsumer::new(&extensions, &state);
                    let consumed = consumer
                        .consume_expression(&substrait_expr, schema.as_ref())
                        .await?;
                    let (parsed_like, consumed_negated) = match consumed {
                        Expr::Not(inner) => match *inner {
                            Expr::Like(like) => (like, true),
                            other => {
                                panic!(
                                    "Expected LIKE inside NOT, got {other:?}: {context}"
                                )
                            }
                        },
                        Expr::Like(like) => (like, false),
                        other => panic!("Expected LIKE, got {other:?}: {context}"),
                    };
                    assert_eq!(consumed_negated, negated, "{context}");
                    assert!(!parsed_like.negated, "negation uses outer `not`: {context}");
                    assert_eq!(
                        parsed_like.case_insensitive, case_insensitive,
                        "{context}"
                    );
                    assert_eq!(parsed_like.escape_char, escape_char, "{context}");
                    assert_eq!(
                        parsed_like.expr.to_string(),
                        col("s").to_string(),
                        "{context}"
                    );
                    assert_eq!(
                        parsed_like.pattern.to_string(),
                        lit("a!%").to_string(),
                        "{context}"
                    );
                }
            }
        }

        Ok(())
    }

    #[tokio::test]
    async fn binary_expr_output_type() -> datafusion::common::Result<()> {
        let state = SessionStateBuilder::default().build();
        let empty_schema = DFSchemaRef::new(DFSchema::empty());
        let mut producer = DefaultSubstraitProducer::new(&state);

        let expr = lit(1i64) + lit(2i64);
        let substrait_expr = producer.handle_expr(&expr, &empty_schema)?;
        if let Expression {
            rex_type: Some(RexType::ScalarFunction(ScalarFunction { output_type, .. })),
        } = substrait_expr
        {
            let expected_type =
                to_substrait_type(&mut producer, &DataType::Int64, false)?;
            assert_eq!(output_type, Some(expected_type));
            Ok(())
        } else {
            panic!("Substrait ScalarFunction expected")
        }
    }

    /// The `like` call carries the type the expression yields, and so does the
    /// `not` that wraps a negated one.
    #[tokio::test]
    async fn like_output_type() -> datafusion::common::Result<()> {
        let state = SessionStateBuilder::default().build();
        let schema =
            DFSchemaRef::new(DFSchema::try_from(Schema::new(vec![Field::new(
                "s",
                DataType::Utf8,
                true,
            )]))?);
        let mut producer = DefaultSubstraitProducer::new(&state);
        // A `LIKE` over a nullable input yields a nullable boolean.
        let expected = to_substrait_type(&mut producer, &DataType::Boolean, true)?;

        let like = Like::new(false, Box::new(col("s")), Box::new(lit("a%")), None, false);
        let substrait_expr = producer.handle_expr(&Expr::Like(like), &schema)?;
        let Some(RexType::ScalarFunction(like_fn)) = substrait_expr.rex_type else {
            panic!("Substrait ScalarFunction expected")
        };
        assert_eq!(like_fn.output_type, Some(expected.clone()));

        let negated =
            Like::new(true, Box::new(col("s")), Box::new(lit("a%")), None, false);
        let substrait_expr = producer.handle_expr(&Expr::Like(negated), &schema)?;
        let Some(RexType::ScalarFunction(not_fn)) = substrait_expr.rex_type else {
            panic!("Substrait ScalarFunction expected")
        };
        assert_eq!(not_fn.output_type, Some(expected.clone()));

        // The `not` wraps the `like`, which carries the type as well.
        let Some(ArgType::Value(Expression {
            rex_type: Some(RexType::ScalarFunction(inner)),
        })) = not_fn.arguments[0].arg_type.clone()
        else {
            panic!("Substrait ScalarFunction expected inside `not`")
        };
        assert_eq!(inner.output_type, Some(expected));
        Ok(())
    }
}
