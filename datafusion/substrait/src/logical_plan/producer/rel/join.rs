// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::logical_plan::producer::{SubstraitProducer, balanced_conjunction};
use datafusion::common::{JoinConstraint, JoinType, NullEquality, not_impl_err};
use datafusion::logical_expr::{Expr, Join, Operator, lit};
use datafusion::prelude::binary_expr;
use std::sync::Arc;
use substrait::proto::rel::RelType;
use substrait::proto::{CrossRel, JoinRel, Rel, join_rel};

pub fn from_join(
    producer: &mut impl SubstraitProducer,
    join: &Join,
) -> datafusion::common::Result<Box<Rel>> {
    // only ON constraints are supported right now
    match join.join_constraint {
        JoinConstraint::On => {}
        JoinConstraint::Using => return not_impl_err!("join constraint: `using`"),
    }

    let left = producer.handle_plan(join.left.as_ref())?;
    let right = producer.handle_plan(join.right.as_ref())?;
    let join_type = to_substrait_jointype(join.join_type);

    let join_expression = match to_substrait_join_expr(
        join.on.clone(),
        join.null_equality,
        join.filter.clone(),
    ) {
        Some(expr) => {
            let in_join_schema = Arc::new(join.left.schema().join(join.right.schema())?);
            producer.handle_expr(&expr, &in_join_schema)?
        }
        None if join.join_type == JoinType::Inner => {
            return Ok(Box::new(Rel {
                rel_type: Some(RelType::Cross(Box::new(CrossRel {
                    common: None,
                    left: Some(left),
                    right: Some(right),
                    advanced_extension: None,
                }))),
            }));
        }
        // The literal needs no input column resolution. Semi, anti, and mark joins
        // can have overlapping input names that cannot form a combined schema.
        None => producer.handle_expr(&lit(true), &join.schema)?,
    };

    Ok(Box::new(Rel {
        rel_type: Some(RelType::Join(Box::new(JoinRel {
            common: None,
            left: Some(left),
            right: Some(right),
            r#type: join_type as i32,
            expression: Some(Box::new(join_expression)),
            post_join_filter: None,
            advanced_extension: None,
        }))),
    }))
}

fn to_substrait_join_expr(
    join_on: Vec<(Expr, Expr)>,
    null_equality: NullEquality,
    join_filter: Option<Expr>,
) -> Option<Expr> {
    // Combine join on and filter conditions into a single Boolean expression (#7611)
    let eq_op = match null_equality {
        NullEquality::NullEqualsNothing => Operator::Eq,
        NullEquality::NullEqualsNull => Operator::IsNotDistinctFrom,
    };
    let keys = join_on
        .into_iter()
        .map(|(left, right)| binary_expr(left, eq_op, right));
    match (
        balanced_conjunction(keys, join_filter.is_some()),
        join_filter,
    ) {
        (Some(keys), Some(filter)) => Some(keys.and(filter)),
        (Some(keys), None) => Some(keys),
        (None, filter) => filter,
    }
}

fn to_substrait_jointype(join_type: JoinType) -> join_rel::JoinType {
    match join_type {
        JoinType::Inner => join_rel::JoinType::Inner,
        JoinType::Left => join_rel::JoinType::Left,
        JoinType::Right => join_rel::JoinType::Right,
        JoinType::Full => join_rel::JoinType::Outer,
        JoinType::LeftAnti => join_rel::JoinType::LeftAnti,
        JoinType::LeftSemi => join_rel::JoinType::LeftSemi,
        JoinType::LeftMark => join_rel::JoinType::LeftMark,
        JoinType::RightMark => join_rel::JoinType::RightMark,
        JoinType::RightAnti => join_rel::JoinType::RightAnti,
        JoinType::RightSemi => join_rel::JoinType::RightSemi,
    }
}

#[cfg(test)]
mod tests {
    use crate::logical_plan::producer::utils::test_util::{collect_conjuncts, value_arg};
    use crate::logical_plan::producer::{
        DefaultSubstraitProducer, SubstraitProducer, to_substrait_type,
    };
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::{JoinConstraint, JoinType, NullEquality};
    use datafusion::execution::SessionStateBuilder;
    use datafusion::logical_expr::utils::conjunction;
    use datafusion::logical_expr::{Join, col, table_scan};
    use prost::Message;
    use std::sync::Arc;
    use substrait::proto::expression::field_reference::ReferenceType as FieldReferenceType;
    use substrait::proto::expression::literal::LiteralType;
    use substrait::proto::expression::reference_segment::ReferenceType as SegmentReferenceType;
    use substrait::proto::expression::{Literal, RexType, ScalarFunction};
    use substrait::proto::rel::RelType;
    use substrait::proto::{CrossRel, Expression, JoinRel, Rel, join_rel};

    fn field_index(expr: &Expression) -> i32 {
        let Some(RexType::Selection(field_ref)) = &expr.rex_type else {
            panic!("expected field reference, got {expr:?}");
        };
        let Some(FieldReferenceType::DirectReference(direct)) = &field_ref.reference_type
        else {
            panic!("expected direct reference, got {field_ref:?}");
        };
        let Some(SegmentReferenceType::StructField(field)) = &direct.reference_type
        else {
            panic!("expected struct field, got {direct:?}");
        };
        field.field
    }

    #[test]
    fn test_from_join() -> datafusion::common::Result<()> {
        let state = SessionStateBuilder::default().build();
        let mut producer = DefaultSubstraitProducer::new(&state);

        let schema = Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
            Field::new("c", DataType::Int32, false),
        ]);
        let left_scan = table_scan(Some("t1"), &schema, None)?.build()?;
        let right_scan = table_scan(Some("t2"), &schema, None)?.build()?;
        let join = Join::try_new(
            Arc::new(left_scan.clone()),
            Arc::new(right_scan.clone()),
            vec![(col("t1.a"), col("t2.a")), (col("t1.b"), col("t2.b"))],
            Some(col("t1.c").gt(col("t2.c"))),
            JoinType::Inner,
            JoinConstraint::On,
            NullEquality::NullEqualsNothing,
            false,
        )?;
        let join_expr = producer.handle_join(&join)?;

        let in_join_schema = Arc::new(join.left.schema().join(join.right.schema())?);
        let expected_join_expr = conjunction(vec![
            // Join on
            col("t1.a").eq(col("t2.a")),
            col("t1.b").eq(col("t2.b")),
            // Join filter
            col("t1.c").gt(col("t2.c")),
        ])
        .unwrap();
        let expected_join_expression =
            producer.handle_expr(&expected_join_expr, &in_join_schema)?;

        assert_eq!(
            join_expr,
            Box::new(Rel {
                rel_type: Some(RelType::Join(Box::new(JoinRel {
                    common: None,
                    left: Some(producer.handle_plan(&left_scan)?),
                    right: Some(producer.handle_plan(&right_scan)?),
                    r#type: join_rel::JoinType::Inner as i32,
                    expression: Some(Box::new(expected_join_expression.clone())),
                    post_join_filter: None,
                    advanced_extension: None,
                })))
            })
        );

        // Check that the join_expression has the expected output_type
        if let Expression {
            rex_type: Some(RexType::ScalarFunction(ScalarFunction { output_type, .. })),
        } = expected_join_expression
        {
            let expected_type =
                to_substrait_type(&mut producer, &DataType::Boolean, false)?;
            assert_eq!(output_type, Some(expected_type));
        } else {
            panic!("Substrait ScalarFunction expected")
        }

        Ok(())
    }

    fn join_keys_fit_one_mib_stack_and_roundtrip_order(
        key_count: usize,
        with_filter: bool,
    ) -> datafusion::common::Result<()> {
        let state = SessionStateBuilder::default().build();
        let fields: Vec<Field> = (0..key_count)
            .map(|i| Field::new(format!("c{i}"), DataType::Int32, false))
            .collect();
        let schema = Schema::new(fields);
        let left_scan = Arc::new(table_scan(Some("t1"), &schema, None)?.build()?);
        let right_scan = Arc::new(table_scan(Some("t2"), &schema, None)?.build()?);
        let keys = (0..key_count)
            .map(|i| (col(format!("t1.c{i}")), col(format!("t2.c{i}"))))
            .collect();
        let join_filter = with_filter.then(|| col("t1.c0").gt(col("t2.c1")));
        let join = Join::try_new(
            Arc::clone(&left_scan),
            Arc::clone(&right_scan),
            keys,
            join_filter,
            JoinType::Inner,
            JoinConstraint::On,
            NullEquality::NullEqualsNothing,
            false,
        )?;

        let rel = std::thread::scope(|scope| {
            std::thread::Builder::new()
                .name("one-mib-stack".into())
                .stack_size(1024 * 1024)
                .spawn_scoped(scope, || {
                    let mut producer = DefaultSubstraitProducer::new(&state);
                    producer.handle_join(&join)
                })
                .unwrap()
                .join()
                .unwrap()
        })?;

        let decoded =
            Rel::decode(rel.encode_to_vec().as_slice()).expect("prost decode join rel");
        let Some(RelType::Join(join_rel)) = decoded.rel_type else {
            panic!("expected JoinRel");
        };
        let expression = join_rel.expression.expect("join expression");
        let Some(RexType::ScalarFunction(root)) = &expression.rex_type else {
            panic!("expected scalar function join expression");
        };
        let and_anchor = root.function_reference;
        let mut leaves = Vec::new();
        collect_conjuncts(&expression, and_anchor, &mut leaves);
        assert_eq!(leaves.len(), key_count + usize::from(with_filter));
        for (i, leaf) in leaves.iter().take(key_count).enumerate() {
            assert_eq!(field_index(value_arg(leaf, 0)), i as i32);
            assert_eq!(field_index(value_arg(leaf, 1)), key_count as i32 + i as i32);
        }
        if with_filter {
            let filter = leaves[key_count];
            assert_eq!(field_index(value_arg(filter, 0)), 0);
            assert_eq!(field_index(value_arg(filter, 1)), key_count as i32 + 1);
        }
        Ok(())
    }

    #[test]
    fn many_join_keys_fit_one_mib_stack_and_roundtrip_order()
    -> datafusion::common::Result<()> {
        join_keys_fit_one_mib_stack_and_roundtrip_order(2000, false)?;
        join_keys_fit_one_mib_stack_and_roundtrip_order(33, true)?;
        Ok(())
    }

    #[test]
    fn conditionless_inner_join_is_cross_rel() {
        let state = SessionStateBuilder::default().build();
        let mut producer = DefaultSubstraitProducer::new(&state);
        let schema = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
        let left = Arc::new(
            table_scan(Some("t1"), &schema, None)
                .unwrap()
                .build()
                .unwrap(),
        );
        let right = Arc::new(
            table_scan(Some("t2"), &schema, None)
                .unwrap()
                .build()
                .unwrap(),
        );

        let inner = Join::try_new(
            Arc::clone(&left),
            Arc::clone(&right),
            vec![],
            None,
            JoinType::Inner,
            JoinConstraint::On,
            NullEquality::NullEqualsNothing,
            false,
        )
        .unwrap();
        let expected = Rel {
            rel_type: Some(RelType::Cross(Box::new(CrossRel {
                common: None,
                left: Some(producer.handle_plan(&left).unwrap()),
                right: Some(producer.handle_plan(&right).unwrap()),
                advanced_extension: None,
            }))),
        };

        assert_eq!(producer.handle_join(&inner).unwrap(), Box::new(expected));
    }

    #[test]
    fn conditionless_joins_with_overlapping_inputs() -> datafusion::common::Result<()> {
        let state = SessionStateBuilder::default().build();
        let schema = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
        let qualified = table_scan(Some("t1"), &schema, None)?.build()?;
        let unqualified = table_scan(Some("t1"), &schema, None)?
            .project(vec![col("t1.a").alias("a")])?
            .build()?;

        for input in [qualified, unqualified] {
            let input = Arc::new(input);
            for join_type in [
                JoinType::LeftSemi,
                JoinType::LeftAnti,
                JoinType::RightSemi,
                JoinType::RightAnti,
                JoinType::LeftMark,
                JoinType::RightMark,
            ] {
                let mut producer = DefaultSubstraitProducer::new(&state);
                let join = Join::try_new(
                    Arc::clone(&input),
                    Arc::clone(&input),
                    vec![],
                    None,
                    join_type,
                    JoinConstraint::On,
                    NullEquality::NullEqualsNothing,
                    false,
                )?;
                let rel = producer.handle_join(&join)?;
                let Some(RelType::Join(join_rel)) = rel.rel_type else {
                    panic!("expected JoinRel for {join_type:?}");
                };
                assert_eq!(
                    join_rel.r#type,
                    super::to_substrait_jointype(join_type) as i32
                );
                assert!(matches!(
                    join_rel.expression.as_deref(),
                    Some(Expression {
                        rex_type: Some(RexType::Literal(Literal {
                            literal_type: Some(LiteralType::Boolean(true)),
                            ..
                        })),
                    })
                ));
            }
        }
        Ok(())
    }
}
