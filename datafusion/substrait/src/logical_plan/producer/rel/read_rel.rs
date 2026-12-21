// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::logical_plan::producer::{
    SubstraitProducer, balanced_conjunction, to_substrait_named_struct,
};
use datafusion::common::{
    DFSchema, ToDFSchema, not_impl_datafusion_err, substrait_datafusion_err,
};
use datafusion::logical_expr::{EmptyRelation, Expr, TableScan, Values, lit};
use datafusion::scalar::ScalarValue;
use std::sync::Arc;
use substrait::proto::expression::MaskExpression;
use substrait::proto::expression::mask_expression::{StructItem, StructSelect};
use substrait::proto::expression::nested::Struct as NestedStruct;
use substrait::proto::read_rel::{NamedTable, ReadType, VirtualTable};
use substrait::proto::rel::RelType;
use substrait::proto::{FetchRel, ReadRel, Rel, fetch_rel};

/// Converts rows of arbitrary expressions into Substrait nested structs.
///
/// Validates that each row has the expected schema length and converts each expression
/// using the producer's expression handler.
fn convert_expression_rows(
    producer: &mut impl SubstraitProducer,
    rows: &[Vec<Expr>],
    schema_len: usize,
    empty_schema: &Arc<DFSchema>,
) -> datafusion::common::Result<Vec<NestedStruct>> {
    rows.iter()
        .map(|row| {
            if row.len() != schema_len {
                return Err(substrait_datafusion_err!(
                    "Names list must match exactly to nested schema, but found {} uses for {} names",
                    row.len(),
                    schema_len
                ));
            }

            let fields = row
                .iter()
                .map(|expr| producer.handle_expr(expr, empty_schema))
                .collect::<datafusion::common::Result<_>>()?;
            Ok(NestedStruct { fields })
        })
        .collect()
}

pub fn from_table_scan(
    producer: &mut impl SubstraitProducer,
    scan: &TableScan,
) -> datafusion::common::Result<Box<Rel>> {
    let skip = scan.skip.map(i64::try_from).transpose().map_err(|_| {
        not_impl_datafusion_err!("TableScan offset exceeds the supported Int64 range")
    })?;
    let fetch = scan.fetch.map(i64::try_from).transpose().map_err(|_| {
        not_impl_datafusion_err!("TableScan fetch exceeds the supported Int64 range")
    })?;
    let projection = scan.projection.as_ref().map(|p| {
        p.iter()
            .map(|i| StructItem {
                field: *i as i32,
                child: None,
            })
            .collect()
    });

    let projection = projection.map(|struct_items| MaskExpression {
        select: Some(StructSelect { struct_items }),
        maintain_singular_struct: false,
    });

    let table_schema = scan.source.schema().to_dfschema_ref()?;
    let base_schema = to_substrait_named_struct(producer, &table_schema)?;

    let filter_option = if scan.filters.is_empty() {
        None
    } else {
        let table_schema_qualified = Arc::new(
            DFSchema::try_from_qualified_schema(
                scan.table_name.clone(),
                &(scan.source.schema()),
            )
            .unwrap(),
        );

        let combined_expr =
            balanced_conjunction(scan.filters.iter().cloned(), false).unwrap();
        let filter_expr =
            producer.handle_expr(&combined_expr, &table_schema_qualified)?;
        Some(Box::new(filter_expr))
    };

    let read = Box::new(Rel {
        rel_type: Some(RelType::Read(Box::new(ReadRel {
            common: None,
            base_schema: Some(base_schema),
            filter: filter_option,
            best_effort_filter: None,
            projection,
            advanced_extension: None,
            read_type: Some(ReadType::NamedTable(NamedTable {
                names: scan.table_name.to_vec(),
                advanced_extension: None,
            })),
        }))),
    });

    // ReadRel cannot represent pushed-down offsets or limits. Keep them with
    // the scan, even when there is no parent Limit or a Projection separates it.
    if scan.skip.is_none() && scan.fetch.is_none() {
        return Ok(read);
    }
    let empty_schema = Arc::new(DFSchema::empty());
    let offset_mode = skip
        .map(|skip| producer.handle_expr(&lit(skip), &empty_schema))
        .transpose()?
        .map(|expr| fetch_rel::OffsetMode::OffsetExpr(Box::new(expr)));
    let count_mode = fetch
        .map(|fetch| producer.handle_expr(&lit(fetch), &empty_schema))
        .transpose()?
        .map(|expr| fetch_rel::CountMode::CountExpr(Box::new(expr)));
    Ok(Box::new(Rel {
        rel_type: Some(RelType::Fetch(Box::new(FetchRel {
            common: None,
            input: Some(read),
            offset_mode,
            count_mode,
            advanced_extension: None,
        }))),
    }))
}

/// Encodes an EmptyRelation as a Substrait VirtualTable.
///
/// EmptyRelation represents a relation with no input data. When `produce_one_row` is true,
/// it generates a single row with all fields set to their default values (typically NULL).
/// This is used for queries without a FROM clause, such as "SELECT 1 AS one" or
/// "SELECT current_timestamp()".
///
/// When `produce_one_row` is false, it represents a truly empty relation with no rows,
/// used in optimizations or as a placeholder.
pub fn from_empty_relation(
    producer: &mut impl SubstraitProducer,
    e: &EmptyRelation,
) -> datafusion::common::Result<Box<Rel>> {
    let base_schema = to_substrait_named_struct(producer, &e.schema)?;

    let read_type = if e.produce_one_row {
        let empty_schema = Arc::new(DFSchema::empty());
        // Create one row with default scalar values for each field in the schema.
        // For example, an Int32 field gets Int32(NULL), a Utf8 field gets Utf8(NULL), etc.
        // This represents the "phantom row" that provides a context for evaluating
        // scalar expressions in queries without a FROM clause.
        let fields = e
            .schema
            .fields()
            .iter()
            .map(|f| {
                let scalar = ScalarValue::try_from(f.data_type())?;
                producer.handle_expr(&Expr::Literal(scalar, None), &empty_schema)
            })
            .collect::<datafusion::common::Result<_>>()?;

        ReadType::VirtualTable(VirtualTable {
            expressions: vec![NestedStruct { fields }],
            ..Default::default()
        })
    } else {
        ReadType::VirtualTable(VirtualTable::default())
    };
    Ok(Box::new(Rel {
        rel_type: Some(RelType::Read(Box::new(ReadRel {
            common: None,
            base_schema: Some(base_schema),
            filter: None,
            best_effort_filter: None,
            projection: None,
            advanced_extension: None,
            read_type: Some(read_type),
        }))),
    }))
}

pub fn from_values(
    producer: &mut impl SubstraitProducer,
    v: &Values,
) -> datafusion::common::Result<Box<Rel>> {
    let schema_len = v.schema.fields().len();
    let empty_schema = Arc::new(DFSchema::empty());
    let expressions =
        convert_expression_rows(producer, &v.values, schema_len, &empty_schema)?;
    Ok(Box::new(Rel {
        rel_type: Some(RelType::Read(Box::new(ReadRel {
            common: None,
            base_schema: Some(to_substrait_named_struct(producer, &v.schema)?),
            filter: None,
            best_effort_filter: None,
            projection: None,
            advanced_extension: None,
            read_type: Some(ReadType::VirtualTable(VirtualTable {
                expressions,
                ..Default::default()
            })),
        }))),
    }))
}

#[cfg(test)]
mod tests {
    use crate::logical_plan::producer::utils::test_util::{collect_conjuncts, value_arg};
    use crate::logical_plan::producer::{DefaultSubstraitProducer, SubstraitProducer};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::execution::SessionStateBuilder;
    use datafusion::logical_expr::{Expr, LogicalPlan, col, lit, table_scan};
    use prost::Message;
    use substrait::proto::expression::RexType;
    use substrait::proto::expression::literal::LiteralType;
    use substrait::proto::rel::RelType;
    use substrait::proto::{Expression, Rel};

    fn scan_filters_fit_one_mib_stack_and_roundtrip(
        filter_count: usize,
    ) -> datafusion::common::Result<()> {
        let state = SessionStateBuilder::default().build();
        let schema = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
        let plan = table_scan(Some("t"), &schema, None)?.build()?;
        let LogicalPlan::TableScan(mut scan) = plan else {
            panic!("expected TableScan");
        };
        scan.filters = (0..filter_count)
            .map(|i| col("t.a").eq(lit(i as i32)))
            .collect();

        let rel = std::thread::scope(|scope| {
            std::thread::Builder::new()
                .name("one-mib-stack".into())
                .stack_size(1024 * 1024)
                .spawn_scoped(scope, || {
                    let mut producer = DefaultSubstraitProducer::new(&state);
                    producer.handle_table_scan(&scan)
                })
                .unwrap()
                .join()
                .unwrap()
        })?;

        let decoded = Rel::decode(rel.encode_to_vec().as_slice())
            .expect("prost decode table scan rel");
        let Some(RelType::Read(read_rel)) = decoded.rel_type else {
            panic!("expected ReadRel");
        };
        let expression = read_rel.filter.expect("table scan filter");
        let Some(RexType::ScalarFunction(root)) = &expression.rex_type else {
            panic!("expected scalar function filter");
        };
        let and_anchor = root.function_reference;
        let mut leaves = Vec::new();
        collect_conjuncts(&expression, and_anchor, &mut leaves);
        assert_eq!(leaves.len(), filter_count);
        for (i, leaf) in leaves.iter().enumerate() {
            let value = value_arg(leaf, 1);
            let Some(RexType::Literal(literal)) = &value.rex_type else {
                panic!("expected literal filter value, got {value:?}");
            };
            let Some(LiteralType::I32(value)) = literal.literal_type.as_ref() else {
                panic!("expected i32 literal, got {literal:?}");
            };
            assert_eq!(*value, i as i32);
        }
        Ok(())
    }

    #[test]
    fn filter_chains_fit_one_mib_stack_and_roundtrip_order()
    -> datafusion::common::Result<()> {
        for filter_count in [34, 2000] {
            scan_filters_fit_one_mib_stack_and_roundtrip(filter_count)?;
        }
        Ok(())
    }

    #[test]
    fn short_filter_list_keeps_left_fold_and_decodes_deep_not()
    -> datafusion::common::Result<()> {
        const BOOLEAN_COLUMNS: usize = 15;
        const NOT_DEPTH: usize = 29;
        let state = SessionStateBuilder::default().build();
        let fields: Vec<_> = (0..=BOOLEAN_COLUMNS)
            .map(|i| Field::new(format!("b{i}"), DataType::Boolean, true))
            .collect();
        let schema = Schema::new(fields);
        let plan = table_scan(Some("t"), &schema, None)?.build()?;
        let LogicalPlan::TableScan(mut scan) = plan else {
            panic!("expected TableScan");
        };
        let deep_not = (0..NOT_DEPTH)
            .fold(col(format!("t.b{BOOLEAN_COLUMNS}")), |expr, _| {
                Expr::Not(Box::new(expr))
            });
        scan.filters = (0..BOOLEAN_COLUMNS)
            .map(|i| col(format!("t.b{i}")))
            .chain(std::iter::once(deep_not))
            .collect();

        let mut producer = DefaultSubstraitProducer::new(&state);
        let rel = producer.handle_table_scan(&scan)?;
        let decoded = Rel::decode(rel.encode_to_vec().as_slice())
            .expect("prost decode table scan rel");
        let Some(RelType::Read(read_rel)) = decoded.rel_type else {
            panic!("expected ReadRel");
        };
        let expression = read_rel.filter.expect("table scan filter");
        let Some(RexType::ScalarFunction(root)) = &expression.rex_type else {
            panic!("expected scalar function filter");
        };
        let and_anchor = root.function_reference;
        let mut left_spine = 0;
        let mut current: &Expression = &expression;
        while let Some(RexType::ScalarFunction(function)) = &current.rex_type {
            if function.function_reference != and_anchor {
                break;
            }
            left_spine += 1;
            current = value_arg(function, 0);
        }
        assert_eq!(left_spine, BOOLEAN_COLUMNS);

        let right = value_arg(root, 1);
        let Some(RexType::ScalarFunction(right_function)) = &right.rex_type else {
            panic!("expected the deep not filter at the right edge");
        };
        assert_ne!(right_function.function_reference, and_anchor);
        assert_eq!(right_function.arguments.len(), 1);
        Ok(())
    }
}
