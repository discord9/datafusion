// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Checks the [`PhysicalOptimizer`] contract that the built-in rules are
//! reorderable: every case runs a generated query with the default rule order
//! and with a seeded permutation of the rules between the anchor rules, then
//! compares the results.
//!
//! Three oracles cover the generated queries:
//!
//! - A query whose outermost level has a unique total `ORDER BY` returns a
//!   deterministic row sequence, so both runs must agree row for row in output
//!   order.
//! - A query without an outermost total order, including one that only orders a
//!   subquery, must agree on the sorted row multiset, duplicates included.
//! - A query with an unordered `LIMIT`/`OFFSET` returns an arbitrary subset, but
//!   the number of rows is deterministic: both runs must agree on the count, and
//!   the count must be `min(n, rows)` (`max(0, min(n, rows - k))` with an
//!   `OFFSET`). This is the oracle that catches a query-wide `LIMIT` degraded to
//!   a per-partition fetch, which leaves every row valid but returns too many.
//!
//! [`PhysicalOptimizer`]: datafusion_physical_optimizer::optimizer::PhysicalOptimizer

use std::fmt;
use std::fmt::Write as _;
use std::future::Future;
use std::sync::Arc;

use arrow::array::{Int32Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::execution::session_state::{SessionState, SessionStateBuilder};
use datafusion::prelude::SessionContext;
use datafusion_common::{DataFusionError, Result, internal_datafusion_err, internal_err};
use datafusion_physical_optimizer::PhysicalOptimizerRule;
use datafusion_physical_optimizer::optimizer::PhysicalOptimizer;
use datafusion_physical_optimizer::sanity_checker::check_plan_tree_sanity;
use datafusion_physical_plan::{ExecutionPlan, collect, displayable};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use test_utils::fuzz::FuzzTest;

/// Rules that make the plan executable, in their default relative order. Only
/// the rules between them may be permuted.
const ANCHOR_RULES: [&str; 3] = [
    "OutputRequirements",
    "EnsureRequirements",
    "OutputRequirements",
];

/// Row values for the `c` column; a small domain so groups and predicates see
/// repeated values.
const STRINGS: [&str; 6] = ["a", "bb", "cc", "dd", "ee", "ff"];

/// Start of the `t2.d` range. `t1.a` stays below it, so `t1.a UNION ALL t2.d`
/// has a unique sort key.
const T2_D_BASE: i32 = 100_000;

pub(crate) struct RuleSequenceFuzzer;

pub(crate) struct RuleSequenceDataset {
    dataset_seed: u64,
    state: SessionState,
    /// `SELECT count(*) FROM t1`, counted once per dataset; the count oracle
    /// needs it for its expectation.
    t1_rows: usize,
}

impl FuzzTest for RuleSequenceFuzzer {
    type Dataset = RuleSequenceDataset;

    fn name(&self) -> &str {
        "rule_sequence"
    }

    fn prepare_dataset(
        &self,
        dataset_seed: u64,
    ) -> impl Future<Output = Result<Self::Dataset>> {
        dataset(dataset_seed)
    }

    async fn run_case(&self, dataset: &Self::Dataset, case_seed: u64) -> Result<()> {
        let mut rng = StdRng::seed_from_u64(case_seed);
        let query = random_query(&mut rng);
        let details = CaseDetails {
            dataset_seed: dataset.dataset_seed,
            case_seed,
            oracle: query.oracle.kind(),
            sql: &query.sql,
        };

        let mut default = run_query(dataset, None, &query.sql)
            .await
            .map_err(|error| case_failure(&details, "default rule order", error))?;

        let rules = shuffled_rules(&mut rng)?;
        let rule_order = rule_order(&rules);
        let mut shuffled = run_query(dataset, Some(rules), &query.sql)
            .await
            .map_err(|error| case_failure(&details, &rule_order, error))?;

        check_plan_tree_sanity(&shuffled.plan, &dataset.state.config_options().optimizer)
            .map_err(|error| case_failure(&details, &rule_order, error))?;

        match &query.oracle {
            oracle @ (Oracle::Ordered | Oracle::Multiset) => {
                if !oracle.rows_match(&mut default.rows, &mut shuffled.rows) {
                    let headline = if matches!(oracle, Oracle::Ordered) {
                        "reordering the physical optimizer rules changed the result \
                         row order"
                    } else {
                        "reordering the physical optimizer rules changed the results"
                    };
                    return Err(mismatch(
                        headline,
                        &details,
                        &rule_order,
                        &rows_report(&default, &shuffled),
                    ));
                }
            }
            Oracle::Count(count) => {
                let source_rows = match &count.source {
                    CountSource::TableT1 => dataset.t1_rows,
                    CountSource::Query(sql) => count_rows(&dataset.state, sql)
                        .await
                        .map_err(|error| case_failure(&details, &rule_order, error))?,
                };
                let default_count = default.rows.len();
                let shuffled_count = shuffled.rows.len();
                let expected = count.expected(source_rows);
                if default_count != expected || shuffled_count != expected {
                    let headline = if default_count == shuffled_count {
                        "the row count of an unordered LIMIT/OFFSET does not match \
                         the expected count"
                    } else {
                        "reordering the physical optimizer rules changed the row count \
                         of an unordered LIMIT/OFFSET"
                    };
                    return Err(mismatch(
                        headline,
                        &details,
                        &rule_order,
                        &count_report(&default, &shuffled, count, source_rows),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Builds the tables once; every case in the dataset reuses this state.
async fn dataset(dataset_seed: u64) -> Result<RuleSequenceDataset> {
    let mut rng = StdRng::seed_from_u64(dataset_seed);
    let (t1, t1_id_bound) = random_t1(&mut rng)?;
    let t2 = random_t2(&mut rng, t1_id_bound)?;

    let state = SessionStateBuilder::new().with_default_features().build();
    let ctx = SessionContext::new_with_state(state);
    for (name, partitions) in [("t1", t1), ("t2", t2)] {
        let schema = partitions[0][0].schema();
        ctx.register_table(name, Arc::new(MemTable::try_new(schema, partitions)?))?;
    }

    let state = ctx.state();
    let t1_rows = count_rows(&state, "SELECT count(*) FROM t1").await?;
    Ok(RuleSequenceDataset {
        dataset_seed,
        state,
        t1_rows,
    })
}

/// Everything needed to reproduce a failing case.
struct CaseDetails<'a> {
    dataset_seed: u64,
    case_seed: u64,
    oracle: &'a str,
    sql: &'a str,
}

impl fmt::Display for CaseDetails<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "dataset seed: {}\ncase seed: {}\noracle: {}\nsql: {}",
            self.dataset_seed, self.case_seed, self.oracle, self.sql
        )
    }
}

fn case_failure(
    details: &CaseDetails<'_>,
    rule_order: &str,
    error: DataFusionError,
) -> DataFusionError {
    DataFusionError::Context(
        format!(
            "reordered physical optimizer rules failed\n{details}\nrule order: {rule_order}"
        ),
        Box::new(error),
    )
}

fn mismatch(
    headline: &str,
    details: &CaseDetails<'_>,
    rule_order: &str,
    body: &str,
) -> DataFusionError {
    internal_datafusion_err!("{headline}\n{details}\nrule order: {rule_order}\n\n{body}")
}

/// A generated query and the oracle that decides whether both runs agree.
struct Query {
    sql: String,
    oracle: Oracle,
}

impl Query {
    /// A query whose outermost `ORDER BY` is a unique total order, so the raw
    /// output row sequence is fully determined.
    fn ordered(sql: String) -> Self {
        Self {
            sql,
            oracle: Oracle::Ordered,
        }
    }

    /// A query whose result rows are fully determined, but only as a multiset.
    fn multiset(sql: String) -> Self {
        Self {
            sql,
            oracle: Oracle::Multiset,
        }
    }
}

/// How a case compares the two executions.
enum Oracle {
    /// The outermost query has a unique total `ORDER BY`, so the raw row
    /// sequence must match.
    Ordered,
    /// No outermost total order, so the sorted row multiset must match,
    /// duplicates included.
    Multiset,
    /// `LIMIT`/`OFFSET` without a total ordering: which rows come back is
    /// arbitrary, but how many come back is not.
    Count(CountExpectation),
}

impl Oracle {
    fn kind(&self) -> &'static str {
        match self {
            Self::Ordered => "row sequence (outer total order)",
            Self::Multiset => "row multiset (no outer total order)",
            Self::Count(_) => "row count (unordered LIMIT/OFFSET)",
        }
    }

    /// Compares the two row lists for the row oracles, sorting both in place
    /// for the multiset oracle.
    fn rows_match(&self, default: &mut [String], shuffled: &mut [String]) -> bool {
        match self {
            Self::Ordered => default == shuffled,
            Self::Multiset => {
                default.sort_unstable();
                shuffled.sort_unstable();
                default == shuffled
            }
            Self::Count(_) => unreachable!("row count uses its own oracle"),
        }
    }
}

/// The `LIMIT`/`OFFSET` of a count case, and how to count the rows they apply to.
struct CountExpectation {
    limit: usize,
    offset: usize,
    source: CountSource,
}

impl CountExpectation {
    /// `min(limit, rows - offset)`, and never negative.
    fn expected(&self, source_rows: usize) -> usize {
        source_rows.saturating_sub(self.offset).min(self.limit)
    }
}

/// The relation the `LIMIT`/`OFFSET` applies to.
enum CountSource {
    /// The unfiltered `t1`, counted once per dataset.
    TableT1,
    /// A filtered or combined relation, counted once per case.
    Query(String),
}

/// One query's plan and its result rows in output order.
struct Execution {
    plan: Arc<dyn ExecutionPlan>,
    plan_text: String,
    rows: Vec<String>,
}

fn rows_report(default: &Execution, shuffled: &Execution) -> String {
    let first_difference = default
        .rows
        .iter()
        .zip(&shuffled.rows)
        .position(|(default, shuffled)| default != shuffled);
    let rows = match first_difference {
        Some(index) => format!(
            "first differing result row: {index}\n  default:   {}\n  reordered: {}",
            default.rows[index], shuffled.rows[index]
        ),
        None => "one result is a prefix of the other".to_string(),
    };
    format!(
        "{} rows in default order, {} rows in reordered order\n{rows}\n\n{}",
        default.rows.len(),
        shuffled.rows.len(),
        plans(default, shuffled)
    )
}

fn count_report(
    default: &Execution,
    shuffled: &Execution,
    count: &CountExpectation,
    source_rows: usize,
) -> String {
    format!(
        "default count: {}\nreordered count: {}\nexpected count: {} \
         (LIMIT {}, OFFSET {}, {} rows entering the LIMIT)\n\n{}",
        default.rows.len(),
        shuffled.rows.len(),
        count.expected(source_rows),
        count.limit,
        count.offset,
        source_rows,
        plans(default, shuffled)
    )
}

fn plans(default: &Execution, shuffled: &Execution) -> String {
    format!(
        "default rule order plan:\n{}\nreordered rule plan:\n{}",
        default.plan_text, shuffled.plan_text
    )
}

async fn run_query(
    dataset: &RuleSequenceDataset,
    rules: Option<Vec<Arc<dyn PhysicalOptimizerRule + Send + Sync>>>,
    sql: &str,
) -> Result<Execution> {
    let state = match rules {
        Some(rules) => SessionStateBuilder::new_from_existing(dataset.state.clone())
            .with_physical_optimizer_rules(rules)
            .build(),
        None => dataset.state.clone(),
    };
    let ctx = SessionContext::new_with_state(state);
    let dataframe = ctx.sql(sql).await?;
    let plan = dataframe.create_physical_plan().await?;
    let plan_text = displayable(plan.as_ref()).indent(true).to_string();
    let batches = collect(Arc::clone(&plan), Arc::new(dataframe.task_ctx())).await?;
    Ok(Execution {
        plan,
        plan_text,
        rows: result_rows(&batches)?,
    })
}

/// Runs `SELECT count(*) ...` and returns the count.
async fn count_rows(state: &SessionState, sql: &str) -> Result<usize> {
    let ctx = SessionContext::new_with_state(state.clone());
    let batches = ctx.sql(sql).await?.collect().await?;
    let mut rows = 0;
    for batch in batches {
        let counts = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| {
                internal_datafusion_err!("expected count(*) to yield Int64")
            })?;
        for &count in counts.values().iter() {
            rows += usize::try_from(count)
                .map_err(|_| internal_datafusion_err!("expected count(*) >= 0"))?;
        }
    }
    Ok(rows)
}

fn result_rows(batches: &[RecordBatch]) -> Result<Vec<String>> {
    let mut rows = Vec::new();
    for batch in batches {
        for row in 0..batch.num_rows() {
            let mut values = Vec::with_capacity(batch.num_columns());
            for column in batch.columns() {
                values.push(array_value_to_string(column, row)?);
            }
            rows.push(values.join(", "));
        }
    }
    Ok(rows)
}

/// Copies the default rule list and shuffles the rules between the anchors.
fn shuffled_rules(
    rng: &mut StdRng,
) -> Result<Vec<Arc<dyn PhysicalOptimizerRule + Send + Sync>>> {
    let mut rules = PhysicalOptimizer::new().rules;
    let anchors: Vec<usize> = rules
        .iter()
        .enumerate()
        .filter(|(_, rule)| ANCHOR_RULES.contains(&rule.name()))
        .map(|(index, _)| index)
        .collect();
    let found: Vec<&str> = anchors.iter().map(|&index| rules[index].name()).collect();
    if found != ANCHOR_RULES {
        return internal_err!(
            "expected the anchor rules {ANCHOR_RULES:?} in the default rule list, found {found:?}"
        );
    }

    let mut start = 0;
    for &anchor in &anchors {
        rules[start..anchor].shuffle(rng);
        start = anchor + 1;
    }
    rules[start..].shuffle(rng);
    Ok(rules)
}

fn rule_order(rules: &[Arc<dyn PhysicalOptimizerRule + Send + Sync>]) -> String {
    rules
        .iter()
        .enumerate()
        .map(|(index, rule)| format!("{index}:{}", rule.name()))
        .collect::<Vec<_>>()
        .join(", ")
}

fn random_query(rng: &mut StdRng) -> Query {
    match rng.random_range(0..7) {
        0 => projection_sql(rng),
        1 => aggregate_sql(rng),
        2 => join_sql(rng),
        3 => union_sql(rng),
        4 => Query::multiset(subquery_sql(rng)),
        5 => unordered_limit_sql(rng),
        6 => unordered_union_limit_sql(rng),
        _ => unreachable!(),
    }
}

fn projection_sql(rng: &mut StdRng) -> Query {
    let mut sql = format!("SELECT {} FROM t1", columns(rng, &["a", "b", "c"]));
    push_filter(&mut sql, t1_filter(rng));
    if rng.random_bool(0.6) {
        sql.push_str(" ORDER BY a ");
        sql.push_str(&limit_clause(rng));
        Query::ordered(sql)
    } else {
        Query::multiset(sql)
    }
}

fn aggregate_sql(rng: &mut StdRng) -> Query {
    let group = ["b", "c"][rng.random_range(0..2)];
    let aggregate = [
        "count(*)", "count(b)", "sum(a)", "sum(b)", "min(b)", "max(b)",
    ][rng.random_range(0..6)];
    let mut sql = format!("SELECT {group}, {aggregate} AS agg FROM t1");
    push_filter(&mut sql, t1_filter(rng));
    let _ = write!(sql, " GROUP BY {group}");
    if rng.random_bool(0.4) {
        let _ = write!(sql, " HAVING count(*) > {}", rng.random_range(1..3));
    }
    if rng.random_bool(0.5) {
        let _ = write!(sql, " ORDER BY {group} ");
        sql.push_str(&limit_clause(rng));
        Query::ordered(sql)
    } else {
        Query::multiset(sql)
    }
}

fn join_sql(rng: &mut StdRng) -> Query {
    let mut sql =
        String::from("SELECT t1.a, t1.b, t1.c, t2.d FROM t1 JOIN t2 ON t1.a = t2.a");
    push_filter(&mut sql, join_filter(rng));
    if rng.random_bool(0.5) {
        sql.push_str(" ORDER BY t1.a, t2.d ");
        sql.push_str(&limit_clause(rng));
        Query::ordered(sql)
    } else {
        Query::multiset(sql)
    }
}

fn join_filter(rng: &mut StdRng) -> Option<String> {
    if rng.random_bool(0.4) {
        return None;
    }
    Some(match rng.random_range(0..6) {
        0 => format!("t1.b < {}", rng.random_range(1..20)),
        1 => format!("t1.c = '{}'", STRINGS[rng.random_range(0..STRINGS.len())]),
        2 => format!("t1.a % {} = 0", rng.random_range(2..5)),
        3 => "t2.a IS NOT NULL".to_string(),
        4 => format!("t2.d % {} = 0", rng.random_range(2..4)),
        5 => "t1.b IS NOT NULL AND t2.a IS NOT NULL".to_string(),
        _ => unreachable!(),
    })
}

fn union_sql(rng: &mut StdRng) -> Query {
    let mut sql = String::from("SELECT * FROM (SELECT a AS k, b AS v FROM t1");
    push_filter(&mut sql, t1_filter(rng));
    sql.push_str(" UNION ALL SELECT d AS k, a AS v FROM t2");
    push_filter(&mut sql, t2_filter(rng));
    sql.push_str(") AS u");
    if rng.random_bool(0.5) {
        sql.push_str(" ORDER BY k ");
        sql.push_str(&limit_clause(rng));
        Query::ordered(sql)
    } else {
        Query::multiset(sql)
    }
}

fn subquery_sql(rng: &mut StdRng) -> String {
    let mut sql = format!(
        "SELECT {} FROM (SELECT a, b, c FROM t1",
        columns(rng, &["s.a", "s.b", "s.c"])
    );
    push_filter(&mut sql, t1_filter(rng));
    sql.push_str(" ORDER BY a ");
    sql.push_str(&limit_clause(rng));
    sql.push_str(") AS s");
    sql
}

/// `SELECT <cols> FROM t1 [WHERE <pred>] LIMIT n [OFFSET k]`, without ordering.
/// The rows are arbitrary; the count is `min(n, rows)` (see [`CountExpectation`]).
fn unordered_limit_sql(rng: &mut StdRng) -> Query {
    let mut sql = format!("SELECT {} FROM t1", columns(rng, &["a", "b", "c"]));
    let filter = t1_filter(rng);
    let source = match &filter {
        Some(filter) => {
            CountSource::Query(format!("SELECT count(*) FROM t1 WHERE {filter}"))
        }
        None => CountSource::TableT1,
    };
    push_filter(&mut sql, filter);

    let (limit, offset) = unordered_limit_offset(rng);
    sql.push_str(&limit_offset_clause(limit, offset));
    Query {
        sql,
        oracle: Oracle::Count(CountExpectation {
            limit,
            offset,
            source,
        }),
    }
}

/// `SELECT <cols> FROM t1 UNION ALL SELECT <cols> FROM t2 LIMIT n`, without
/// ordering. The `LIMIT` applies to the union of both (multi-partition) inputs.
fn unordered_union_limit_sql(rng: &mut StdRng) -> Query {
    // Both branches must project the same number of distinct columns, so take a
    // shuffled prefix of each table's column list.
    let width = rng.random_range(1..=2);
    let mut t1_available = ["a", "b"];
    let mut t2_available = ["a", "d"];
    t1_available.shuffle(rng);
    t2_available.shuffle(rng);
    let t1_columns = t1_available[..width].join(", ");
    let t2_columns = t2_available[..width].join(", ");
    let t1_filter = t1_filter(rng);
    let t2_filter = t2_filter(rng);

    let mut sql = format!("SELECT {t1_columns} FROM t1");
    push_filter(&mut sql, t1_filter.clone());
    let _ = write!(sql, " UNION ALL SELECT {t2_columns} FROM t2");
    push_filter(&mut sql, t2_filter.clone());

    let mut count_sql = format!("SELECT count(*) FROM (SELECT {t1_columns} FROM t1");
    push_filter(&mut count_sql, t1_filter);
    let _ = write!(count_sql, " UNION ALL SELECT {t2_columns} FROM t2");
    push_filter(&mut count_sql, t2_filter);
    count_sql.push_str(") AS u");

    let (limit, offset) = unordered_limit_offset(rng);
    sql.push_str(&limit_offset_clause(limit, offset));
    Query {
        sql,
        oracle: Oracle::Count(CountExpectation {
            limit,
            offset,
            source: CountSource::Query(count_sql),
        }),
    }
}

fn push_filter(sql: &mut String, filter: Option<String>) {
    if let Some(filter) = filter {
        sql.push_str(" WHERE ");
        sql.push_str(&filter);
    }
}

fn columns(rng: &mut StdRng, available: &[&'static str]) -> String {
    let mut picked: Vec<&str> = available
        .iter()
        .copied()
        .filter(|_| rng.random_bool(0.7))
        .collect();
    if picked.is_empty() {
        picked.push(available[0]);
    }
    picked.join(", ")
}

fn t1_filter(rng: &mut StdRng) -> Option<String> {
    if rng.random_bool(0.4) {
        return None;
    }
    Some(match rng.random_range(0..6) {
        0 => format!("b < {}", rng.random_range(1..20)),
        1 => format!("b >= {}", rng.random_range(0..15)),
        2 => "b IS NULL".to_string(),
        3 => "b IS NOT NULL".to_string(),
        4 => format!("c = '{}'", STRINGS[rng.random_range(0..STRINGS.len())]),
        5 => format!("a % {} = 0", rng.random_range(2..5)),
        _ => unreachable!(),
    })
}

fn t2_filter(rng: &mut StdRng) -> Option<String> {
    if rng.random_bool(0.5) {
        return None;
    }
    Some(match rng.random_range(0..3) {
        0 => "a IS NOT NULL".to_string(),
        1 => format!("a > {}", rng.random_range(0..20)),
        2 => format!("d % {} = 0", rng.random_range(2..4)),
        _ => unreachable!(),
    })
}

fn limit_clause(rng: &mut StdRng) -> String {
    let limit = [1, 2, 3, 5, 10, 50][rng.random_range(0..6)];
    if rng.random_bool(0.3) {
        format!("LIMIT {limit} OFFSET {}", rng.random_range(0..4))
    } else {
        format!("LIMIT {limit}")
    }
}

/// Limits for the count oracle. They include values above the smaller tables'
/// row counts, so the expectation also covers the clamped cases.
fn unordered_limit_offset(rng: &mut StdRng) -> (usize, usize) {
    const LIMITS: [usize; 6] = [1, 2, 3, 7, 50, 1000];
    const OFFSETS: [usize; 4] = [1, 2, 5, 500];
    let limit = LIMITS[rng.random_range(0..LIMITS.len())];
    let offset = if rng.random_bool(0.5) {
        0
    } else {
        OFFSETS[rng.random_range(0..OFFSETS.len())]
    };
    (limit, offset)
}

fn limit_offset_clause(limit: usize, offset: usize) -> String {
    if offset == 0 {
        format!(" LIMIT {limit}")
    } else {
        format!(" LIMIT {limit} OFFSET {offset}")
    }
}

/// Builds `t1(a, b, c)`. `a` is unique, `b` and `c` have nulls and repeats.
///
/// Returns the partitions and the first unused `a` value, so `t2.a` can
/// reference them.
fn random_t1(rng: &mut StdRng) -> Result<(Vec<Vec<RecordBatch>>, i32)> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, true),
        Field::new("c", DataType::Utf8, true),
    ]));
    let mut partitions = Vec::new();
    let mut next_a = 0;
    for _ in 0..rng.random_range(2..=3) {
        let rows = rng.random_range(40..=80);
        let a: Vec<i32> = (next_a..next_a + rows).collect();
        next_a += rows;
        let b: Vec<Option<i32>> = (0..rows)
            .map(|_| {
                if rng.random_bool(0.1) {
                    None
                } else {
                    Some(rng.random_range(0..20))
                }
            })
            .collect();
        let c: Vec<Option<&str>> = (0..rows)
            .map(|_| {
                if rng.random_bool(0.1) {
                    None
                } else {
                    Some(STRINGS[rng.random_range(0..STRINGS.len())])
                }
            })
            .collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(a)),
                Arc::new(Int32Array::from(b)),
                Arc::new(StringArray::from(c)),
            ],
        )?;
        partitions.push(vec![batch]);
    }
    Ok((partitions, next_a))
}

/// Builds `t2(a, d)`. `d` is unique and outside the `t1.a` range, `a`
/// references `t1.a` values and has nulls.
fn random_t2(rng: &mut StdRng, t1_id_bound: i32) -> Result<Vec<Vec<RecordBatch>>> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("d", DataType::Int32, false),
    ]));
    let mut partitions = Vec::new();
    let mut next_d = T2_D_BASE;
    for _ in 0..rng.random_range(2..=3) {
        let rows = rng.random_range(40..=80);
        let a: Vec<Option<i32>> = (0..rows)
            .map(|_| {
                if rng.random_bool(0.1) {
                    None
                } else {
                    Some(rng.random_range(0..t1_id_bound))
                }
            })
            .collect();
        let d: Vec<i32> = (next_d..next_d + rows).collect();
        next_d += rows;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(a)), Arc::new(Int32Array::from(d))],
        )?;
        partitions.push(vec![batch]);
    }
    Ok(partitions)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use datafusion_common::Result;

    use super::{Oracle, result_rows};

    fn rows(values: &[i32]) -> Result<Vec<String>> {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(values.to_vec()))],
        )?;
        result_rows(&[batch])
    }

    #[test]
    fn rule_sequence_ordered_oracle_rejects_reordered_rows() -> Result<()> {
        let mut default = rows(&[2, 1])?;
        let mut shuffled = rows(&[1, 2])?;
        assert!(!Oracle::Ordered.rows_match(&mut default, &mut shuffled));
        assert!(Oracle::Multiset.rows_match(&mut default, &mut shuffled));
        Ok(())
    }

    #[test]
    fn rule_sequence_multiset_oracle_rejects_duplicate_count_change() -> Result<()> {
        let mut default = rows(&[1, 1])?;
        let mut shuffled = rows(&[1])?;
        assert!(!Oracle::Multiset.rows_match(&mut default, &mut shuffled));
        Ok(())
    }
}
