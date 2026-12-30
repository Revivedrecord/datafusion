// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`ReplaceSortLimit1`] rewrites `ORDER BY <expr> LIMIT 1` into `MIN`/`MAX`
//! when the two plans are semantically equivalent.

use std::sync::Arc;

use crate::PhysicalOptimizerRule;
use datafusion_common::Result;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_expr::Operator;
use datafusion_functions_aggregate::count::count_udaf;
use datafusion_functions_aggregate::min_max::{max_udaf, min_udaf};
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::aggregate::AggregateExprBuilder;
use datafusion_physical_expr::expressions::{BinaryExpr, Column, col, is_not_null, lit};
use datafusion_physical_expr_common::physical_expr::is_volatile;
use datafusion_physical_plan::aggregates::{
    AggregateExec, AggregateMode, PhysicalGroupBy,
};
use datafusion_physical_plan::filter::FilterExec;
use datafusion_physical_plan::projection::{ProjectionExec, ProjectionExpr};
use datafusion_physical_plan::sorts::sort::SortExec;
use datafusion_physical_plan::{ExecutionPlan, ExecutionPlanProperties};

/// Column alias for the extra `COUNT(1)` used to preserve 0-row output on
/// empty nullable input. Must not collide with the original sort column name.
const ROW_COUNT_COL: &str = "__df_order_by_limit_1_count";

/// Rewrites a global `SortExec` with `fetch = 1` into a scalar `MIN`/`MAX`
/// aggregate when that rewrite is equivalent to taking the first sorted row.
///
/// ```text
/// Before:                                    After (non-nullable sort key):
///
/// SortExec: TopK(fetch=1), expr=[x DESC]     FilterExec: x IS NOT NULL
///   input                                      AggregateExec: aggr=[max(x)]
///                                                input
/// ```
///
/// Ungrouped `MIN`/`MAX` return one `NULL` row on empty input, while
/// `ORDER BY ... LIMIT 1` returns zero rows. The filter restores that
/// empty-input behavior. When `x` is nullable, `COUNT(1) > 0` is used
/// instead of `IS NOT NULL` so an all-NULL table still yields one `NULL`
/// row.
///
/// The rule is a physical optimizer rule so that an input which already
/// satisfies the requested order (for example `generate_series`) keeps a
/// cheap `LIMIT 1` instead of a full aggregate. It runs after
/// [`OutputRequirements`] add-mode and before [`AggregateStatistics`] so
/// parquet min/max statistics can still answer the rewritten aggregate.
///
/// [`OutputRequirements`]: crate::output_requirements::OutputRequirements
/// [`AggregateStatistics`]: crate::aggregate_statistics::AggregateStatistics
#[derive(Debug, Default)]
pub struct ReplaceSortLimit1 {}

impl ReplaceSortLimit1 {
    /// Create a new [`ReplaceSortLimit1`]
    pub fn new() -> Self {
        Self {}
    }
}

impl PhysicalOptimizerRule for ReplaceSortLimit1 {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|plan| {
            let Some(sort) = plan.downcast_ref::<SortExec>() else {
                return Ok(Transformed::no(plan));
            };
            match try_rewrite(sort)? {
                Some(rewritten) => Ok(Transformed::yes(rewritten)),
                None => Ok(Transformed::no(plan)),
            }
        })
        .data()
    }

    fn name(&self) -> &str {
        "replace_sort_limit_1"
    }

    /// `MIN`/`MAX` output is nullable even when the sort column is not, because
    /// an empty group produces `NULL`. The empty-input filter removes that row
    /// at runtime but does not tighten Arrow nullability.
    fn schema_check(&self) -> bool {
        false
    }
}

fn try_rewrite(sort: &SortExec) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    // Per-partition TopK is not equivalent to a global MIN/MAX.
    if sort.preserve_partitioning() {
        return Ok(None);
    }
    if sort.fetch() != Some(1) {
        return Ok(None);
    }
    if sort.expr().len() != 1 {
        return Ok(None);
    }

    let input = sort.input();
    let input_schema = input.schema();
    if input_schema.fields().len() != 1 {
        return Ok(None);
    }

    let sort_expr = sort.expr().first();
    if is_volatile(&sort_expr.expr) {
        return Ok(None);
    }
    let Some(column) = sort_expr.expr.downcast_ref::<Column>() else {
        return Ok(None);
    };
    if column.index() != 0 {
        return Ok(None);
    }

    match input
        .equivalence_properties()
        .ordering_satisfy(sort.expr().iter().cloned())
    {
        Ok(true) => return Ok(None),
        Ok(false) => {}
        Err(_) => return Ok(None),
    }

    let field = input_schema.field(0);
    if sort_expr.options.nulls_first && field.is_nullable() {
        return Ok(None);
    }

    let fun = if sort_expr.options.descending {
        max_udaf()
    } else {
        min_udaf()
    };
    let data_type = sort_expr.expr.data_type(input_schema.as_ref())?;
    if fun.coerce_types(&[data_type]).is_err() {
        return Ok(None);
    }

    let value_alias = field.name().to_string();
    let Ok(minmax) = AggregateExprBuilder::new(fun, vec![Arc::clone(&sort_expr.expr)])
        .schema(Arc::clone(&input_schema))
        .alias(value_alias.clone())
        .build()
    else {
        return Ok(None);
    };
    if minmax.create_accumulator().is_err() {
        return Ok(None);
    }

    let include_count = field.is_nullable();
    let count_alias = if value_alias == ROW_COUNT_COL {
        "__df_order_by_limit_1_rows"
    } else {
        ROW_COUNT_COL
    };

    let mut aggregates = vec![Arc::new(minmax)];
    let mut filters = vec![None];
    if include_count {
        let Ok(count) = AggregateExprBuilder::new(count_udaf(), vec![lit(1i64)])
            .schema(Arc::clone(&input_schema))
            .alias(count_alias)
            .build()
        else {
            return Ok(None);
        };
        aggregates.push(Arc::new(count));
        filters.push(None);
    }

    let group_by = PhysicalGroupBy::new(vec![], vec![], vec![], false);
    let partial = Arc::new(AggregateExec::try_new(
        AggregateMode::Partial,
        group_by,
        aggregates,
        filters.clone(),
        Arc::clone(input),
        Arc::clone(&input_schema),
    )?);
    let final_agg = Arc::new(AggregateExec::try_new(
        AggregateMode::Final,
        partial.group_expr().as_final(),
        partial.aggr_expr().to_vec(),
        filters,
        Arc::clone(&partial) as _,
        input_schema,
    )?);

    let agg_schema = final_agg.schema();
    let predicate: Arc<dyn PhysicalExpr> = if include_count {
        Arc::new(BinaryExpr::new(
            col(count_alias, &agg_schema)?,
            Operator::Gt,
            lit(0i64),
        ))
    } else {
        is_not_null(col(&value_alias, &agg_schema)?)?
    };
    let filtered = Arc::new(FilterExec::try_new(predicate, final_agg)?);
    if include_count {
        Ok(Some(Arc::new(ProjectionExec::try_new(
            [ProjectionExpr {
                expr: col(&value_alias, &filtered.schema())?,
                alias: value_alias,
            }],
            filtered,
        )?) as _))
    } else {
        Ok(Some(filtered))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::compute::SortOptions;
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_physical_expr::expressions::col;
    use datafusion_physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
    use datafusion_physical_plan::displayable;
    use datafusion_physical_plan::empty::EmptyExec;
    use insta::assert_snapshot;

    fn schema(nullable: bool) -> Schema {
        Schema::new(vec![Field::new("x", DataType::Int32, nullable)])
    }

    fn two_col_schema() -> Schema {
        Schema::new(vec![
            Field::new("x", DataType::Int32, false),
            Field::new("y", DataType::Int32, false),
        ])
    }

    fn sort_plan(
        schema: Schema,
        descending: bool,
        nulls_first: bool,
        fetch: Option<usize>,
    ) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(schema);
        let input = Arc::new(EmptyExec::new(Arc::clone(&schema)));
        let expr = PhysicalSortExpr::new(
            col("x", &schema).unwrap(),
            SortOptions::new(descending, nulls_first),
        );
        let ordering = LexOrdering::new([expr]).unwrap();
        Arc::new(SortExec::new(ordering, input).with_fetch(fetch))
    }

    fn optimize(plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        ReplaceSortLimit1::new()
            .optimize(plan, &ConfigOptions::new())
            .unwrap()
    }

    fn plan_str(plan: &dyn ExecutionPlan) -> String {
        displayable(plan).indent(true).to_string()
    }

    #[test]
    fn desc_non_nullable_rewrites_to_max() {
        let plan = sort_plan(schema(false), true, false, Some(1));
        assert_snapshot!(plan_str(optimize(plan).as_ref()), @r"
        FilterExec: x@0 IS NOT NULL
          AggregateExec: mode=Final, gby=[], aggr=[x]
            AggregateExec: mode=Partial, gby=[], aggr=[x]
              EmptyExec
        ");
    }

    #[test]
    fn asc_non_nullable_rewrites_to_min() {
        let plan = sort_plan(schema(false), false, false, Some(1));
        assert_snapshot!(plan_str(optimize(plan).as_ref()), @r"
        FilterExec: x@0 IS NOT NULL
          AggregateExec: mode=Final, gby=[], aggr=[x]
            AggregateExec: mode=Partial, gby=[], aggr=[x]
              EmptyExec
        ");
    }

    #[test]
    fn desc_nulls_first_non_nullable_rewrites() {
        let plan = sort_plan(schema(false), true, true, Some(1));
        assert_snapshot!(plan_str(optimize(plan).as_ref()), @r"
        FilterExec: x@0 IS NOT NULL
          AggregateExec: mode=Final, gby=[], aggr=[x]
            AggregateExec: mode=Partial, gby=[], aggr=[x]
              EmptyExec
        ");
    }

    #[test]
    fn nullable_nulls_last_uses_count_filter() {
        let plan = sort_plan(schema(true), true, false, Some(1));
        assert_snapshot!(plan_str(optimize(plan).as_ref()), @r"
        ProjectionExec: expr=[x@0 as x]
          FilterExec: __df_order_by_limit_1_count@1 > 0
            AggregateExec: mode=Final, gby=[], aggr=[x, __df_order_by_limit_1_count]
              AggregateExec: mode=Partial, gby=[], aggr=[x, __df_order_by_limit_1_count]
                EmptyExec
        ");
    }

    #[test]
    fn nullable_nulls_first_is_not_rewritten() {
        let plan = sort_plan(schema(true), true, true, Some(1));
        assert_snapshot!(plan_str(optimize(Arc::clone(&plan)).as_ref()), @r"
        SortExec: TopK(fetch=1), expr=[x@0 DESC], preserve_partitioning=[false]
          EmptyExec
        ");
        assert_eq!(plan_str(plan.as_ref()), plan_str(optimize(plan).as_ref()));
    }

    #[test]
    fn fetch_greater_than_one_is_not_rewritten() {
        let plan = sort_plan(schema(false), true, false, Some(2));
        assert!(optimize(plan).as_ref().downcast_ref::<SortExec>().is_some());
    }

    #[test]
    fn unbounded_sort_is_not_rewritten() {
        let plan = sort_plan(schema(false), true, false, None);
        assert!(optimize(plan).as_ref().downcast_ref::<SortExec>().is_some());
    }

    #[test]
    fn extra_projected_column_is_not_rewritten() {
        let schema = Arc::new(two_col_schema());
        let input = Arc::new(EmptyExec::new(Arc::clone(&schema)));
        let expr = PhysicalSortExpr::new(
            col("x", &schema).unwrap(),
            SortOptions::new(true, false),
        );
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            SortExec::new(LexOrdering::new([expr]).unwrap(), input).with_fetch(Some(1)),
        );
        assert!(optimize(plan).as_ref().downcast_ref::<SortExec>().is_some());
    }

    #[test]
    fn multiple_sort_keys_are_not_rewritten() {
        let schema = Arc::new(two_col_schema());
        let input = Arc::new(EmptyExec::new(Arc::clone(&schema)));
        let ordering = LexOrdering::new([
            PhysicalSortExpr::new(
                col("x", &schema).unwrap(),
                SortOptions::new(true, false),
            ),
            PhysicalSortExpr::new(
                col("y", &schema).unwrap(),
                SortOptions::new(false, false),
            ),
        ])
        .unwrap();
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new(ordering, input).with_fetch(Some(1)));
        assert!(optimize(plan).as_ref().downcast_ref::<SortExec>().is_some());
    }

    #[test]
    fn already_ordered_input_is_not_rewritten() {
        let schema = Arc::new(schema(false));
        let empty = Arc::new(EmptyExec::new(Arc::clone(&schema)));
        let ordering = LexOrdering::new([PhysicalSortExpr::new(
            col("x", &schema).unwrap(),
            SortOptions::new(false, false),
        )])
        .unwrap();
        let inner: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new(ordering.clone(), empty));
        let outer: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new(ordering, inner).with_fetch(Some(1)));
        let optimized = optimize(outer);
        assert!(
            optimized.as_ref().downcast_ref::<SortExec>().is_some(),
            "{}",
            plan_str(optimized.as_ref())
        );
    }

    #[test]
    fn preserve_partitioning_is_not_rewritten() {
        let schema = Arc::new(schema(false));
        let input = Arc::new(EmptyExec::new(Arc::clone(&schema)));
        let expr = PhysicalSortExpr::new(
            col("x", &schema).unwrap(),
            SortOptions::new(true, false),
        );
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            SortExec::new(LexOrdering::new([expr]).unwrap(), input)
                .with_fetch(Some(1))
                .with_preserve_partitioning(true),
        );
        assert!(optimize(plan).as_ref().downcast_ref::<SortExec>().is_some());
    }

    #[test]
    fn asc_nullable_nulls_last_rewrites_to_min() {
        let plan = sort_plan(schema(true), false, false, Some(1));
        assert_snapshot!(plan_str(optimize(plan).as_ref()), @r"
        ProjectionExec: expr=[x@0 as x]
          FilterExec: __df_order_by_limit_1_count@1 > 0
            AggregateExec: mode=Final, gby=[], aggr=[x, __df_order_by_limit_1_count]
              AggregateExec: mode=Partial, gby=[], aggr=[x, __df_order_by_limit_1_count]
                EmptyExec
        ");
    }
}
