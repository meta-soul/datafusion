// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Public query regressions for cooperative memory pressure.

use std::sync::Arc;

use arrow::array::{Array, Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion::datasource::MemTable;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion_execution::memory_pool::{MemoryPool, PressureAwareMemoryPool};
use datafusion_execution::runtime_env::RuntimeEnvBuilder;
use datafusion_physical_plan::collect;

use crate::helper::plan_metrics::plan_spill_count;

fn table(rows: usize) -> Arc<MemTable> {
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
    let batch_size = 8192;
    let batches = (0..rows)
        .step_by(batch_size)
        .map(|start| {
            let end = (start + batch_size).min(rows);
            let values = Int64Array::from_iter_values(start as i64..end as i64);
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(values)]).unwrap()
        })
        .collect::<Vec<_>>();
    Arc::new(MemTable::try_new(schema, vec![batches]).unwrap())
}

async fn run_query(
    sql: &str,
    rows: usize,
    pool: Arc<dyn MemoryPool>,
    disk_enabled: bool,
) -> datafusion_common::Result<(usize, u64, usize)> {
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool)
        .with_disk_manager_builder(DiskManagerBuilder::default().with_mode(
            if disk_enabled {
                DiskManagerMode::OsTmpDirectory
            } else {
                DiskManagerMode::Disabled
            },
        ))
        .build_arc()?;
    let config = SessionConfig::new()
        .with_target_partitions(2)
        .with_sort_spill_reservation_bytes(1024 * 1024);
    let ctx = SessionContext::new_with_config_rt(config, runtime);
    ctx.register_table("t", table(rows))?;
    let df = ctx.sql(sql).await?;
    let plan = df.create_physical_plan().await?;
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
    let mut count = 0usize;
    let mut checksum = 0u64;
    for batch in &batches {
        count += batch.num_rows();
        for col in batch.columns() {
            let array = col.as_any().downcast_ref::<Int64Array>().unwrap();
            for value in array.values() {
                checksum = checksum.wrapping_mul(31).wrapping_add(*value as u64);
            }
        }
    }
    let spill_count = plan_spill_count(plan.as_ref());
    Ok((count, checksum, spill_count))
}

#[tokio::test]
async fn pressure_aware_sort_query_matches_unbounded_and_spills() {
    let rows = 1_000_000;
    let sql = "SELECT v FROM t ORDER BY v DESC";
    let unbounded = run_query(
        sql,
        rows,
        Arc::new(datafusion_execution::memory_pool::UnboundedMemoryPool::default()),
        true,
    )
    .await
    .unwrap();
    assert_eq!(unbounded.2, 0, "unbounded query must not spill");

    let pool = Arc::new(PressureAwareMemoryPool::new(8 * 1024 * 1024));
    let pressured = run_query(sql, rows, pool, true).await.unwrap();
    assert_eq!(pressured.0, unbounded.0);
    assert_eq!(pressured.1, unbounded.1);
    assert!(
        pressured.2 > 0,
        "soft pressure should trigger spilling before the hard limit"
    );
}

#[tokio::test]
async fn soft_pressure_does_not_spill_when_temp_files_are_disabled() {
    let rows = 50_000;
    for sql in [
        "SELECT v FROM t ORDER BY v DESC",
        "SELECT v, count(*) AS c FROM t GROUP BY v ORDER BY v",
    ] {
        let unbounded = run_query(
            sql,
            rows,
            Arc::new(datafusion_execution::memory_pool::UnboundedMemoryPool::default()),
            true,
        )
        .await
        .unwrap();
        let pool = Arc::new(PressureAwareMemoryPool::with_watermarks(
            8 * 1024 * 1024,
            1,
            0,
        ));
        let pressured = run_query(sql, rows, pool, false).await.unwrap();
        assert_eq!(pressured.0, unbounded.0, "{sql}");
        assert_eq!(pressured.1, unbounded.1, "{sql}");
        assert_eq!(
            pressured.2, 0,
            "{sql}: no spill files when temp files are disabled"
        );
    }
}
