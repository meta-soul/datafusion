// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Local memory profile for spill pressure and accounting drift.
//!
//! Run with:
//! `cargo run -p datafusion-examples --example memory_profile --release`
//!
//! Each scenario runs in a fresh child process so process peak RSS is not
//! contaminated by earlier scenarios.

use std::alloc::{GlobalAlloc, Layout, System};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use datafusion::common::Result;
use datafusion::execution::memory_pool::{
    FairSpillPool, GreedyMemoryPool, MemoryPool, PeakRecordingPool,
    PressureAwareMemoryPool, UnboundedMemoryPool,
};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_plan::{ExecutionPlan, displayable};
use datafusion::prelude::{SessionConfig, SessionContext};
use futures::StreamExt;

struct CountingAllocator;

static CURRENT_ALLOC: AtomicUsize = AtomicUsize::new(0);
static PEAK_ALLOC: AtomicUsize = AtomicUsize::new(0);

fn record_alloc(size: usize) {
    let current = CURRENT_ALLOC.fetch_add(size, Ordering::Relaxed) + size;
    PEAK_ALLOC.fetch_max(current, Ordering::Relaxed);
}

fn record_dealloc(size: usize) {
    CURRENT_ALLOC.fetch_sub(size, Ordering::Relaxed);
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        record_dealloc(layout.size());
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            if new_size >= layout.size() {
                record_alloc(new_size - layout.size());
            } else {
                record_dealloc(layout.size() - new_size);
            }
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn status_kb(key: &str) -> usize {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    status
        .lines()
        .find_map(|line| {
            line.strip_prefix(key).and_then(|rest| {
                rest.split_whitespace()
                    .next()
                    .and_then(|value| value.parse::<usize>().ok())
            })
        })
        .unwrap_or(0)
}

fn rss_bytes() -> usize {
    status_kb("VmRSS:") * 1024
}

fn hwm_bytes() -> usize {
    status_kb("VmHWM:") * 1024
}

fn sum_spill_count(plan: &dyn ExecutionPlan) -> usize {
    let own = plan
        .metrics()
        .and_then(|metrics| metrics.spill_count())
        .unwrap_or(0);
    own + plan
        .children()
        .into_iter()
        .map(|child| sum_spill_count(child.as_ref()))
        .sum::<usize>()
}

fn sum_spilled_bytes(plan: &dyn ExecutionPlan) -> usize {
    let own = plan
        .metrics()
        .and_then(|metrics| metrics.spilled_bytes())
        .unwrap_or(0);
    own + plan
        .children()
        .into_iter()
        .map(|child| sum_spilled_bytes(child.as_ref()))
        .sum::<usize>()
}

fn sum_spilled_rows(plan: &dyn ExecutionPlan) -> usize {
    let own = plan
        .metrics()
        .and_then(|metrics| metrics.spilled_rows())
        .unwrap_or(0);
    own + plan
        .children()
        .into_iter()
        .map(|child| sum_spilled_rows(child.as_ref()))
        .sum::<usize>()
}

#[derive(Clone, Copy)]
enum PoolSpec {
    Unbounded,
    Fair(usize),
    Pressure(usize),
    Greedy(usize),
}

struct Scenario {
    sql: &'static str,
    pool: PoolSpec,
    partitions: usize,
    batch_size: usize,
}

fn scenario(name: &str) -> Option<Scenario> {
    let scenario = match name {
        "sort_fair_80m" => Scenario {
            sql: "SELECT c1 FROM generate_series(1, 10000000) AS t(c1) ORDER BY c1 DESC",
            pool: PoolSpec::Fair(80_000_000),
            partitions: 1,
            batch_size: 8192,
        },
        "sort_pressure_80m" => Scenario {
            sql: "SELECT c1 FROM generate_series(1, 10000000) AS t(c1) ORDER BY c1 DESC",
            pool: PoolSpec::Pressure(80_000_000),
            partitions: 1,
            batch_size: 8192,
        },
        "sort_greedy_80m" => Scenario {
            sql: "SELECT c1 FROM generate_series(1, 10000000) AS t(c1) ORDER BY c1 DESC",
            pool: PoolSpec::Greedy(80_000_000),
            partitions: 1,
            batch_size: 8192,
        },
        "sort_unbounded_5m" => Scenario {
            sql: "SELECT c1 FROM generate_series(1, 5000000) AS t(c1) ORDER BY c1 DESC",
            pool: PoolSpec::Unbounded,
            partitions: 1,
            batch_size: 8192,
        },
        "aggregate_unbounded_5m" => Scenario {
            sql: "SELECT c1 % 1000000 AS k, count(*) AS cnt FROM generate_series(1, 5000000) AS t(c1) GROUP BY k",
            pool: PoolSpec::Unbounded,
            partitions: 1,
            batch_size: 8192,
        },
        "window_unbounded_5m" => Scenario {
            sql: "SELECT c1, sum(c1) OVER () AS total FROM generate_series(1, 5000000) AS t(c1)",
            pool: PoolSpec::Unbounded,
            partitions: 1,
            batch_size: 8192,
        },
        "window_pressure_80m" => Scenario {
            sql: "SELECT c1, sum(c1) OVER () AS total FROM generate_series(1, 5000000) AS t(c1)",
            pool: PoolSpec::Pressure(80_000_000),
            partitions: 1,
            batch_size: 8192,
        },
        "cross_join_unbounded_5m" => Scenario {
            sql: "SELECT count(*), sum(a.c1 + b.c1) FROM generate_series(1, 5000000) AS a(c1) CROSS JOIN generate_series(1, 1) AS b(c1)",
            pool: PoolSpec::Unbounded,
            partitions: 1,
            batch_size: 8192,
        },
        "topk_unbounded_5m" => Scenario {
            sql: "SELECT c1 FROM generate_series(1, 5000000) AS t(c1) ORDER BY c1 DESC LIMIT 100",
            pool: PoolSpec::Unbounded,
            partitions: 1,
            batch_size: 8192,
        },

        _ => return None,
    };
    Some(scenario)
}

struct ProfileResult {
    name: String,
    plan: String,
    rows: usize,
    elapsed_ms: f64,
    pool_peak: usize,
    alloc_peak_delta: usize,
    alloc_after_delta: isize,
    rss_before: usize,
    rss_after: usize,
    hwm_before: usize,
    hwm_after: usize,
    spill_count: usize,
    spilled_rows: usize,
    spilled_bytes: usize,
}

async fn execute_scenario(name: &str) -> Result<ProfileResult> {
    let scenario = scenario(name).expect("known scenario");
    let (recorder, runtime) = match scenario.pool {
        PoolSpec::Unbounded => {
            let recorder = Arc::new(PeakRecordingPool::new(Arc::new(
                UnboundedMemoryPool::default(),
            )));
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::clone(&recorder) as Arc<dyn MemoryPool>)
                .build_arc()?;
            (recorder, runtime)
        }
        PoolSpec::Fair(limit) => {
            let recorder =
                Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(limit))));
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::clone(&recorder) as Arc<dyn MemoryPool>)
                .build_arc()?;
            (recorder, runtime)
        }
        PoolSpec::Pressure(limit) => {
            let recorder = Arc::new(PeakRecordingPool::new(Arc::new(
                PressureAwareMemoryPool::new(limit),
            )));
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::clone(&recorder) as Arc<dyn MemoryPool>)
                .build_arc()?;
            (recorder, runtime)
        }
        PoolSpec::Greedy(limit) => {
            let recorder = Arc::new(PeakRecordingPool::new(Arc::new(
                GreedyMemoryPool::new(limit),
            )));
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::clone(&recorder) as Arc<dyn MemoryPool>)
                .build_arc()?;
            (recorder, runtime)
        }
    };
    let config = SessionConfig::new()
        .with_target_partitions(scenario.partitions)
        .with_batch_size(scenario.batch_size);
    let ctx = SessionContext::new_with_config_rt(config, runtime);
    let df = ctx.sql(scenario.sql).await?;
    let plan = df.create_physical_plan().await?;
    let plan_text = displayable(plan.as_ref()).indent(true).to_string();
    let task_ctx = ctx.task_ctx();

    let rss_before = rss_bytes();
    let hwm_before = hwm_bytes();
    let alloc_before = CURRENT_ALLOC.load(Ordering::Relaxed);
    PEAK_ALLOC.store(alloc_before, Ordering::Relaxed);
    let start = Instant::now();

    let partition_count = plan.properties().output_partitioning().partition_count();
    let mut streams = Vec::with_capacity(partition_count);
    for partition in 0..partition_count {
        streams.push(plan.execute(partition, Arc::clone(&task_ctx))?);
    }
    let rows =
        futures::future::try_join_all(streams.into_iter().map(|mut stream| async move {
            let mut rows = 0usize;
            while let Some(batch) = stream.next().await {
                rows += batch?.num_rows();
            }
            Ok::<_, datafusion::common::DataFusionError>(rows)
        }))
        .await?
        .into_iter()
        .sum::<usize>();

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let alloc_peak = PEAK_ALLOC.load(Ordering::Relaxed);
    let alloc_after = CURRENT_ALLOC.load(Ordering::Relaxed);
    let rss_after = rss_bytes();
    let hwm_after = hwm_bytes();
    let pool_peak = recorder.peak_reserved();
    let spill_count = sum_spill_count(plan.as_ref());
    let spilled_rows = sum_spilled_rows(plan.as_ref());
    let spilled_bytes = sum_spilled_bytes(plan.as_ref());

    Ok(ProfileResult {
        name: name.to_string(),
        plan: plan_text,
        rows,
        elapsed_ms,
        pool_peak,
        alloc_peak_delta: alloc_peak.saturating_sub(alloc_before),
        alloc_after_delta: alloc_after as isize - alloc_before as isize,
        rss_before,
        rss_after,
        hwm_before,
        hwm_after,
        spill_count,
        spilled_rows,
        spilled_bytes,
    })
}

fn print_result(result: &ProfileResult) {
    let mb = |bytes: usize| bytes as f64 / (1024.0 * 1024.0);
    println!("=== {} ===", result.name);
    println!("plan:");
    for line in result.plan.lines() {
        println!("  {line}");
    }
    println!("rows={}", result.rows);
    println!("elapsed_ms={:.1}", result.elapsed_ms);
    println!(
        "pool_peak={:.2} MiB ({})",
        mb(result.pool_peak),
        result.pool_peak
    );
    println!(
        "alloc_peak_delta={:.2} MiB ({})",
        mb(result.alloc_peak_delta),
        result.alloc_peak_delta
    );
    println!(
        "alloc_after_delta={:.2} MiB ({})",
        result.alloc_after_delta as f64 / (1024.0 * 1024.0),
        result.alloc_after_delta
    );
    println!(
        "rss_before={:.2} MiB rss_after={:.2} MiB rss_delta={:.2} MiB",
        mb(result.rss_before),
        mb(result.rss_after),
        (result.rss_after as isize - result.rss_before as isize) as f64
            / (1024.0 * 1024.0)
    );
    println!(
        "hwm_before={:.2} MiB hwm_after={:.2} MiB hwm_delta={:.2} MiB",
        mb(result.hwm_before),
        mb(result.hwm_after),
        (result.hwm_after as isize - result.hwm_before as isize) as f64
            / (1024.0 * 1024.0)
    );
    println!("spill_count={}", result.spill_count);
    println!("spilled_rows={}", result.spilled_rows);
    println!("spilled_bytes={}", result.spilled_bytes);
    println!();
}

const SCENARIOS: &[&str] = &[
    "sort_fair_80m",
    "sort_pressure_80m",
    "sort_greedy_80m",
    "sort_unbounded_5m",
    "aggregate_unbounded_5m",
    "window_unbounded_5m",
    "window_pressure_80m",
    "cross_join_unbounded_5m",
    "topk_unbounded_5m",
];

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--child") {
        let name = args.get(2).ok_or("missing scenario name")?;
        let result = tokio::runtime::Runtime::new()?.block_on(execute_scenario(name))?;
        print_result(&result);
        return Ok(());
    }

    let exe = std::env::current_exe()?;
    for scenario in SCENARIOS {
        let output = Command::new(&exe).arg("--child").arg(scenario).output()?;
        print!("{}", String::from_utf8_lossy(&output.stdout));
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !stderr.is_empty() {
            eprint!("{stderr}");
        }
        if !output.status.success() {
            return Err(std::io::Error::other(format!(
                "scenario {scenario} failed with status {}",
                output.status
            ))
            .into());
        }
    }
    Ok(())
}
