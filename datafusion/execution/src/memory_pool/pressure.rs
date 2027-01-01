// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Types for cooperative memory pressure notifications.

use std::fmt::{self, Display, Formatter};

use datafusion_common::{DataFusionError, Result, internal_datafusion_err};
use tokio::sync::watch;

/// Globally comparable priority of a query.
///
/// Smaller values are higher priority. A typical priority is
/// `(query_start_time_ns, query_id)`, so older queries make progress first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QueryPriority {
    /// Primary ordering key. Smaller values are higher priority.
    pub order: u64,
    /// Tie breaker for queries with the same [`Self::order`].
    pub sequence: u64,
}

impl QueryPriority {
    /// Create a new query priority. Smaller `order` values are higher priority.
    pub const fn new(order: u64, sequence: u64) -> Self {
        Self { order, sequence }
    }
}

/// Identifies the query, task, or operator that owns a memory consumer.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MemoryOwner {
    /// Identifier of the query that owns the consumer.
    pub query_id: Option<String>,
    /// Globally comparable query priority.
    pub priority: Option<QueryPriority>,
    /// Identifier of the task that owns the consumer.
    pub task_id: Option<String>,
    /// Operator name that owns the consumer.
    pub operator: Option<String>,
    /// Partition of the operator that owns the consumer.
    pub partition: Option<usize>,
}

impl MemoryOwner {
    /// Create an empty owner.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the query identifier.
    pub fn with_query_id(mut self, query_id: impl Into<String>) -> Self {
        self.query_id = Some(query_id.into());
        self
    }

    /// Set the query priority.
    pub fn with_priority(mut self, priority: QueryPriority) -> Self {
        self.priority = Some(priority);
        self
    }

    /// Set the task identifier.
    pub fn with_task_id(mut self, task_id: impl Into<String>) -> Self {
        self.task_id = Some(task_id.into());
        self
    }

    /// Set the operator name.
    pub fn with_operator(mut self, operator: impl Into<String>) -> Self {
        self.operator = Some(operator.into());
        self
    }

    /// Set the operator partition.
    pub fn with_partition(mut self, partition: usize) -> Self {
        self.partition = Some(partition);
        self
    }
}

/// Broad category of a memory consumer used by the reclaim planner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ConsumerClass {
    /// Query execution operators.
    #[default]
    Execution,
    /// Writers and compaction.
    Writer,
    /// Scans and decode buffers.
    Scan,
    /// Network, sampler, and sink buffers.
    Network,
    /// Cache.
    Cache,
    /// Other consumers.
    Other,
}

impl ConsumerClass {
    /// Rank used by the reclaim planner. Lower ranks are reclaimed first.
    pub(crate) const fn reclaim_rank(self) -> u8 {
        match self {
            Self::Other => 0,
            Self::Writer => 1,
            Self::Network => 2,
            Self::Scan => 3,
            Self::Execution => 4,
            Self::Cache => 5,
        }
    }
}

/// How a consumer reacts to soft memory pressure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PressurePolicy {
    /// Soft pressure only publishes a [`ConsumerPressure`] notification.
    /// `try_grow` succeeds while the request fits within the hard limit/quota.
    #[default]
    NotifyOnly,
    /// Opt-in for audited consumers: under soft pressure, `try_grow` may return
    /// one spill request per pressure epoch so the consumer can reuse its
    /// existing spill-and-retry path.
    SpillOnTryGrow,
}

/// Global pressure level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PressureLevel {
    /// No pressure.
    #[default]
    Normal,
    /// Soft pressure: reclaimable consumers should spill.
    High,
    /// The pool is above its hard limit (possible only through infallible growth).
    Critical,
}

/// Global pressure snapshot for admission, monitoring, and management.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PressureSnapshot {
    /// Current pressure level.
    pub level: PressureLevel,
    /// Monotonic pressure epoch. Incremented when pressure starts.
    pub epoch: u64,
    /// Currently reserved bytes.
    pub used: usize,
    /// Soft pressure watermark.
    pub soft_limit: usize,
    /// Hard memory limit.
    pub hard_limit: usize,
    /// Bytes that should be reclaimed to return to the low watermark.
    pub target_reclaim_bytes: usize,
}

impl Default for PressureSnapshot {
    fn default() -> Self {
        Self {
            level: PressureLevel::Normal,
            epoch: 0,
            used: 0,
            soft_limit: 0,
            hard_limit: 0,
            target_reclaim_bytes: 0,
        }
    }
}

/// Directed pressure view for one consumer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConsumerPressure {
    /// Current global pressure level.
    pub level: PressureLevel,
    /// Current pressure epoch.
    pub epoch: u64,
    /// Outstanding bytes this consumer should release. Zero means the consumer
    /// is not currently selected by the reclaim planner.
    pub spill_target_bytes: usize,
    /// Incremented whenever the planner assigns or updates a spill target.
    pub request_id: u64,
    /// Hard limit of the pool.
    pub hard_limit: usize,
}

/// Subscription to the directed pressure of one [`MemoryConsumer`].
///
/// [`MemoryConsumer`]: super::MemoryConsumer
#[derive(Debug)]
pub struct PressureSubscription {
    consumer_id: usize,
    rx: watch::Receiver<ConsumerPressure>,
}

impl PressureSubscription {
    pub(crate) fn new(consumer_id: usize, rx: watch::Receiver<ConsumerPressure>) -> Self {
        Self { consumer_id, rx }
    }

    /// Return the consumer id this subscription belongs to.
    pub fn consumer_id(&self) -> usize {
        self.consumer_id
    }

    /// Return the latest pressure snapshot without marking it as seen.
    pub fn snapshot(&self) -> ConsumerPressure {
        self.rx.borrow().clone()
    }

    /// Wait until the directed pressure changes.
    ///
    /// This method is cancel safe and can be used in `tokio::select!`.
    pub async fn changed(&mut self) -> Result<()> {
        self.rx.changed().await.map_err(|_| {
            internal_datafusion_err!(
                "Memory pressure channel closed for consumer {}",
                self.consumer_id
            )
        })
    }
}

/// Typed memory pressure error.
///
/// It is converted to [`DataFusionError::ResourcesExhausted`] to preserve the
/// existing contract for operators that handle any allocation error by
/// spilling or failing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryPressureError {
    /// Soft pressure asked an opt-in consumer to spill.
    SpillRequested {
        /// Current pressure epoch.
        epoch: u64,
        /// Outstanding bytes to release.
        target_bytes: usize,
    },
    /// The request exceeds the owner's explicit quota.
    QuotaExceeded {
        /// Requested additional bytes.
        requested: usize,
        /// Quota of the owner.
        limit: usize,
    },
    /// The request exceeds the pool's hard limit.
    HardLimitExceeded {
        /// Requested additional bytes.
        requested: usize,
        /// Hard limit of the pool.
        hard_limit: usize,
    },
    /// The owner has been cancelled.
    Cancelled,
}

impl Display for MemoryPressureError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::SpillRequested {
                epoch,
                target_bytes,
            } => write!(
                f,
                "memory pressure epoch {epoch} requested spilling {target_bytes} bytes"
            ),
            Self::QuotaExceeded { requested, limit } => write!(
                f,
                "requested {requested} bytes exceeds owner memory quota {limit}"
            ),
            Self::HardLimitExceeded {
                requested,
                hard_limit,
            } => write!(
                f,
                "requested {requested} bytes exceeds memory hard limit {hard_limit}"
            ),
            Self::Cancelled => write!(f, "memory owner was cancelled"),
        }
    }
}

impl std::error::Error for MemoryPressureError {}

impl From<MemoryPressureError> for DataFusionError {
    fn from(error: MemoryPressureError) -> Self {
        DataFusionError::ResourcesExhausted(error.to_string())
    }
}
