// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Task-level wrapper that injects memory owner metadata into consumers.

use std::fmt::{self, Display, Formatter};
use std::sync::Arc;

use datafusion_common::Result;
use futures::future::BoxFuture;

use super::{
    ConsumerClass, MemoryConsumer, MemoryLimit, MemoryOwner, MemoryPool,
    MemoryReservation, PressureSnapshot, PressureSubscription,
};

/// Wraps a [`MemoryPool`] and injects task/query owner metadata into consumers
/// registered through it.
///
/// Consumer-specific owner fields and explicitly set classes are preserved.
/// Missing owner fields are filled from the task owner, and consumers without
/// an explicit class use the task's default class.
#[derive(Debug)]
pub struct TaskMemoryPool {
    inner: Arc<dyn MemoryPool>,
    owner: MemoryOwner,
    class: ConsumerClass,
}

impl TaskMemoryPool {
    /// Wrap `inner` with task owner metadata and a default consumer class.
    pub fn new(
        inner: Arc<dyn MemoryPool>,
        owner: MemoryOwner,
        class: ConsumerClass,
    ) -> Self {
        Self {
            inner,
            owner,
            class,
        }
    }

    /// Return the task owner metadata injected by this wrapper.
    pub fn owner(&self) -> &MemoryOwner {
        &self.owner
    }

    /// Return the default consumer class injected by this wrapper.
    pub fn class(&self) -> ConsumerClass {
        self.class
    }

    fn translated(&self, consumer: &MemoryConsumer) -> MemoryConsumer {
        let mut owner = consumer.owner().clone();
        if owner.query_id.is_none() {
            owner.query_id.clone_from(&self.owner.query_id);
        }
        if owner.priority.is_none() {
            owner.priority = self.owner.priority;
        }
        if owner.task_id.is_none() {
            owner.task_id.clone_from(&self.owner.task_id);
        }
        if owner.operator.is_none() {
            owner.operator.clone_from(&self.owner.operator);
        }
        if owner.partition.is_none() {
            owner.partition = self.owner.partition;
        }
        let class = if consumer.class_explicit {
            consumer.class()
        } else {
            self.class
        };
        consumer.with_injected_metadata(owner, class)
    }
}

impl Display for TaskMemoryPool {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.inner, f)
    }
}

impl MemoryPool for TaskMemoryPool {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn register(&self, consumer: &MemoryConsumer) {
        let translated = self.translated(consumer);
        self.inner.register(&translated);
    }

    fn unregister(&self, consumer: &MemoryConsumer) {
        self.inner.unregister(consumer);
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.inner.grow(reservation, additional);
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.inner.shrink(reservation, shrink);
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
        self.inner.try_grow(reservation, additional)
    }

    fn reserved(&self) -> usize {
        self.inner.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        self.inner.memory_limit()
    }

    fn pressure_snapshot(&self) -> Option<PressureSnapshot> {
        self.inner.pressure_snapshot()
    }

    fn subscribe_pressure_for(
        &self,
        consumer: &MemoryConsumer,
    ) -> Option<PressureSubscription> {
        self.inner.subscribe_pressure_for(consumer)
    }

    fn set_owner_quota(&self, owner: &MemoryOwner, quota: Option<usize>) -> Result<()> {
        self.inner.set_owner_quota(owner, quota)
    }

    fn wait_for_pressure_below(
        &self,
        target_used: usize,
    ) -> Option<BoxFuture<'static, Result<()>>> {
        self.inner.wait_for_pressure_below(target_used)
    }

    fn cancel_owner(&self, owner: &MemoryOwner) {
        self.inner.cancel_owner(owner);
    }

    fn is_owner_cancelled(&self, owner: &MemoryOwner) -> bool {
        self.inner.is_owner_cancelled(owner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_pool::{
        PressureAwareMemoryPool, PressureLevel, PressurePolicy, QueryPriority,
    };
    use std::sync::Arc;

    #[test]
    fn injects_missing_owner_fields_and_default_class() {
        let inner = Arc::new(PressureAwareMemoryPool::new(1000));
        let owner = MemoryOwner::new()
            .with_query_id("q1")
            .with_priority(QueryPriority::new(1, 1))
            .with_task_id("t1");
        let pool = Arc::new(TaskMemoryPool::new(
            Arc::clone(&inner) as Arc<dyn MemoryPool>,
            owner.clone(),
            ConsumerClass::Writer,
        ));
        let reservation = MemoryConsumer::new("writer")
            .with_can_spill(true)
            .with_pressure_reclaimable(true)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        reservation.try_grow(300).unwrap();
        let pressure = pool
            .subscribe_pressure_for(reservation.consumer())
            .expect("pressure subscription");
        // The injected owner is used for owner quotas.
        pool.set_owner_quota(&owner, Some(200)).unwrap();
        assert_eq!(pressure.snapshot().spill_target_bytes, 100);
        assert_eq!(pressure.snapshot().level, PressureLevel::High);
    }

    #[test]
    fn preserves_explicit_owner_and_class() {
        let inner = Arc::new(PressureAwareMemoryPool::new(1000));
        let task_owner = MemoryOwner::new().with_query_id("task");
        let pool = Arc::new(TaskMemoryPool::new(
            Arc::clone(&inner) as Arc<dyn MemoryPool>,
            task_owner,
            ConsumerClass::Writer,
        ));
        let explicit_owner = MemoryOwner::new().with_query_id("explicit");
        let reservation = MemoryConsumer::new("exec")
            .with_owner(explicit_owner.clone())
            .with_class(ConsumerClass::Execution)
            .with_can_spill(true)
            .with_pressure_reclaimable(true)
            .with_pressure_policy(PressurePolicy::SpillOnTryGrow)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        reservation.try_grow(300).unwrap();
        // Explicit owner quota applies, not the task owner quota.
        pool.set_owner_quota(&explicit_owner, Some(200)).unwrap();
        let pressure = pool.subscribe_pressure_for(reservation.consumer()).unwrap();
        assert_eq!(pressure.snapshot().spill_target_bytes, 100);
        // Explicit class and pressure policy are preserved through the wrapper.
        let translated = pool.translated(reservation.consumer());
        assert_eq!(translated.class(), ConsumerClass::Execution);
        assert!(translated.pressure_reclaimable());
        assert_eq!(translated.pressure_policy(), PressurePolicy::SpillOnTryGrow);
        assert_eq!(translated.owner().query_id.as_deref(), Some("explicit"));
    }
}
