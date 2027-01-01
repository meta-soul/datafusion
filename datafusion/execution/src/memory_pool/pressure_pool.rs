// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! A [`MemoryPool`] that publishes cooperative memory pressure.

use std::cmp::Reverse;
use std::fmt::{self, Display, Formatter};

use datafusion_common::{HashMap, HashSet, Result, internal_datafusion_err};
use futures::future::BoxFuture;
use parking_lot::Mutex;
use tokio::sync::watch;

use super::{
    ConsumerClass, ConsumerPressure, MemoryConsumer, MemoryLimit, MemoryOwner,
    MemoryPool, MemoryPressureError, MemoryReservation, PressureLevel, PressurePolicy,
    PressureSnapshot, PressureSubscription, QueryPriority, human_readable_size,
};

/// Memory pool with a hard limit, soft/high/low watermarks, and directed
/// reclaim notifications.
///
/// With the default [`PressurePolicy::NotifyOnly`] policy, soft pressure never
/// rejects an allocation that fits within the hard limit and owner quota.
/// Instead, it selects reclaimable consumers and publishes a
/// [`ConsumerPressure`] target that each consumer can observe through
/// [`MemoryPool::subscribe_pressure_for`]. Consumers that opt into
/// [`PressurePolicy::SpillOnTryGrow`] may receive a
/// [`MemoryPressureError::SpillRequested`] error from `try_grow` once per
/// pressure epoch so they can spill and retry.
#[derive(Debug)]
pub struct PressureAwareMemoryPool {
    hard_limit: usize,
    soft_limit: usize,
    low_watermark: usize,
    state: Mutex<PoolState>,
    pressure_tx: watch::Sender<PressureSnapshot>,
}

#[derive(Debug, Default)]
struct PoolState {
    used: usize,
    pressure: bool,
    pressure_epoch: u64,
    consumers: HashMap<usize, ConsumerState>,
    owners: HashMap<OwnerKey, OwnerState>,
    cancelled: HashSet<OwnerKey>,
}

#[derive(Debug)]
struct ConsumerState {
    pressure_reclaimable: bool,
    class: ConsumerClass,
    pressure_policy: PressurePolicy,
    owner_key: OwnerKey,
    used: usize,
    /// Last pressure epoch for which this consumer received a
    /// `SpillRequested` error.
    spill_epoch: u64,
    /// Bytes the reclaim planner still expects this consumer to release.
    pending_spill_target: usize,
    spill_request_id: u64,
    pressure_tx: watch::Sender<ConsumerPressure>,
}

#[derive(Debug)]
struct OwnerState {
    used: usize,
    quota: Option<usize>,
    priority: Option<QueryPriority>,
    consumers: HashSet<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum OwnerKey {
    Query(String),
    Task(String),
    Anonymous,
}

impl OwnerKey {
    fn from_owner(owner: &MemoryOwner) -> Self {
        if let Some(query_id) = &owner.query_id {
            Self::Query(query_id.clone())
        } else if let Some(task_id) = &owner.task_id {
            Self::Task(task_id.clone())
        } else {
            Self::Anonymous
        }
    }
}

struct ConsumerNotification {
    tx: watch::Sender<ConsumerPressure>,
    value: ConsumerPressure,
}

type NotificationMap = HashMap<usize, ConsumerNotification>;

struct Candidate {
    consumer_id: usize,
    available: usize,
    class_rank: u8,
    priority: Option<QueryPriority>,
    over_quota: bool,
    is_progress: bool,
}

fn priority_order(priority: Option<QueryPriority>) -> (u8, Reverse<QueryPriority>) {
    match priority {
        // Anonymous consumers are reclaimed before owned consumers.
        None => (0, Reverse(QueryPriority::default())),
        Some(priority) => (1, Reverse(priority)),
    }
}

impl PressureAwareMemoryPool {
    /// Create a pool with the given hard limit and default watermarks.
    ///
    /// The default soft limit is 80% of the hard limit and the low watermark
    /// is 70% of the soft limit.
    pub fn new(hard_limit: usize) -> Self {
        let soft_limit = hard_limit.saturating_mul(4) / 5;
        let low_watermark = soft_limit.saturating_mul(7) / 10;
        Self::with_watermarks(hard_limit, soft_limit, low_watermark)
    }

    /// Create a pool with explicit hard, soft, and low watermarks.
    ///
    /// # Panics
    ///
    /// Panics if `low_watermark > soft_limit` or `soft_limit > hard_limit`.
    pub fn with_watermarks(
        hard_limit: usize,
        soft_limit: usize,
        low_watermark: usize,
    ) -> Self {
        assert!(
            low_watermark <= soft_limit,
            "low watermark must not exceed soft limit"
        );
        assert!(
            soft_limit <= hard_limit,
            "soft limit must not exceed hard limit"
        );
        let initial = PressureSnapshot {
            level: PressureLevel::Normal,
            epoch: 0,
            used: 0,
            soft_limit,
            hard_limit,
            target_reclaim_bytes: 0,
        };
        let (pressure_tx, _) = watch::channel(initial);
        Self {
            hard_limit,
            soft_limit,
            low_watermark,
            state: Mutex::new(PoolState::default()),
            pressure_tx,
        }
    }

    /// Return the hard limit of this pool.
    pub fn hard_limit(&self) -> usize {
        self.hard_limit
    }

    /// Return the soft limit of this pool.
    pub fn soft_limit(&self) -> usize {
        self.soft_limit
    }

    /// Return the low watermark of this pool.
    pub fn low_watermark(&self) -> usize {
        self.low_watermark
    }

    /// Mark all consumers of `owner` as cancelled.
    ///
    /// Fallible allocations through [`MemoryPool::try_grow`] are rejected
    /// after cancellation. Infallible growth and memory that is still held by
    /// live reservations are unaffected; those bytes are released by RAII drop.
    pub fn cancel_owner(&self, owner: &MemoryOwner) {
        let key = OwnerKey::from_owner(owner);
        self.state.lock().cancelled.insert(key);
    }

    /// Return whether `owner` has been marked cancelled.
    pub fn is_owner_cancelled(&self, owner: &MemoryOwner) -> bool {
        let key = OwnerKey::from_owner(owner);
        self.state.lock().cancelled.contains(&key)
    }

    fn publish(&self, snapshot: PressureSnapshot, notifications: NotificationMap) {
        self.pressure_tx.send_replace(snapshot);
        for notification in notifications.into_values() {
            notification.tx.send_replace(notification.value);
        }
    }

    fn refresh_pressure_locked(
        &self,
        st: &mut PoolState,
        old_level: PressureLevel,
        force_reclaim_bytes: Option<usize>,
        notifications: &mut NotificationMap,
    ) {
        let over_quota = st.any_owner_over_explicit_quota();
        let forced = force_reclaim_bytes.is_some();
        if !st.pressure && (st.used > self.soft_limit || over_quota || forced) {
            st.pressure = true;
            st.pressure_epoch = st.pressure_epoch.wrapping_add(1);
        }

        if st.pressure {
            let pending: usize = st
                .consumers
                .values()
                .map(|consumer| consumer.pending_spill_target)
                .sum();
            if st.used <= self.low_watermark && !over_quota && !forced && pending == 0 {
                st.pressure = false;
                clear_targets(st, self.hard_limit, notifications);
            } else {
                plan_and_assign(
                    st,
                    self.soft_limit,
                    self.low_watermark,
                    self.hard_limit,
                    force_reclaim_bytes.unwrap_or(0),
                    notifications,
                );
            }
        }

        let new_level = st.level(self.hard_limit);
        if new_level != old_level {
            queue_level_change(st, self.hard_limit, notifications);
        }
    }
}

impl PoolState {
    fn level(&self, hard_limit: usize) -> PressureLevel {
        if self.used > hard_limit {
            PressureLevel::Critical
        } else if self.pressure {
            PressureLevel::High
        } else {
            PressureLevel::Normal
        }
    }

    fn snapshot(
        &self,
        soft_limit: usize,
        low_watermark: usize,
        hard_limit: usize,
    ) -> PressureSnapshot {
        PressureSnapshot {
            level: self.level(hard_limit),
            epoch: self.pressure_epoch,
            used: self.used,
            soft_limit,
            hard_limit,
            target_reclaim_bytes: if self.pressure {
                self.used.saturating_sub(low_watermark)
            } else {
                0
            },
        }
    }

    fn ensure_consumer(
        &mut self,
        consumer: &MemoryConsumer,
        level: PressureLevel,
        epoch: u64,
        hard_limit: usize,
    ) -> usize {
        let id = consumer.id();
        if self.consumers.contains_key(&id) {
            return id;
        }

        let owner_key = OwnerKey::from_owner(consumer.owner());
        let owner = self
            .owners
            .entry(owner_key.clone())
            .or_insert_with(|| OwnerState {
                used: 0,
                quota: None,
                priority: consumer.owner().priority,
                consumers: HashSet::new(),
            });
        if owner.priority.is_none() {
            owner.priority = consumer.owner().priority;
        }
        owner.consumers.insert(id);

        let initial = ConsumerPressure {
            level,
            epoch,
            spill_target_bytes: 0,
            request_id: 0,
            hard_limit,
        };
        let (pressure_tx, _) = watch::channel(initial);
        self.consumers.insert(
            id,
            ConsumerState {
                pressure_reclaimable: consumer.pressure_reclaimable(),
                class: consumer.class(),
                pressure_policy: consumer.pressure_policy(),
                owner_key,
                used: 0,
                spill_epoch: 0,
                pending_spill_target: 0,
                spill_request_id: 0,
                pressure_tx,
            },
        );
        id
    }

    fn any_owner_over_explicit_quota(&self) -> bool {
        self.owners
            .values()
            .any(|owner| owner.quota.is_some_and(|quota| owner.used > quota))
    }

    fn owner_soft_quota(&self, key: &OwnerKey, soft_limit: usize) -> usize {
        if let Some(owner) = self.owners.get(key)
            && let Some(quota) = owner.quota
        {
            return quota;
        }
        let active_owners = self
            .owners
            .values()
            .filter(|owner| owner.used > 0 || !owner.consumers.is_empty())
            .count()
            .max(1);
        soft_limit / active_owners
    }

    fn owner_over_soft_quota(&self, key: &OwnerKey, soft_limit: usize) -> bool {
        self.owners
            .get(key)
            .is_some_and(|owner| owner.used > self.owner_soft_quota(key, soft_limit))
    }

    fn progress_priority(&self) -> Option<QueryPriority> {
        self.owners
            .values()
            .filter(|owner| owner.used > 0)
            .filter_map(|owner| owner.priority)
            .min()
    }

    fn is_progress_owner(&self, key: &OwnerKey) -> bool {
        let Some(progress) = self.progress_priority() else {
            return false;
        };
        self.owners.get(key).and_then(|owner| owner.priority) == Some(progress)
    }
}

fn assign_target(
    st: &mut PoolState,
    hard_limit: usize,
    consumer_id: usize,
    target_bytes: usize,
    notifications: &mut NotificationMap,
) {
    let level = st.level(hard_limit);
    let epoch = st.pressure_epoch;
    let Some(consumer) = st.consumers.get_mut(&consumer_id) else {
        return;
    };
    if consumer.pending_spill_target == target_bytes {
        return;
    }
    consumer.pending_spill_target = target_bytes;
    consumer.spill_request_id = consumer.spill_request_id.wrapping_add(1);
    let value = ConsumerPressure {
        level,
        epoch,
        spill_target_bytes: target_bytes,
        request_id: consumer.spill_request_id,
        hard_limit,
    };
    notifications.insert(
        consumer_id,
        ConsumerNotification {
            tx: consumer.pressure_tx.clone(),
            value,
        },
    );
}

fn notify_target(
    st: &mut PoolState,
    hard_limit: usize,
    consumer_id: usize,
    notifications: &mut NotificationMap,
) {
    let level = st.level(hard_limit);
    let epoch = st.pressure_epoch;
    let Some(consumer) = st.consumers.get_mut(&consumer_id) else {
        return;
    };
    consumer.spill_request_id = consumer.spill_request_id.wrapping_add(1);
    let value = ConsumerPressure {
        level,
        epoch,
        spill_target_bytes: consumer.pending_spill_target,
        request_id: consumer.spill_request_id,
        hard_limit,
    };
    notifications.insert(
        consumer_id,
        ConsumerNotification {
            tx: consumer.pressure_tx.clone(),
            value,
        },
    );
}

fn queue_level_change(
    st: &PoolState,
    hard_limit: usize,
    notifications: &mut NotificationMap,
) {
    let level = st.level(hard_limit);
    let epoch = st.pressure_epoch;
    for (&consumer_id, consumer) in &st.consumers {
        notifications
            .entry(consumer_id)
            .or_insert_with(|| ConsumerNotification {
                tx: consumer.pressure_tx.clone(),
                value: ConsumerPressure {
                    level,
                    epoch,
                    spill_target_bytes: consumer.pending_spill_target,
                    request_id: consumer.spill_request_id,
                    hard_limit,
                },
            });
    }
}

fn clear_targets(
    st: &mut PoolState,
    hard_limit: usize,
    notifications: &mut NotificationMap,
) {
    let consumers_to_notify: Vec<usize> = st
        .consumers
        .iter()
        .filter_map(|(&consumer_id, consumer)| {
            (consumer.pending_spill_target > 0).then_some(consumer_id)
        })
        .collect();
    for consumer_id in consumers_to_notify {
        assign_target(st, hard_limit, consumer_id, 0, notifications);
    }
}

fn plan_and_assign(
    st: &mut PoolState,
    soft_limit: usize,
    low_watermark: usize,
    hard_limit: usize,
    force_reclaim_bytes: usize,
    notifications: &mut NotificationMap,
) {
    // Explicit owner quotas are enforced against the owner that exceeded its
    // quota. Releasing another owner's memory cannot satisfy that quota.
    let quota_excesses: Vec<(OwnerKey, usize)> = st
        .owners
        .iter()
        .filter_map(|(key, owner)| {
            let quota = owner.quota?;
            let excess = owner.used.saturating_sub(quota);
            (excess > 0).then(|| (key.clone(), excess))
        })
        .collect();
    for (owner_key, excess) in quota_excesses {
        let Some(owner) = st.owners.get(&owner_key) else {
            continue;
        };
        let owner_pending: usize = owner
            .consumers
            .iter()
            .filter_map(|id| st.consumers.get(id))
            .map(|consumer| consumer.pending_spill_target)
            .sum();
        let mut remaining = excess.saturating_sub(owner_pending);
        if remaining == 0 {
            continue;
        }
        let mut candidates: Vec<Candidate> = owner
            .consumers
            .iter()
            .filter_map(|&consumer_id| {
                let consumer = st.consumers.get(&consumer_id)?;
                if !consumer.pressure_reclaimable {
                    return None;
                }
                let available =
                    consumer.used.saturating_sub(consumer.pending_spill_target);
                if available == 0 {
                    return None;
                }
                Some(Candidate {
                    consumer_id,
                    available,
                    class_rank: consumer.class.reclaim_rank(),
                    priority: owner.priority,
                    over_quota: true,
                    is_progress: true,
                })
            })
            .collect();
        candidates.sort_by_key(|candidate| {
            (
                candidate.class_rank,
                priority_order(candidate.priority),
                Reverse(candidate.available),
            )
        });
        for candidate in candidates {
            if remaining == 0 {
                break;
            }
            let target = candidate.available.min(remaining);
            if target == 0 {
                continue;
            }
            let current = st
                .consumers
                .get(&candidate.consumer_id)
                .map_or(0, |consumer| consumer.pending_spill_target);
            assign_target(
                st,
                hard_limit,
                candidate.consumer_id,
                current.saturating_add(target),
                notifications,
            );
            remaining -= target;
        }
    }

    let desired = st
        .used
        .saturating_sub(low_watermark)
        .max(force_reclaim_bytes);
    let total_pending: usize = st
        .consumers
        .values()
        .map(|consumer| consumer.pending_spill_target)
        .sum();
    let mut remaining = desired.saturating_sub(total_pending);
    if remaining == 0 {
        return;
    }

    let mut candidates = Vec::new();
    for (&consumer_id, consumer) in &st.consumers {
        if !consumer.pressure_reclaimable {
            continue;
        }
        let available = consumer.used.saturating_sub(consumer.pending_spill_target);
        if available == 0 {
            continue;
        }
        let over_quota = st.owner_over_soft_quota(&consumer.owner_key, soft_limit);
        let is_progress = st.is_progress_owner(&consumer.owner_key);
        let priority = st
            .owners
            .get(&consumer.owner_key)
            .and_then(|owner| owner.priority);
        candidates.push(Candidate {
            consumer_id,
            available,
            class_rank: consumer.class.reclaim_rank(),
            priority,
            over_quota,
            is_progress,
        });
    }

    // Progress owners are reclaimed last, but still considered if other
    // consumers cannot satisfy a hard-limit or explicit reclaim requirement.
    candidates.sort_by_key(|candidate| {
        (
            candidate.is_progress,
            candidate.class_rank,
            priority_order(candidate.priority),
            !candidate.over_quota,
            Reverse(candidate.available),
        )
    });

    for candidate in candidates {
        if remaining == 0 {
            break;
        }
        let target = candidate.available.min(remaining);
        if target == 0 {
            continue;
        }
        let current = st
            .consumers
            .get(&candidate.consumer_id)
            .map_or(0, |consumer| consumer.pending_spill_target);
        assign_target(
            st,
            hard_limit,
            candidate.consumer_id,
            current.saturating_add(target),
            notifications,
        );
        remaining -= target;
    }
}

impl Display for PressureAwareMemoryPool {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let snapshot = self.pressure_tx.borrow();
        write!(
            f,
            "{}(used: {}, soft_limit: {}, hard_limit: {})",
            self.name(),
            human_readable_size(snapshot.used),
            human_readable_size(self.soft_limit),
            human_readable_size(self.hard_limit),
        )
    }
}

impl MemoryPool for PressureAwareMemoryPool {
    fn name(&self) -> &str {
        "pressure_aware"
    }

    fn register(&self, consumer: &MemoryConsumer) {
        let mut st = self.state.lock();
        let level = st.level(self.hard_limit);
        let epoch = st.pressure_epoch;
        st.ensure_consumer(consumer, level, epoch, self.hard_limit);
    }

    fn unregister(&self, consumer: &MemoryConsumer) {
        let mut notifications = NotificationMap::new();
        let mut st = self.state.lock();
        let old_level = st.level(self.hard_limit);
        let mut changed = false;
        if let Some(state) = st.consumers.remove(&consumer.id()) {
            changed = true;
            let leftover = state.used;
            st.used = st.used.saturating_sub(leftover);
            let owner_key = state.owner_key;
            let mut remove_owner = false;
            if let Some(owner) = st.owners.get_mut(&owner_key) {
                owner.used = owner.used.saturating_sub(leftover);
                owner.consumers.remove(&consumer.id());
                remove_owner = owner.consumers.is_empty()
                    && owner.used == 0
                    && owner.quota.is_none();
            }
            if remove_owner {
                st.owners.remove(&owner_key);
            }
            if !st.owners.contains_key(&owner_key) {
                st.cancelled.remove(&owner_key);
            }
        }
        if changed {
            self.refresh_pressure_locked(&mut st, old_level, None, &mut notifications);
        }
        let snapshot = st.snapshot(self.soft_limit, self.low_watermark, self.hard_limit);
        self.publish(snapshot, notifications);
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        if additional == 0 {
            return;
        }
        let consumer = reservation.consumer();
        let mut notifications = NotificationMap::new();
        let mut st = self.state.lock();
        let old_level = st.level(self.hard_limit);
        let epoch = st.pressure_epoch;
        let consumer_id = st.ensure_consumer(consumer, old_level, epoch, self.hard_limit);
        let owner_key = st
            .consumers
            .get(&consumer_id)
            .expect("consumer was just ensured")
            .owner_key
            .clone();
        st.used = st.used.saturating_add(additional);
        if let Some(state) = st.consumers.get_mut(&consumer_id) {
            state.used = state.used.saturating_add(additional);
        }
        if let Some(owner) = st.owners.get_mut(&owner_key) {
            owner.used = owner.used.saturating_add(additional);
        }
        self.refresh_pressure_locked(&mut st, old_level, None, &mut notifications);
        let snapshot = st.snapshot(self.soft_limit, self.low_watermark, self.hard_limit);
        self.publish(snapshot, notifications);
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        if shrink == 0 {
            return;
        }
        let consumer = reservation.consumer();
        let mut notifications = NotificationMap::new();
        let mut st = self.state.lock();
        let old_level = st.level(self.hard_limit);
        let epoch = st.pressure_epoch;
        let consumer_id = st.ensure_consumer(consumer, old_level, epoch, self.hard_limit);
        let owner_key = st
            .consumers
            .get(&consumer_id)
            .expect("consumer was just ensured")
            .owner_key
            .clone();
        let old_pending = st
            .consumers
            .get(&consumer_id)
            .map_or(0, |state| state.pending_spill_target);
        st.used = st.used.saturating_sub(shrink);
        if let Some(state) = st.consumers.get_mut(&consumer_id) {
            state.used = state.used.saturating_sub(shrink);
            state.pending_spill_target =
                state.pending_spill_target.saturating_sub(shrink);
        }
        if let Some(owner) = st.owners.get_mut(&owner_key) {
            owner.used = owner.used.saturating_sub(shrink);
        }
        self.refresh_pressure_locked(&mut st, old_level, None, &mut notifications);
        let new_pending = st
            .consumers
            .get(&consumer_id)
            .map_or(0, |state| state.pending_spill_target);
        if new_pending != old_pending && !notifications.contains_key(&consumer_id) {
            notify_target(&mut st, self.hard_limit, consumer_id, &mut notifications);
        }
        let snapshot = st.snapshot(self.soft_limit, self.low_watermark, self.hard_limit);
        self.publish(snapshot, notifications);
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
        if additional == 0 {
            return Ok(());
        }
        let consumer = reservation.consumer();
        let mut notifications = NotificationMap::new();
        let mut st = self.state.lock();
        let old_level = st.level(self.hard_limit);
        let epoch = st.pressure_epoch;
        let consumer_id = st.ensure_consumer(consumer, old_level, epoch, self.hard_limit);
        let owner_key = st
            .consumers
            .get(&consumer_id)
            .expect("consumer was just ensured")
            .owner_key
            .clone();

        if st.cancelled.contains(&owner_key) {
            return Err(MemoryPressureError::Cancelled.into());
        }

        let owner_used = st.owners.get(&owner_key).map_or(0, |owner| owner.used);
        if let Some(quota) = st.owners.get(&owner_key).and_then(|owner| owner.quota)
            && owner_used.saturating_add(additional) > quota
        {
            return Err(MemoryPressureError::QuotaExceeded {
                requested: additional,
                limit: quota,
            }
            .into());
        }

        if st.used.saturating_add(additional) > self.hard_limit {
            let deficit = st
                .used
                .saturating_add(additional)
                .saturating_sub(self.hard_limit);
            self.refresh_pressure_locked(
                &mut st,
                old_level,
                Some(deficit),
                &mut notifications,
            );
            let snapshot =
                st.snapshot(self.soft_limit, self.low_watermark, self.hard_limit);
            self.publish(snapshot, notifications);
            return Err(MemoryPressureError::HardLimitExceeded {
                requested: additional,
                hard_limit: self.hard_limit,
            }
            .into());
        }

        if st.pressure {
            let epoch = st.pressure_epoch;
            let should_request = st.consumers.get(&consumer_id).is_some_and(|state| {
                state.pressure_reclaimable
                    && state.pressure_policy == PressurePolicy::SpillOnTryGrow
                    && state.used > 0
                    && state.spill_epoch != epoch
            });
            if should_request {
                let target = {
                    let state =
                        st.consumers.get_mut(&consumer_id).expect("consumer exists");
                    state.spill_epoch = epoch;
                    state.pending_spill_target
                };
                return Err(MemoryPressureError::SpillRequested {
                    epoch,
                    target_bytes: target,
                }
                .into());
            }
        }

        st.used = st.used.saturating_add(additional);
        if let Some(state) = st.consumers.get_mut(&consumer_id) {
            state.used = state.used.saturating_add(additional);
        }
        if let Some(owner) = st.owners.get_mut(&owner_key) {
            owner.used = owner.used.saturating_add(additional);
        }
        self.refresh_pressure_locked(&mut st, old_level, None, &mut notifications);
        let snapshot = st.snapshot(self.soft_limit, self.low_watermark, self.hard_limit);
        self.publish(snapshot, notifications);
        Ok(())
    }

    fn reserved(&self) -> usize {
        self.state.lock().used
    }

    fn memory_limit(&self) -> MemoryLimit {
        MemoryLimit::Finite(self.hard_limit)
    }

    fn pressure_snapshot(&self) -> Option<PressureSnapshot> {
        Some(self.pressure_tx.borrow().clone())
    }

    fn subscribe_pressure_for(
        &self,
        consumer: &MemoryConsumer,
    ) -> Option<PressureSubscription> {
        let st = self.state.lock();
        let state = st.consumers.get(&consumer.id())?;
        Some(PressureSubscription::new(
            consumer.id(),
            state.pressure_tx.subscribe(),
        ))
    }

    fn set_owner_quota(&self, owner: &MemoryOwner, quota: Option<usize>) -> Result<()> {
        let key = OwnerKey::from_owner(owner);
        let mut notifications = NotificationMap::new();
        let mut st = self.state.lock();
        let old_level = st.level(self.hard_limit);
        let state = st.owners.entry(key).or_insert_with(|| OwnerState {
            used: 0,
            quota: None,
            priority: owner.priority,
            consumers: HashSet::new(),
        });
        state.quota = quota;
        if state.priority.is_none() {
            state.priority = owner.priority;
        }
        let force = st.any_owner_over_explicit_quota().then_some(0);
        self.refresh_pressure_locked(&mut st, old_level, force, &mut notifications);
        let snapshot = st.snapshot(self.soft_limit, self.low_watermark, self.hard_limit);
        self.publish(snapshot, notifications);
        Ok(())
    }

    fn wait_for_pressure_below(
        &self,
        target_used: usize,
    ) -> Option<BoxFuture<'static, Result<()>>> {
        let mut rx = self.pressure_tx.subscribe();
        Some(Box::pin(async move {
            loop {
                if rx.borrow_and_update().used <= target_used {
                    return Ok(());
                }
                rx.changed().await.map_err(|_| {
                    internal_datafusion_err!("Memory pressure snapshot channel closed")
                })?;
            }
        }))
    }

    fn cancel_owner(&self, owner: &MemoryOwner) {
        PressureAwareMemoryPool::cancel_owner(self, owner);
    }

    fn is_owner_cancelled(&self, owner: &MemoryOwner) -> bool {
        PressureAwareMemoryPool::is_owner_cancelled(self, owner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn pool(limit: usize) -> Arc<PressureAwareMemoryPool> {
        Arc::new(PressureAwareMemoryPool::with_watermarks(
            limit,
            limit * 80 / 100,
            limit * 50 / 100,
        ))
    }

    #[test]
    fn soft_pressure_notifies_without_failing_try_grow() {
        let pool = pool(1000);
        let a = MemoryConsumer::new("a")
            .with_owner(MemoryOwner::new().with_query_id("q1"))
            .with_can_spill(true)
            .with_pressure_reclaimable(true)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let pressure = pool
            .subscribe_pressure_for(a.consumer())
            .expect("pressure subscription");
        assert_eq!(pressure.snapshot().level, PressureLevel::Normal);

        // Cross the soft limit (800).
        a.try_grow(850).unwrap();
        let snapshot = pool.pressure_snapshot().unwrap();
        assert_eq!(snapshot.level, PressureLevel::High);
        assert_eq!(snapshot.epoch, 1);
        assert_eq!(snapshot.target_reclaim_bytes, 350);

        let consumer_pressure = pressure.snapshot();
        assert_eq!(consumer_pressure.spill_target_bytes, 350);
        assert_eq!(consumer_pressure.request_id, 1);
        assert_eq!(consumer_pressure.level, PressureLevel::High);

        // NotifyOnly consumers still succeed within the hard limit.
        let b = MemoryConsumer::new("b")
            .with_owner(MemoryOwner::new().with_query_id("q2"))
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        b.try_grow(100).unwrap();
        assert_eq!(pool.reserved(), 950);

        // Releasing down to the low watermark clears pressure and targets.
        a.shrink(450);
        let snapshot = pool.pressure_snapshot().unwrap();
        assert_eq!(snapshot.level, PressureLevel::Normal);
        assert_eq!(pressure.snapshot().spill_target_bytes, 0);
        assert_eq!(pool.reserved(), 500);
    }

    #[test]
    fn spill_on_try_grow_requests_once_per_epoch() {
        let pool = pool(1000);
        let a = MemoryConsumer::new("a")
            .with_owner(MemoryOwner::new().with_query_id("q1"))
            .with_can_spill(true)
            .with_pressure_reclaimable(true)
            .with_pressure_policy(PressurePolicy::SpillOnTryGrow)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));

        a.try_grow(850).unwrap();
        let err = a.try_grow(10).unwrap_err();
        assert!(matches!(
            err.find_root(),
            datafusion_common::DataFusionError::ResourcesExhausted(_)
        ));
        assert!(err.to_string().contains("requested spilling"));

        // The same epoch does not request another spill.
        a.try_grow(10).unwrap();
    }

    #[test]
    fn planner_selects_low_priority_and_excludes_progress() {
        let pool = pool(1000);
        let high = MemoryOwner::new()
            .with_query_id("high")
            .with_priority(QueryPriority::new(1, 1));
        let low = MemoryOwner::new()
            .with_query_id("low")
            .with_priority(QueryPriority::new(10, 1));

        let high_reservation = MemoryConsumer::new("high")
            .with_owner(high)
            .with_can_spill(true)
            .with_pressure_reclaimable(true)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let low_reservation = MemoryConsumer::new("low")
            .with_owner(low)
            .with_can_spill(true)
            .with_pressure_reclaimable(true)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let high_pressure = pool
            .subscribe_pressure_for(high_reservation.consumer())
            .unwrap();
        let low_pressure = pool
            .subscribe_pressure_for(low_reservation.consumer())
            .unwrap();

        high_reservation.try_grow(400).unwrap();
        low_reservation.try_grow(500).unwrap();
        // Total is 900 > soft limit 800. The low-priority query is selected.
        assert_eq!(low_pressure.snapshot().spill_target_bytes, 400);
        assert_eq!(high_pressure.snapshot().spill_target_bytes, 0);
        // Progress query is not reclaimed while lower-priority memory is enough.
        assert_eq!(low_pressure.snapshot().request_id, 1);
        assert_eq!(high_pressure.snapshot().request_id, 0);

        // Release enough to clear pressure.
        low_reservation.shrink(400);
        assert_eq!(
            pool.pressure_snapshot().unwrap().level,
            PressureLevel::Normal
        );
        assert_eq!(low_pressure.snapshot().spill_target_bytes, 0);
    }

    #[test]
    fn quota_shrink_triggers_reclaim_and_blocks_growth() {
        let pool = pool(1000);
        let owner = MemoryOwner::new().with_query_id("q1");
        let reservation = MemoryConsumer::new("a")
            .with_owner(owner.clone())
            .with_can_spill(true)
            .with_pressure_reclaimable(true)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        reservation.try_grow(300).unwrap();
        pool.set_owner_quota(&owner, Some(200)).unwrap();
        let pressure = pool.subscribe_pressure_for(reservation.consumer()).unwrap();
        assert_eq!(pressure.snapshot().spill_target_bytes, 100);
        let err = reservation.try_grow(1).unwrap_err();
        assert!(err.to_string().contains("quota"));
        reservation.shrink(100);
        assert_eq!(pressure.snapshot().spill_target_bytes, 0);
        let err = reservation.try_grow(1).unwrap_err();
        assert!(err.to_string().contains("quota"));
        reservation.shrink(1);
        reservation.try_grow(1).unwrap();
    }

    #[test]
    fn cancelled_owner_cannot_grow_and_releases_on_drop() {
        let pool = pool(1000);
        let owner = MemoryOwner::new().with_query_id("q1");
        let reservation = MemoryConsumer::new("a")
            .with_owner(owner.clone())
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        reservation.try_grow(100).unwrap();
        pool.cancel_owner(&owner);
        assert!(pool.is_owner_cancelled(&owner));
        let err = reservation.try_grow(1).unwrap_err();
        assert!(err.to_string().contains("cancelled"));
        // Cancellation does not subtract used memory early.
        assert_eq!(pool.reserved(), 100);
        drop(reservation);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn pressure_subscription_wakes_on_change() {
        let pool = pool(1000);
        let reservation = MemoryConsumer::new("a")
            .with_can_spill(true)
            .with_pressure_reclaimable(true)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let mut pressure = pool.subscribe_pressure_for(reservation.consumer()).unwrap();
        let task = tokio::spawn(async move {
            pressure.changed().await.unwrap();
            pressure.snapshot()
        });
        reservation.try_grow(900).unwrap();
        let snapshot = task.await.unwrap();
        assert_eq!(snapshot.level, PressureLevel::High);
        assert!(snapshot.spill_target_bytes > 0);
    }

    #[test]
    fn hard_limit_triggers_reclaim_for_other_consumers() {
        let pool = pool(1000);
        let low = MemoryOwner::new()
            .with_query_id("low")
            .with_priority(QueryPriority::new(10, 1));
        let high = MemoryOwner::new()
            .with_query_id("high")
            .with_priority(QueryPriority::new(1, 1));
        let low_reservation = MemoryConsumer::new("low")
            .with_owner(low)
            .with_can_spill(true)
            .with_pressure_reclaimable(true)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let high_reservation = MemoryConsumer::new("high")
            .with_owner(high)
            .with_can_spill(true)
            .with_pressure_reclaimable(true)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let low_pressure = pool
            .subscribe_pressure_for(low_reservation.consumer())
            .unwrap();

        low_reservation.try_grow(600).unwrap();
        high_reservation.try_grow(350).unwrap();
        // High-priority consumer hits the hard limit; low-priority consumer is
        // asked to spill even though it is the progress owner (single owner).
        let err = high_reservation.try_grow(100).unwrap_err();
        assert!(err.to_string().contains("hard limit"));
        assert!(low_pressure.snapshot().spill_target_bytes > 0);
    }

    #[test]
    fn shrink_publishes_reduced_target() {
        let pool = pool(1000);
        let low = MemoryOwner::new()
            .with_query_id("low")
            .with_priority(QueryPriority::new(10, 1));
        let high = MemoryOwner::new()
            .with_query_id("high")
            .with_priority(QueryPriority::new(1, 1));
        let low_reservation = MemoryConsumer::new("low")
            .with_owner(low)
            .with_pressure_reclaimable(true)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let high_reservation = MemoryConsumer::new("high")
            .with_owner(high)
            .with_pressure_reclaimable(true)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let low_pressure = pool
            .subscribe_pressure_for(low_reservation.consumer())
            .unwrap();
        let high_pressure = pool
            .subscribe_pressure_for(high_reservation.consumer())
            .unwrap();

        low_reservation.try_grow(300).unwrap();
        high_reservation.try_grow(600).unwrap();
        assert_eq!(low_pressure.snapshot().spill_target_bytes, 300);
        assert_eq!(high_pressure.snapshot().spill_target_bytes, 100);

        low_reservation.shrink(300);
        assert_eq!(low_pressure.snapshot().spill_target_bytes, 0);
        assert_eq!(high_pressure.snapshot().spill_target_bytes, 100);
    }

    #[test]
    fn quota_excess_targets_over_quota_owner() {
        let pool = pool(1000);
        let high = MemoryOwner::new()
            .with_query_id("high")
            .with_priority(QueryPriority::new(1, 1));
        let low = MemoryOwner::new()
            .with_query_id("low")
            .with_priority(QueryPriority::new(10, 1));
        let high_reservation = MemoryConsumer::new("high")
            .with_owner(high.clone())
            .with_pressure_reclaimable(true)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let low_reservation = MemoryConsumer::new("low")
            .with_owner(low)
            .with_pressure_reclaimable(true)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let high_pressure = pool
            .subscribe_pressure_for(high_reservation.consumer())
            .unwrap();
        let low_pressure = pool
            .subscribe_pressure_for(low_reservation.consumer())
            .unwrap();

        high_reservation.try_grow(200).unwrap();
        low_reservation.try_grow(200).unwrap();
        pool.set_owner_quota(&high, Some(100)).unwrap();

        assert_eq!(high_pressure.snapshot().spill_target_bytes, 100);
        assert_eq!(low_pressure.snapshot().spill_target_bytes, 0);
    }

    #[test]
    fn hard_limit_failure_below_low_watermark_targets_holder() {
        let pool = pool(1000);
        let holder = MemoryConsumer::new("holder")
            .with_pressure_reclaimable(true)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let requester = MemoryConsumer::new("requester")
            .with_pressure_reclaimable(true)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let holder_pressure = pool.subscribe_pressure_for(holder.consumer()).unwrap();

        holder.try_grow(400).unwrap();
        assert_eq!(
            pool.pressure_snapshot().unwrap().level,
            PressureLevel::Normal
        );
        let err = requester.try_grow(700).unwrap_err();
        assert!(err.to_string().contains("hard limit"));
        assert_eq!(holder_pressure.snapshot().spill_target_bytes, 100);
    }

    #[test]
    fn pressure_reclaim_is_separate_from_can_spill() {
        let pool = pool(1000);
        let reservation = MemoryConsumer::new("disk-only")
            .with_can_spill(true)
            .with_pressure_reclaimable(false)
            .register(&(Arc::clone(&pool) as Arc<dyn MemoryPool>));
        let pressure = pool.subscribe_pressure_for(reservation.consumer()).unwrap();
        reservation.try_grow(900).unwrap();
        assert_eq!(pool.pressure_snapshot().unwrap().level, PressureLevel::High);
        assert_eq!(pressure.snapshot().spill_target_bytes, 0);
    }
}
