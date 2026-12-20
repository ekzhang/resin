use std::collections::{HashMap, HashSet};
use std::fmt;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::Arc;

use crate::{RequestId, SequenceStep};

pub use super::events::KvCacheEvent;
use super::events::KvEventLog;
use super::kv::{
    KvBlockTable, KvGroupLayout, KvGroupPlan, KvLayout, KvPlanError, KvRetention,
    StateCheckpointSlot, StateCopy, StatePlan,
};
use super::paged::{
    CachePool, CachePoolError, CachedPages, GroupDemand, GroupId, PageAccessClaim, PageHandle,
    RequestPages, RetireRequestFailure, SequenceId, WriterAccessLease,
};
use super::prefix::{PrefixCache, PrefixHash};
pub use super::prefix::{PrefixIdentity, PrefixKey};

/// A point-in-time inventory of the shared physical cache pool.
///
/// Slabs are fungible across groups; group block counts are not independent
/// capacity partitions. Reclaimable storage excludes live requests and all
/// outstanding device access, including retired overlapped executions.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
pub struct CacheMetrics {
    pub capacity_slabs: u32,
    pub free_slabs: u32,
    pub occupied_slabs: u32,
    pub reclaimable_slabs: u32,
    pub groups: Vec<CacheGroupMetrics>,
    pub prefix: Option<PrefixCacheMetrics>,
    pub storage_pending: u64,
}

/// Physical block usage for an ordered runner-declared cache group.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
pub struct CacheGroupMetrics {
    pub group: u32,
    /// Full history (`kv`), sliding-window history (`swa`), or `recurrent`.
    pub pool: &'static str,
    pub block_tokens: u32,
    pub blocks_per_slab: u32,
    pub occupied_slabs: u32,
    pub reclaimable_slabs: u32,
    pub occupied_blocks: u64,
    /// Blocks held by at least one prefix segment, including live requests.
    pub cached_blocks: u64,
    /// Blocks freed by retiring every cached prefix, with requests unchanged.
    pub reclaimable_blocks: u64,
    /// Blocks with outstanding device read or write leases.
    pub pinned_blocks: u64,
    /// Unoccupied slots in slabs currently bound to this group.
    pub free_blocks: u64,
    /// Block-rounded token capacity; recurrent checkpoints are not tokens.
    pub occupied_tokens: Option<u64>,
    pub reclaimable_tokens: Option<u64>,
}

/// Prefix LRU counters. Reclaimed storage counts actual physical frees during
/// eviction; evicting an ancestor or a live request's prefix may free nothing.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize)]
pub struct PrefixCacheMetrics {
    pub entries: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub reclaimed_blocks: u64,
    pub reclaimed_slabs: u64,
}

pub type PrefixStorageGroup = (u32, Vec<(u32, u32)>);
pub type StorageOp = Box<dyn PrefixStorageOperation>;
pub trait PrefixStorageOperation: fmt::Debug + Send + Sync {
    fn poll(&mut self, wait: bool) -> Option<u32>;
}
pub trait PrefixStorage: fmt::Debug + Send + Sync {
    /// Return the longest stored prefix at a multiple of the reader's checkpoint alignment.
    fn lookup(&mut self, key: &PrefixKey<'_>, checkpoint_alignment: u32) -> StorageOp;
    fn transfer(
        &mut self,
        key: &PrefixKey<'_>,
        groups: &[PrefixStorageGroup],
        load: bool,
    ) -> StorageOp;
}
type StorageJob = (StorageOp, u64, PrefixKey<'static>, Option<RequestPages>);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefixStoragePolicy {
    WriteThrough,
    WriteThroughSelective,
}

#[derive(Debug)]
pub struct PagedKvResources {
    layout: KvLayout,
    pool: CachePool,
    prefix_cache: Option<PrefixCache<super::paged::CachedPages>>,
    pub(crate) storage: Option<(Box<dyn PrefixStorage>, NonZeroUsize, PrefixStoragePolicy)>,
    jobs: Vec<StorageJob>,
    prefix_reclaimed_blocks: u64,
    prefix_reclaimed_slabs: u64,
    batch_active: bool,
    state_resources: HashMap<u64, StateResources>,
    state_groups: Vec<bool>,
    state_demands: Vec<GroupDemand>,
    last_snapshot_id: u64,
    checkpoint_interval: u32,
    latest_prefixes: HashMap<u64, (PrefixHash, u32)>,
    kv_events: KvEventLog,
}

struct ContextPlan {
    demands: Vec<GroupDemand>,
    replacements: Vec<Vec<usize>>,
}

#[derive(Debug)]
struct StateResources {
    pending: bool,
    restore: Option<RequestPages>,
    snapshots: Vec<StateSnapshotReservation>,
}

impl StateResources {
    fn new(restore: Option<RequestPages>) -> Self {
        Self {
            pending: true,
            restore,
            snapshots: Vec::new(),
        }
    }
}

#[derive(Debug)]
struct StateSnapshotReservation {
    id: u64,
    prefix_length: u32,
    /// Every persistent write allowed by the frozen lease, including rejected
    /// speculative rows. A WINDOW ring cannot publish an older checkpoint
    /// after this envelope has reused its physical pages.
    history_write_end: u32,
    owner: RequestPages,
    ready: bool,
}

impl PagedKvResources {
    pub fn new(layout: KvLayout) -> Result<Self, CachePoolError> {
        Self::configured(layout, None)
    }

    pub fn with_prefix_cache(layout: KvLayout) -> Result<Self, CachePoolError> {
        let alignment = prefix_alignment(&layout)?;
        Self::configured(layout, Some(alignment))
    }

    fn configured(layout: KvLayout, prefix_alignment: Option<u32>) -> Result<Self, CachePoolError> {
        let pool = CachePool::new(
            layout.parent_capacity().get(),
            &layout.packings().collect::<Vec<_>>(),
        )?;
        let prefix_cache = prefix_alignment.map(PrefixCache::new);
        let state_groups: Vec<_> = layout
            .groups()
            .iter()
            .map(|group| group.is_recurrent())
            .collect();
        let state_demands = if state_groups.iter().any(|&state| state) {
            state_groups
                .iter()
                .enumerate()
                .map(|(index, &state)| {
                    GroupDemand::new(GroupId::new(index as u32), usize::from(state))
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            layout,
            pool,
            prefix_cache,
            storage: None,
            jobs: Vec::new(),
            prefix_reclaimed_blocks: 0,
            prefix_reclaimed_slabs: 0,
            batch_active: false,
            state_resources: HashMap::new(),
            state_groups,
            state_demands,
            last_snapshot_id: 0,
            checkpoint_interval: 0,
            latest_prefixes: HashMap::new(),
            kv_events: KvEventLog::default(),
        })
    }

    pub fn set_kv_events_enabled(&mut self, enabled: bool) {
        self.kv_events.set_enabled(enabled);
    }

    pub const fn kv_events_enabled(&self) -> bool {
        self.kv_events.is_enabled()
    }

    pub fn drain_kv_events(&mut self) -> Vec<KvCacheEvent> {
        self.kv_events.drain()
    }

    pub(crate) fn set_prefix_cache_policy(
        &mut self,
        state_tracking_interval: u32,
        checkpoint_interval: u32,
    ) -> Result<(), CachePoolError> {
        if self.prefix_cache.is_some() {
            let mut alignment = prefix_alignment(&self.layout)?;
            if !self.state_demands.is_empty() {
                alignment = lcm(alignment, state_tracking_interval)?;
            }
            self.checkpoint_interval = if checkpoint_interval == 0 {
                0
            } else {
                lcm(alignment, checkpoint_interval)?
            };
            self.prefix_cache = Some(PrefixCache::new(alignment));
        }
        Ok(())
    }

    pub(crate) const fn checkpoint_interval(&self) -> u32 {
        self.checkpoint_interval
    }

    pub(crate) fn prefix_publish_epoch(&self) -> Option<u64> {
        self.prefix_cache.as_ref().map(PrefixCache::publish_epoch)
    }

    pub(crate) fn observe_prompt(&mut self, request: u64, key: &PrefixKey<'_>) -> u32 {
        let maximum = key
            .len()
            .saturating_sub(self.layout.replay_suffix_tokens().max(1) as usize);
        self.prefix_cache
            .as_mut()
            .map_or(0, |cache| cache.observe(request, &key.prefix(maximum)))
    }

    pub(crate) fn retain_request_prefix(
        &mut self,
        request: u64,
        key: &PrefixKey<'_>,
    ) -> Result<(), CachePoolError> {
        if let Some(&(hash, length)) = self.latest_prefixes.get(&request)
            && let Some(mut cache) = self.prefix_cache.take()
        {
            let result = if cache.retain(hash)
                && let Some(pages) = cache.peek(hash)
            {
                self.store_prefix(pages, &key.prefix(length as usize), false)
            } else {
                Ok(())
            };
            self.prefix_cache = Some(cache);
            result?;
        }
        Ok(())
    }

    pub const fn pool(&self) -> &CachePool {
        &self.pool
    }

    pub fn parent_capacity(&self) -> u32 {
        self.layout.parent_capacity().get()
    }

    pub(crate) fn storage_pending(&self) -> bool {
        !self.jobs.is_empty()
    }

    pub(crate) fn start_storage(&mut self, request: u64, key: &PrefixKey<'_>) -> bool {
        let Some((storage, limit, _)) = &mut self.storage else {
            return false;
        };
        if self.jobs.len() >= limit.get() {
            return false;
        }
        let maximum = key
            .len()
            .saturating_sub(self.layout.replay_suffix_tokens().max(1) as usize);
        let alignment = self.prefix_cache.as_ref().unwrap().alignment();
        if maximum < alignment as usize {
            return false;
        }
        let operation = storage.lookup(&key.prefix(maximum), alignment);
        self.jobs
            .push((operation, request, key.prefix(maximum).into_owned(), None));
        true
    }

    pub(crate) fn poll_storage(
        &mut self,
        wait: bool,
        mut ready: impl FnMut(u64, u32, Option<RequestPages>) -> Option<RequestPages>,
    ) -> Result<(), CachePoolError> {
        let mut index = 0;
        while index < self.jobs.len() {
            let Some(result) = self.jobs[index].0.poll(wait) else {
                if wait {
                    return Err(CachePoolError::AccessConflict);
                }
                index += 1;
                continue;
            };
            let (operation, request, mut key, pages) = self.jobs.swap_remove(index);
            if let Some(pages) = pages {
                let count = u32::from(request != 0 && result != 0) * key.len() as u32;
                if count != 0 {
                    self.finish_state_initialization([request]);
                }
                if let Some(pages) = ready(request, count, Some(pages)) {
                    self.pool.retire_request(pages).map_err(|f| f.error)?;
                }
            } else {
                if wait
                    || result == 0
                    || result as usize > key.len()
                    || !result.is_multiple_of(self.prefix_alignment().unwrap())
                {
                    let _ = ready(request, 0, None);
                    continue;
                }
                key.truncate(result as usize);
                let demands = self.demands(result);
                let Ok(pages) = self
                    .pool
                    .allocate_request(SequenceId::new(request), &demands)
                else {
                    if self.evict_one_prefix()? {
                        self.jobs.push((operation, request, key, None));
                    } else {
                        let _ = ready(request, 0, None);
                    }
                    continue;
                };
                let tables = pages
                    .groups()
                    .iter()
                    .map(|g| g.pages().iter().map(|p| p.handle()).collect())
                    .collect();
                let groups = self.storage_groups(result, tables)?;
                let (storage, _, _) = self.storage.as_mut().unwrap();
                let operation = storage.transfer(&key, &groups, true);
                self.jobs.push((operation, request, key, Some(pages)));
            }
        }
        Ok(())
    }

    fn store_prefix(
        &mut self,
        pages: &CachedPages,
        key: &PrefixKey<'_>,
        reused: bool,
    ) -> Result<(), CachePoolError> {
        if self.storage.as_ref().is_some_and(|(_, limit, policy)| {
            self.jobs.len() < limit.get()
                && reused == (*policy == PrefixStoragePolicy::WriteThroughSelective)
        }) {
            let tables = pages
                .groups()
                .iter()
                .map(|group| {
                    let mut table = group.pages_rev().map(|p| p.handle()).collect::<Vec<_>>();
                    table.reverse();
                    table
                })
                .collect();
            let mut groups = self.storage_groups(key.len() as u32, tables)?;
            let mut keep = Vec::with_capacity(groups.len());
            for (layout, (first, addresses)) in self.layout.groups().iter().zip(&mut groups) {
                let mut mask = vec![true; addresses.len()];
                if !layout.is_recurrent()
                    && let Some(read) = layout.read_window_tokens()
                    && Some(read) != layout.retention().window_tokens()
                {
                    let live_first =
                        (key.len() as u32).saturating_sub(read.get()) / layout.block_tokens();
                    let count = mask.len();
                    for logical in *first..live_first {
                        mask[logical as usize % count] = false;
                    }
                    addresses.drain(..(live_first - *first) as usize);
                    *first = live_first;
                }
                keep.push(mask);
            }
            let mut source = self
                .pool
                .allocate_request(SequenceId::new(u64::MAX), &self.demands(0))?;
            if let Err(error) = self
                .pool
                .attach_shared_prefix(&mut source, pages)
                .and_then(|()| self.pool.retain_shared_request_pages(&mut source, &keep))
            {
                self.pool.retire_request(source).map_err(|f| f.error)?;
                return Err(error);
            }
            if let Some((storage, _, _)) = &mut self.storage {
                let operation = storage.transfer(key, &groups, false);
                self.jobs
                    .push((operation, 0, PrefixKey::new(&[], &[]), Some(source)));
            }
        }
        Ok(())
    }

    fn storage_groups(
        &self,
        length: u32,
        tables: Vec<Vec<PageHandle>>,
    ) -> Result<Vec<PrefixStorageGroup>, CachePoolError> {
        let mut groups = Vec::new();
        for (group, table) in self.layout.groups().iter().zip(tables) {
            let (first, count) = group.active_blocks(length);
            let mut addresses = table
                .into_iter()
                .map(|page| self.pool.physical_address(page))
                .collect::<Result<Vec<_>, _>>()?;
            addresses.rotate_left(first as usize % count as usize);
            groups.push((first, addresses));
        }
        Ok(groups)
    }

    /// Collect a bounded-cadence snapshot, scanning physical block metadata.
    /// No GPU synchronization or token-history traversal is needed.
    pub fn metrics(&self) -> CacheMetrics {
        let groups = self
            .layout
            .groups()
            .iter()
            .zip(self.pool.group_occupancy())
            .enumerate()
            .map(|(group, (layout, occupancy))| {
                let pool = if layout.is_recurrent() {
                    "recurrent"
                } else if layout.retention().window_tokens().is_some() {
                    "swa"
                } else {
                    "kv"
                };
                let block_tokens = layout.block_tokens().get();
                CacheGroupMetrics {
                    group: group as u32,
                    pool,
                    block_tokens,
                    blocks_per_slab: layout.blocks_per_slab().get(),
                    occupied_slabs: occupancy.occupied_slabs,
                    reclaimable_slabs: occupancy.reclaimable_slabs,
                    occupied_blocks: occupancy.occupied_blocks,
                    cached_blocks: occupancy.cached_blocks,
                    reclaimable_blocks: occupancy.reclaimable_blocks,
                    pinned_blocks: occupancy.pinned_blocks,
                    free_blocks: occupancy.free_blocks,
                    occupied_tokens: (!layout.is_recurrent())
                        .then_some(occupancy.occupied_blocks * u64::from(block_tokens)),
                    reclaimable_tokens: (!layout.is_recurrent())
                        .then_some(occupancy.reclaimable_blocks * u64::from(block_tokens)),
                }
            })
            .collect::<Vec<_>>();
        let free_slabs = self.pool.free_parent_count() as u32;
        CacheMetrics {
            capacity_slabs: self.parent_capacity(),
            free_slabs,
            occupied_slabs: self.parent_capacity() - free_slabs,
            reclaimable_slabs: groups.iter().map(|group| group.reclaimable_slabs).sum(),
            groups,
            prefix: self.prefix_metrics(),
            storage_pending: self.jobs.len() as u64,
        }
    }

    /// A batch must preserve the earliest query's read window while writing
    /// every scheduled token (including speculative lookahead).
    pub fn max_write_tokens(&self) -> Option<NonZeroU32> {
        self.layout
            .groups()
            .iter()
            .copied()
            .filter_map(KvGroupLayout::max_write_tokens)
            .min()
    }

    fn validate_write_span(&self, token_start: u32, context: u32) -> Result<(), CachePoolError> {
        let requested = context
            .checked_sub(token_start)
            .ok_or(CachePoolError::DemandOverflow)?;
        if let Some(maximum) = self.max_write_tokens()
            && requested > maximum.get()
        {
            return Err(CachePoolError::InvalidWriteSpan {
                requested,
                maximum: maximum.get(),
            });
        }
        Ok(())
    }

    pub fn attach(
        &mut self,
        request_id: RequestId,
        maximum_context: u32,
    ) -> Result<RequestPages, CachePoolError> {
        let demands = self.demands(maximum_context);
        let state = self
            .pool
            .allocate_request(SequenceId::new(request_id.get()), &demands)?;
        if !self.state_demands.is_empty() {
            self.state_resources
                .insert(request_id.get(), StateResources::new(None));
        }
        Ok(state)
    }

    /// Plan growth and writable slots together, using the post-growth ring size.
    fn context_plan(
        &self,
        state: &RequestPages,
        start: u32,
        context: u32,
    ) -> Result<ContextPlan, CachePoolError> {
        self.validate_write_span(start, context)?;
        let mut demands = Vec::with_capacity(self.layout.groups().len());
        let mut replacements = Vec::with_capacity(self.layout.groups().len());
        for (index, (group, table)) in self
            .layout
            .groups()
            .iter()
            .copied()
            .zip(state.groups())
            .enumerate()
        {
            // Wide leases may leave idle spare pages; owner growth never shrinks.
            let page_count = (group.active_blocks(context).1 as usize).max(table.pages().len());
            demands.push(GroupDemand::new(GroupId::new(index as u32), page_count));
            let first = start / group.block_tokens();
            // A cyclic table is visited at most once, even for long prefills.
            let count = context
                .div_ceil(group.block_tokens().get())
                .saturating_sub(first)
                .min(page_count as u32);
            let mut indices = Vec::new();
            for logical in first..first + count {
                let address =
                    page_index(group, page_count, logical).ok_or(CachePoolError::StaleHandle)?;
                if table
                    .pages()
                    .get(address)
                    .is_some_and(|page| !page.is_writable())
                {
                    let partial_first_block =
                        logical == first && !start.is_multiple_of(group.block_tokens().get());
                    if !group.is_recurrent()
                        && (group.retention() == KvRetention::FullContext || partial_first_block)
                    {
                        return Err(CachePoolError::PageNotWritable);
                    }
                    indices.push(address);
                }
            }
            indices.sort_unstable();
            indices.dedup();
            replacements.push(indices);
        }
        Ok(ContextPlan {
            demands,
            replacements,
        })
    }

    fn allocate_with_eviction(
        &mut self,
        mut allocate: impl FnMut(&mut CachePool) -> Result<(), CachePoolError>,
    ) -> Result<(), CachePoolError> {
        loop {
            match allocate(&mut self.pool) {
                Err(error @ CachePoolError::InsufficientCapacity { .. }) => {
                    if !self.evict_one_prefix()? {
                        return Err(error);
                    }
                }
                result => return result,
            }
        }
    }

    /// Grow one request just enough to address `context` tokens.
    pub fn ensure_context(
        &mut self,
        state: &mut RequestPages,
        token_start: u32,
        context: u32,
    ) -> Result<(), CachePoolError> {
        let plan = self.context_plan(state, token_start, context)?;
        self.allocate_with_eviction(|pool| pool.grow_request(state, &plan.demands))?;
        if plan.replacements.iter().all(Vec::is_empty) {
            return Ok(());
        }
        self.allocate_with_eviction(|pool| pool.replace_shared_pages(state, &plan.replacements))
    }

    /// Check optional cohort growth/COW before changing any request. Prefix
    /// eviction is deliberately excluded: overlap is optional under pressure.
    pub(crate) fn can_ensure_contexts(
        &self,
        requests: &[(&RequestPages, u32, u32)],
    ) -> Result<bool, CachePoolError> {
        let mut allocations = Vec::with_capacity(requests.len());
        for &(state, start, context) in requests {
            let plan = self.context_plan(state, start, context)?;
            let mut additions = Vec::with_capacity(plan.demands.len());
            for ((table, demand), indices) in state
                .groups()
                .iter()
                .zip(plan.demands)
                .zip(plan.replacements)
            {
                let mut extra = demand.blocks() - table.pages().len();
                for index in indices {
                    extra += usize::from(self.pool.copy_required(&table.pages()[index])?);
                }
                additions.push(GroupDemand::new(table.group(), extra));
            }
            allocations.push((state, additions));
        }
        self.pool.can_allocate_request_pages(&allocations)
    }

    /// Attach the longest aligned cached prefix and return its resident token
    /// count. A miss leaves the empty request untouched.
    pub fn restore_prefix(
        &mut self,
        state: &mut RequestPages,
        key: &PrefixKey<'_>,
    ) -> Result<u32, CachePoolError> {
        self.restore_prefix_with_miss_accounting(state, key, true)
    }

    pub(crate) fn reprobe_prefix(
        &mut self,
        state: &mut RequestPages,
        key: &PrefixKey<'_>,
    ) -> Result<u32, CachePoolError> {
        self.restore_prefix_with_miss_accounting(state, key, false)
    }

    fn restore_prefix_with_miss_accounting(
        &mut self,
        state: &mut RequestPages,
        key: &PrefixKey<'_>,
        record_miss: bool,
    ) -> Result<u32, CachePoolError> {
        let Some(mut cache) = self.prefix_cache.take() else {
            return Ok(0);
        };
        let restored = self.restore_from_cache(&mut cache, state, key, record_miss);
        self.prefix_cache = Some(cache);
        restored
    }

    fn restore_from_cache(
        &mut self,
        cache: &mut PrefixCache<CachedPages>,
        state: &mut RequestPages,
        key: &PrefixKey<'_>,
        record_miss: bool,
    ) -> Result<u32, CachePoolError> {
        let maximum = key
            .len()
            .saturating_sub(self.layout.replay_suffix_tokens() as usize);
        let pool = &mut self.pool;
        let Some((length, snapshot)) = cache.find(key, maximum, record_miss) else {
            return Ok(0);
        };
        let mut private = if !self.state_demands.is_empty() {
            // Allocate the private destination before attaching any immutable
            // source pages. Capacity pressure is a cache miss, leaving the
            // request empty and eligible for ordinary fresh prefill.
            match pool.allocate_request(state.sequence(), &self.state_demands) {
                Ok(pages) => Some(pages),
                Err(CachePoolError::InsufficientCapacity { .. }) => return Ok(0),
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        if let Err(error) = pool.attach_shared_prefix(state, snapshot) {
            if let Some(private) = private.take() {
                pool.retire_request(private)
                    .map_err(|failure| failure.error)?;
            }
            return Err(error);
        }
        if let Some(mut restore) = private {
            if let Err(error) =
                pool.exchange_state_restore_pages(state, &mut restore, &self.state_groups)
            {
                pool.clear_request(state)?;
                pool.retire_request(restore)
                    .map_err(|failure| failure.error)?;
                return Err(error);
            }
            self.state_resources
                .insert(state.sequence().get(), StateResources::new(Some(restore)));
        }
        // The matched immutable snapshot also holds STATE before its private
        // restore. Optional backup failure must not reject a successful hit.
        let _ = self.store_prefix(snapshot, &key.prefix(length as usize), true);
        self.latest_prefixes.insert(
            state.sequence().get(),
            (
                key.prefix(length as usize).hash(cache.alignment() as usize),
                length,
            ),
        );
        Ok(length)
    }

    fn is_full_history(&self) -> bool {
        self.state_demands.is_empty()
            && self
                .layout
                .groups()
                .iter()
                .all(|group| group.retention() == KvRetention::FullContext)
    }

    /// Publish a completed aligned resident boundary. Returns false when the
    /// current progress cannot form a safe block-complete snapshot.
    ///
    /// For full-context history layouts, unaligned progress rounds down to the
    /// longest completed aligned prefix and skips boundaries already recorded
    /// for this request.
    pub fn publish_prefix(
        &mut self,
        state: &mut RequestPages,
        key: &PrefixKey<'_>,
        resident_tokens: u32,
    ) -> Result<bool, CachePoolError> {
        self.publish_prefix_within(state, key, resident_tokens, &[])
    }

    fn publish_prefix_within(
        &mut self,
        state: &mut RequestPages,
        key: &PrefixKey<'_>,
        resident_tokens: u32,
        atomic_prefill_spans: &[(u32, u32)],
    ) -> Result<bool, CachePoolError> {
        if !self.state_demands.is_empty() {
            // Live state is never frozen in place. Only an authenticated,
            // separately materialized state snapshot may publish this prefix.
            return Ok(false);
        }
        let Some(cache) = &self.prefix_cache else {
            return Ok(false);
        };
        let alignment = cache.alignment();
        let full_history = self.is_full_history();
        let aligned = if full_history {
            let mut candidate = resident_tokens / alignment * alignment;
            for &(start, end) in atomic_prefill_spans.iter().rev() {
                if start < candidate && candidate < end {
                    candidate = start / alignment * alignment;
                }
            }
            candidate
        } else if resident_tokens.is_multiple_of(alignment) {
            resident_tokens
        } else {
            return Ok(false);
        };
        let length = aligned as usize;
        if length == 0 || resident_tokens as usize > key.len() {
            return Ok(false);
        }
        if full_history
            && self
                .latest_prefixes
                .get(&state.sequence().get())
                .is_some_and(|&(_, previous)| previous >= aligned)
        {
            return Ok(false);
        }
        let demands = self.demands(aligned);
        let pages = self.pool.share_request_prefix(state, &demands)?;
        self.cache_prefix(state.sequence().get(), pages, &key.prefix(length))?;
        Ok(true)
    }

    fn cache_prefix(
        &mut self,
        request: u64,
        pages: CachedPages,
        key: &PrefixKey<'_>,
    ) -> Result<(), CachePoolError> {
        let cache = self
            .prefix_cache
            .as_ref()
            .ok_or(CachePoolError::StaleHandle)?;
        let hash = key.hash(cache.alignment() as usize);
        let retain = self.is_full_history()
            || cache.is_shared(key)
            || (self.checkpoint_interval != 0
                && key.len().is_multiple_of(self.checkpoint_interval as usize));
        if retain {
            self.store_prefix(&pages, key, false)?;
        }
        let includes_state = !self.state_demands.is_empty();
        let cache = self.prefix_cache.as_mut().unwrap();
        let alignment = cache.alignment();
        let replaced = cache.insert_with_retention(key, pages, retain);
        if let Some(replaced) = replaced {
            self.pool.retire_cached_prefix(replaced)?;
        } else {
            self.kv_events
                .record_stored(hash.1, key, alignment, request, includes_state);
        }
        if let Some((previous, _)) = self
            .latest_prefixes
            .insert(request, (hash, key.len() as u32))
            && previous != hash
            && !self
                .latest_prefixes
                .values()
                .any(|&(head, _)| head == previous)
            && let Some(previous_pages) = cache.remove_transient(previous)
        {
            self.pool.retire_cached_prefix(previous_pages)?;
            self.kv_events.record_removed(previous.1, includes_state);
        }
        Ok(())
    }

    pub fn evict_one_prefix(&mut self) -> Result<bool, CachePoolError> {
        let Some(hash) = self.evict_one_prefix_entry()? else {
            return Ok(false);
        };
        self.kv_events
            .record_removed(hash.1, !self.state_demands.is_empty());
        Ok(true)
    }

    fn evict_one_prefix_entry(&mut self) -> Result<Option<PrefixHash>, CachePoolError> {
        let Some((hash, snapshot)) = self
            .prefix_cache
            .as_mut()
            .and_then(PrefixCache::evict_lru_entry)
        else {
            return Ok(None);
        };
        let occupied = self.pool.occupied_block_count();
        let free = self.pool.free_parent_count();
        self.pool.retire_cached_prefix(snapshot)?;
        self.prefix_reclaimed_blocks = self
            .prefix_reclaimed_blocks
            .saturating_add((occupied - self.pool.occupied_block_count()) as u64);
        self.prefix_reclaimed_slabs = self
            .prefix_reclaimed_slabs
            .saturating_add((self.pool.free_parent_count() - free) as u64);
        Ok(Some(hash))
    }

    pub fn clear_prefix_cache(&mut self) -> Result<(), CachePoolError> {
        let mut evicted_any = false;
        while self.evict_one_prefix_entry()?.is_some() {
            evicted_any = true;
        }
        self.latest_prefixes.clear();
        if evicted_any {
            self.kv_events.record_cleared();
        }
        Ok(())
    }

    pub fn prefix_metrics(&self) -> Option<PrefixCacheMetrics> {
        self.prefix_cache.as_ref().map(|cache| PrefixCacheMetrics {
            entries: cache.len() as u64,
            hits: cache.hits(),
            misses: cache.misses(),
            evictions: cache.evictions(),
            reclaimed_blocks: self.prefix_reclaimed_blocks,
            reclaimed_slabs: self.prefix_reclaimed_slabs,
        })
    }

    pub fn prefix_alignment(&self) -> Option<u32> {
        self.prefix_cache.as_ref().map(PrefixCache::alignment)
    }

    /// Idle physical ownership is reclaimable even before any logical progress.
    pub(crate) fn reclaimable(&self, state: &RequestPages) -> bool {
        state.groups().iter().any(|group| !group.pages().is_empty())
            && self.pool.validate_request_idle(state).is_ok()
    }

    /// Drop resident KV while retaining the request's allocator identity.
    pub fn reset(&mut self, state: &mut RequestPages) -> Result<(), CachePoolError> {
        self.pool.validate_request_idle(state)?;
        self.retire_state_auxiliary(state.sequence().get())?;
        if !self.state_demands.is_empty() {
            self.state_resources
                .insert(state.sequence().get(), StateResources::new(None));
        }
        if self.is_full_history() {
            self.latest_prefixes.remove(&state.sequence().get());
        }
        self.pool.clear_request(state)
    }

    /// Accumulate admission demand, crediting only pages physically shared by
    /// the selected requests. Merely equal token prefixes receive no credit.
    pub(crate) fn admission_estimate(&self) -> AdmissionEstimate<'_> {
        AdmissionEstimate {
            layout: &self.layout,
            blocks: vec![0; self.layout.groups().len()],
            occupied_parents: vec![HashSet::new(); self.layout.groups().len()],
            shared: HashSet::new(),
        }
    }

    pub fn retire(&mut self, state: RequestPages) -> Result<(), RetireRequestFailure> {
        if let Err(error) = self
            .pool
            .validate_request(&state)
            .and_then(|()| self.retire_state_auxiliary(state.sequence().get()))
        {
            return Err(RetireRequestFailure {
                error,
                request: state,
            });
        }
        if let Some(cache) = &mut self.prefix_cache {
            if let Some((hash, _)) = self.latest_prefixes.remove(&state.sequence().get()) {
                cache.retain(hash);
            }
            cache.finish_request(state.sequence().get());
        }
        self.pool.retire_request(state)
    }

    fn retire_state_auxiliary(&mut self, request_id: u64) -> Result<(), CachePoolError> {
        if let Some(state) = self.state_resources.remove(&request_id) {
            for owner in state
                .restore
                .into_iter()
                .chain(state.snapshots.into_iter().map(|slot| slot.owner))
            {
                self.pool
                    .retire_request(owner)
                    .map_err(|failure| failure.error)?;
            }
        }
        Ok(())
    }

    fn clear_drained_snapshots(&mut self) -> Result<(), CachePoolError> {
        for state in self.state_resources.values_mut() {
            for snapshot in state.snapshots.drain(..) {
                self.pool
                    .retire_request(snapshot.owner)
                    .map_err(|failure| failure.error)?;
            }
            if !state.pending
                && let Some(restore) = state.restore.take()
            {
                self.pool
                    .retire_request(restore)
                    .map_err(|failure| failure.error)?;
            }
        }
        Ok(())
    }

    pub(crate) fn finish_state_initialization(
        &mut self,
        request_ids: impl IntoIterator<Item = u64>,
    ) {
        for id in request_ids {
            if let Some(state) = self.state_resources.get_mut(&id) {
                state.pending = false;
            }
        }
    }

    pub(crate) fn accept_state_checkpoints(
        &mut self,
        progress: impl IntoIterator<Item = (u64, u32, u32, bool)>,
        checkpoints: &[u64],
    ) -> Result<(), PagedKvError> {
        if checkpoints.is_empty() {
            return Ok(());
        }
        let ids: HashSet<_> = checkpoints.iter().copied().collect();
        if ids.len() != checkpoints.len() {
            return Err(Self::invalid("duplicate state checkpoint receipt"));
        }
        let mut accepted = Vec::with_capacity(ids.len());
        for (request_id, physical, visible, terminal) in progress {
            if let Some(state) = self.state_resources.get(&request_id) {
                for (index, snapshot) in state.snapshots.iter().enumerate() {
                    if !ids.contains(&snapshot.id) {
                        continue;
                    }
                    if snapshot.ready || (!terminal && snapshot.prefix_length > physical) {
                        return Err(Self::invalid(
                            "state checkpoint does not match the accepted cache prefix",
                        ));
                    }
                    accepted.push((
                        request_id,
                        index,
                        !terminal && snapshot.prefix_length <= visible,
                    ));
                }
            }
        }
        if accepted.len() != ids.len() {
            return Err(Self::invalid(
                "unknown state checkpoint reservation or different cohort",
            ));
        }
        // Authenticate the complete report before publishing any ready flag.
        for (request_id, index, ready) in accepted {
            self.state_resources.get_mut(&request_id).unwrap().snapshots[index].ready = ready;
        }
        Ok(())
    }

    pub(crate) fn publish_ready_prefixes(
        &mut self,
        state: &mut RequestPages,
        key: &PrefixKey<'_>,
        resident_tokens: u32,
        atomic_prefill_spans: &[(u32, u32)],
    ) -> Result<(), CachePoolError> {
        if self.state_demands.is_empty() {
            self.publish_prefix_within(state, key, resident_tokens, atomic_prefill_spans)?;
        } else {
            while let Some((id, length)) = self
                .state_resources
                .get(&state.sequence().get())
                .and_then(|resources| {
                    resources
                        .snapshots
                        .iter()
                        .find(|slot| slot.ready && slot.prefix_length <= resident_tokens)
                        .map(|slot| (slot.id, slot.prefix_length))
                })
            {
                self.publish_state_prefix(
                    state,
                    id,
                    &key.prefix(length as usize),
                    resident_tokens,
                )?;
            }
        }
        Ok(())
    }

    fn publish_state_prefix(
        &mut self,
        state: &mut RequestPages,
        reservation_id: u64,
        key: &PrefixKey<'_>,
        resident_tokens: u32,
    ) -> Result<(), CachePoolError> {
        let snapshot = self
            .state_resources
            .get_mut(&state.sequence().get())
            .and_then(|state| {
                state
                    .snapshots
                    .iter_mut()
                    .find(|slot| slot.id == reservation_id && slot.ready)
            })
            .ok_or(CachePoolError::StaleHandle)?;
        if key.len() != snapshot.prefix_length as usize {
            return Err(CachePoolError::StaleHandle);
        }
        if self
            .layout
            .groups()
            .iter()
            .zip(state.groups())
            .any(|(group, table)| {
                let Some(window) = group.read_window_tokens() else {
                    return false;
                };
                let first_read = snapshot
                    .prefix_length
                    .saturating_sub(window.get().saturating_sub(1))
                    / group.block_tokens();
                let last_write =
                    snapshot.history_write_end.saturating_sub(1) / group.block_tokens();
                if last_write.saturating_sub(first_read)
                    >= group.window_resident_blocks().unwrap().get()
                {
                    return true;
                }
                let block_tokens = group.block_tokens().get();
                !resident_tokens.is_multiple_of(block_tokens)
                    && page_index(*group, table.pages().len(), resident_tokens / block_tokens)
                        .is_some_and(|slot| {
                            slot < group.active_blocks(snapshot.prefix_length).1 as usize
                        })
            })
        {
            // A wide speculative/continuation lease may overwrite old ring
            // pages or leave live post-prefix tokens in a partial ring block
            // that sharing would freeze read-only. Publish only when both the
            // checkpoint's read window and any live partial tail block survive.
            snapshot.ready = false;
            return Ok(());
        }
        let history_demands: Vec<_> = self
            .layout
            .groups()
            .iter()
            .enumerate()
            .map(|(index, group)| {
                GroupDemand::new(
                    GroupId::new(index as u32),
                    if group.is_recurrent() {
                        0
                    } else {
                        group.active_blocks(snapshot.prefix_length).1 as usize
                    },
                )
            })
            .collect();
        let history = self.pool.share_request_prefix(state, &history_demands)?;
        let copied = self
            .pool
            .share_request_prefix(&mut snapshot.owner, &self.state_demands)?;
        let pages = self
            .pool
            .combine_state_snapshots(history, copied, &self.state_groups)?;
        snapshot.ready = false;
        self.cache_prefix(state.sequence().get(), pages, key)
    }

    fn demands(&self, context: u32) -> Vec<GroupDemand> {
        self.layout
            .groups()
            .iter()
            .copied()
            .enumerate()
            .map(|(index, group)| {
                let (_, blocks) = group.active_blocks(context);
                GroupDemand::new(GroupId::new(index as u32), blocks as usize)
            })
            .collect()
    }

    pub fn release(&mut self, lease: WriterAccessLease) {
        assert!(self.batch_active, "released a nonexistent KV batch");
        self.pool.release_writer_access(lease);
        self.batch_active = false;
    }

    fn invalid(message: impl Into<String>) -> PagedKvError {
        PagedKvError::Invalid(message.into())
    }

    pub fn acquire(
        &mut self,
        requests: &[RequestResourceRef<'_>],
        steps: &[SequenceStep],
        decode_write_lookahead: u32,
    ) -> Result<PagedKvBatch, PagedKvError> {
        if self.batch_active {
            return Err(Self::invalid(
                "cannot acquire a KV batch before the current batch is released",
            ));
        }
        self.clear_drained_snapshots()?;
        if requests.is_empty() || requests.len() != steps.len() {
            return Err(Self::invalid(
                "KV requests and steps must have equal nonzero lengths",
            ));
        }
        for step in steps {
            let post_length = step
                .token_end()
                .ok_or_else(|| Self::invalid("scheduled token range overflows u32"))?;
            let leased_length = post_length
                .checked_add(if step.phase == crate::Phase::Decode {
                    decode_write_lookahead
                } else {
                    0
                })
                .ok_or_else(|| Self::invalid("decode cache write lookahead overflows u32"))?;
            self.validate_write_span(step.token_start(), leased_length)?;
        }
        for request in requests {
            self.pool.validate_request(request.state)?;
            if request.state.sequence().get() != request.request_id.get() {
                return Err(Self::invalid(format!(
                    "request {} cache pages belong to sequence {}",
                    request.request_id.get(),
                    request.state.sequence().get()
                )));
            }
            if request.state.groups().len() != self.layout.groups().len() {
                return Err(Self::invalid(format!(
                    "request {} has the wrong cache group count",
                    request.request_id.get()
                )));
            }
            for (index, table) in request.state.groups().iter().enumerate() {
                if table.group() != GroupId::new(index as u32) {
                    return Err(Self::invalid(format!(
                        "request {} cache groups are out of order",
                        request.request_id.get()
                    )));
                }
            }
        }
        self.reserve_state_snapshots(requests, steps, decode_write_lookahead)?;

        let append_count = steps
            .iter()
            .map(|step| step.token_count().get() as usize)
            .sum();
        let mut groups = Vec::with_capacity(self.layout.groups().len());
        let mut claims = Vec::<PageAccessClaim>::new();
        let mut shared_reads = HashSet::new();
        for (group_index, group) in self.layout.groups().iter().copied().enumerate() {
            let mut indptr = Vec::with_capacity(requests.len() + 1);
            let mut block_slab_ids = Vec::new();
            let mut block_slotnums = Vec::new();
            let mut first_blocks = Vec::with_capacity(requests.len());
            let mut append_slab_ids = Vec::with_capacity(append_count);
            let mut append_slotnums = Vec::with_capacity(append_count);
            let mut append_offsets = Vec::with_capacity(append_count);
            let mut state_plan = group.is_recurrent().then(|| StatePlan {
                restore_copies: Vec::new(),
                checkpoint_slots: Vec::new(),
            });
            indptr.push(0);

            for (row, (request, step)) in requests.iter().zip(steps).enumerate() {
                let table = &request.state.groups()[group_index];
                let post_length = step
                    .token_end()
                    .ok_or_else(|| Self::invalid("scheduled token range overflows u32"))?;
                let leased_length = if step.phase == crate::Phase::Decode {
                    post_length
                        .checked_add(decode_write_lookahead)
                        .ok_or_else(|| {
                            Self::invalid("decode cache write lookahead overflows u32")
                        })?
                } else {
                    post_length
                };
                let (first, count) = group.active_blocks(leased_length);
                if count as usize > table.pages().len() {
                    return Err(Self::invalid(format!(
                        "request {} cache group {group_index} needs {count} blocks but reserved {}",
                        request.request_id.get(),
                        table.pages().len()
                    )));
                }
                first_blocks.push(first);
                for logical in first..first + count {
                    let page = page_for(group, table.pages(), logical).ok_or_else(|| {
                        Self::invalid(format!(
                            "request {} cache group {group_index} is missing logical block {logical}",
                            request.request_id.get()
                        ))
                    })?;
                    let (slab_id, slotnum) = self.pool.physical_address(page.handle())?;
                    block_slab_ids.push(slab_id);
                    block_slotnums.push(slotnum);
                    // Every request was authenticated above. A shared prefix
                    // needs one read pin for the batch, even when hundreds of
                    // rows expose that same history in their device tables.
                    // Keep every write claim so conflicting writers still fail
                    // the pool's transactional duplicate check.
                    if page.is_writable() || shared_reads.insert((slab_id, slotnum)) {
                        claims.push(request.state.access_claim(page));
                    }
                }
                indptr.push(
                    u32::try_from(block_slab_ids.len()).map_err(|_| {
                        Self::invalid("cache block table exceeds the u32 CSR range")
                    })?,
                );
                if let Some(state) = &mut state_plan {
                    let resources = &self.state_resources[&request.request_id.get()];
                    if resources.pending {
                        let source = if let Some(owner) = &resources.restore {
                            let page = &owner.groups()[group_index].pages()[0];
                            let source = self.pool.physical_address(page.handle())?;
                            if shared_reads.insert(source) {
                                claims.push(owner.access_claim(page));
                            }
                            source
                        } else {
                            (0, 0)
                        };
                        state.restore_copies.push(StateCopy {
                            row: row as u32,
                            source_slab_id: source.0,
                            source_slotnum: source.1,
                        });
                    }
                    for snapshot in &resources.snapshots {
                        let page = &snapshot.owner.groups()[group_index].pages()[0];
                        let (destination_slab_id, destination_slotnum) =
                            self.pool.physical_address(page.handle())?;
                        claims.push(snapshot.owner.access_claim(page));
                        state.checkpoint_slots.push(StateCheckpointSlot {
                            reservation_id: snapshot.id,
                            row: row as u32,
                            prefix_length: snapshot.prefix_length,
                            destination_slab_id,
                            destination_slotnum,
                        });
                    }
                }

                for position in step.token_start()..post_length {
                    let (logical, offset) = if group.is_recurrent() {
                        (0, 0)
                    } else {
                        (
                            position / group.block_tokens(),
                            position % group.block_tokens(),
                        )
                    };
                    let relative = logical.checked_sub(first).filter(|&index| index < count)
                        .ok_or_else(|| Self::invalid(format!(
                            "request {} cache group {group_index} is missing logical block {logical}",
                            request.request_id.get()
                        )))?;
                    let address = indptr[row] as usize + relative as usize;
                    append_slab_ids.push(block_slab_ids[address]);
                    append_slotnums.push(block_slotnums[address]);
                    append_offsets.push(offset);
                }
            }
            let plan = KvGroupPlan {
                group_index: group_index as u32,
                blocks_per_slab: group.blocks_per_slab().get(),
                blocks: Arc::new(KvBlockTable {
                    block_indptr: indptr,
                    block_slab_ids,
                    block_slotnums,
                    block_table_start_indices: first_blocks,
                }),
                append_slab_ids,
                append_slotnums,
                append_block_offsets: append_offsets,
                state: state_plan,
            };
            plan.validate()?;
            groups.push(plan);
        }

        let lease = self.pool.acquire_writer_access(claims)?;
        self.batch_active = true;
        Ok(PagedKvBatch { groups, lease })
    }

    fn reserve_state_snapshots(
        &mut self,
        requests: &[RequestResourceRef<'_>],
        steps: &[SequenceStep],
        lookahead: u32,
    ) -> Result<(), PagedKvError> {
        let Some(alignment) = self.prefix_alignment() else {
            return Ok(());
        };
        if self.state_demands.is_empty() {
            return Ok(());
        }
        for (request, step) in requests.iter().zip(steps) {
            let end = step
                .token_end()
                .ok_or_else(|| Self::invalid("state checkpoint range overflow"))?;
            let history_write_end = end
                .checked_add(if step.phase == crate::Phase::Decode {
                    lookahead
                } else {
                    0
                })
                .ok_or_else(|| Self::invalid("state checkpoint range overflow"))?;
            let first = if step.phase == crate::Phase::Prefill {
                if !end.is_multiple_of(alignment) {
                    continue;
                }
                u64::from(end)
            } else {
                (u64::from(step.token_start()) / u64::from(alignment) + 1) * u64::from(alignment)
            };
            let snapshots = &mut self
                .state_resources
                .get_mut(&request.request_id.get())
                .unwrap()
                .snapshots;
            for prefix_length in (0..2)
                .map(|index| first + index * u64::from(alignment))
                .take_while(|&length| length <= u64::from(history_write_end))
            {
                let Some(id) = self.last_snapshot_id.checked_add(1) else {
                    break;
                };
                let owner = match self
                    .pool
                    .allocate_request(request.state.sequence(), &self.state_demands)
                {
                    Ok(owner) => owner,
                    // Snapshot caching is optional and cannot evict live work.
                    Err(
                        CachePoolError::InsufficientCapacity { .. }
                        | CachePoolError::MetadataAllocation
                        | CachePoolError::WriterIdExhausted,
                    ) => break,
                    Err(error) => return Err(error.into()),
                };
                self.last_snapshot_id = id;
                snapshots.push(StateSnapshotReservation {
                    id,
                    prefix_length: prefix_length as u32,
                    history_write_end,
                    owner,
                    ready: false,
                });
            }
        }
        Ok(())
    }
}

pub(crate) struct AdmissionEstimate<'a> {
    layout: &'a KvLayout,
    blocks: Vec<u64>,
    occupied_parents: Vec<HashSet<u32>>,
    shared: HashSet<PageHandle>,
}

impl AdmissionEstimate<'_> {
    pub(crate) fn include(
        &mut self,
        pages: Option<&RequestPages>,
        context: u32,
    ) -> Result<u64, CachePoolError> {
        let mut parents = 0u64;
        for (index, group) in self.layout.groups().iter().copied().enumerate() {
            let count = group.active_blocks(context).1;
            let mut added = u64::from(count);
            if let Some(pages) = pages {
                for page in pages.groups()[index].pages().iter().take(count as usize) {
                    self.occupied_parents[index].insert(page.handle().parent());
                    if group.retention() == KvRetention::FullContext
                        && !group.is_recurrent()
                        && !page.is_writable()
                        && !self.shared.insert(page.handle())
                    {
                        added -= 1;
                    }
                }
            }
            self.blocks[index] = self.blocks[index]
                .checked_add(added)
                .ok_or(CachePoolError::DemandOverflow)?;
            // Live pages cannot relocate to achieve the ideal packing. Their
            // parent identities provide a floor even for fragmented prefixes.
            let group_parents = self.blocks[index]
                .div_ceil(u64::from(group.blocks_per_slab().get()))
                .max(self.occupied_parents[index].len() as u64);
            parents = parents
                .checked_add(group_parents)
                .ok_or(CachePoolError::DemandOverflow)?;
        }
        Ok(parents)
    }
}

impl Drop for PagedKvResources {
    fn drop(&mut self) {
        for mut job in self.jobs.drain(..) {
            if job.0.poll(true).is_none() {
                std::mem::forget(job);
            }
        }
    }
}

fn prefix_alignment(layout: &KvLayout) -> Result<u32, CachePoolError> {
    layout.groups().iter().try_fold(1u32, |alignment, group| {
        lcm(alignment, group.block_tokens().get())
    })
}

fn lcm(left: u32, right: u32) -> Result<u32, CachePoolError> {
    let (mut a, mut b) = (left, right);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    left.checked_mul(right / a)
        .ok_or(CachePoolError::DemandOverflow)
}

/// One request owner selected for a cache batch.
#[derive(Clone, Copy, Debug)]
pub struct RequestResourceRef<'a> {
    pub request_id: RequestId,
    pub state: &'a RequestPages,
}

/// Frozen executor tables and the writer lease keeping their pages valid.
#[derive(Debug)]
#[must_use = "KV batch access must be released or quarantined"]
pub struct PagedKvBatch {
    pub groups: Vec<KvGroupPlan>,
    pub lease: WriterAccessLease,
}

#[derive(Debug, thiserror::Error)]
pub enum PagedKvError {
    #[error(transparent)]
    Cache(#[from] CachePoolError),
    #[error("{0}")]
    Invalid(String),
}

impl From<KvPlanError> for PagedKvError {
    fn from(error: KvPlanError) -> Self {
        Self::Invalid(error.to_string())
    }
}

fn page_for<R>(group: KvGroupLayout, pages: &[R], logical: u32) -> Option<&R> {
    page_index(group, pages.len(), logical).and_then(|index| pages.get(index))
}

fn page_index(group: KvGroupLayout, page_count: usize, logical: u32) -> Option<usize> {
    if page_count == 0 {
        return None;
    }
    if group.is_recurrent() {
        return Some(0);
    }
    let logical = logical as usize;
    let index = if matches!(group.retention(), KvRetention::SlidingWindow { .. }) {
        logical % page_count
    } else {
        logical
    };
    (index < page_count).then_some(index)
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroU64};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use crate::{Phase, TokenRange};

    use super::*;

    fn key(tokens: &[u32]) -> PrefixKey<'_> {
        PrefixKey::new(tokens, &[])
    }

    #[derive(Clone, Debug, Default)]
    struct HeldStorage(Arc<AtomicBool>, Arc<Mutex<Vec<PrefixStorageGroup>>>);
    impl PrefixStorageOperation for HeldStorage {
        fn poll(&mut self, _: bool) -> Option<u32> {
            self.0.load(Ordering::Acquire).then_some(1)
        }
    }
    impl PrefixStorage for HeldStorage {
        fn lookup(&mut self, _: &PrefixKey<'_>, _: u32) -> StorageOp {
            unreachable!("the test only exports checkpoints")
        }
        fn transfer(
            &mut self,
            _: &PrefixKey<'_>,
            groups: &[PrefixStorageGroup],
            load: bool,
        ) -> StorageOp {
            assert!(!load);
            *self.1.lock().unwrap() = groups.to_vec();
            Box::new(self.clone())
        }
    }

    #[test]
    fn pending_storage_retains_only_live_window_pages_through_recycling() {
        for (capacity, length, read, first, held) in [
            (96, 4096, Some(128), 31, 33),  // A full snapshot held 64 parents.
            (192, 8576, Some(129), 65, 69), // Live WINDOW slots wrap across 65/0.
            (192, 8576, None, 1, 133),      // Unspecified read window keeps all pages.
        ] {
            let retention = KvRetention::SlidingWindow {
                tokens: NonZeroU32::new(8319).unwrap(),
            };
            let mut window = KvGroupLayout::new(128, 1, retention).unwrap();
            if let Some(read) = read {
                window = window.with_read_window_tokens(read).unwrap();
            }
            let history = KvGroupLayout::new(128, 1, KvRetention::FullContext).unwrap();
            let layout = KvLayout::new(capacity, vec![history, window]).unwrap();
            let mut r = PagedKvResources::with_prefix_cache(layout).unwrap();
            r.set_prefix_cache_policy(256, 128).unwrap();
            let store = HeldStorage::default();
            r.storage = Some((
                Box::new(store.clone()),
                NonZeroUsize::new(1).unwrap(),
                PrefixStoragePolicy::WriteThrough,
            ));
            let id = RequestId::new(NonZeroU64::new(1).unwrap());
            let mut request = r.attach(id, length).unwrap();
            let original = request.groups()[1].pages();
            let expected = (first..length / 128)
                .map(|i| {
                    let index = i as usize % original.len();
                    r.pool.physical_address(original[index].handle()).unwrap()
                })
                .collect::<Vec<_>>();
            assert!(
                r.publish_prefix(&mut request, &key(&vec![7; length as usize]), length)
                    .unwrap()
            );
            {
                let groups = store.1.lock().unwrap();
                assert_eq!(groups[0].1.len(), (length / 128) as usize);
                assert_eq!(groups[1], (first, expected));
            }
            let owner = r.jobs[0].3.as_mut().unwrap();
            let claim = owner.access_claim(&owner.groups()[0].pages()[0]);
            let reader = r.pool.acquire_writer_access(vec![claim]).unwrap();
            // A malformed later mask cannot release the earlier valid group.
            let mut live = Vec::new();
            let mut masks = Vec::new();
            for group in owner.groups() {
                live.extend(group.pages().iter().map(|p| p.handle()));
                masks.push(vec![false; group.pages().len()]);
            }
            masks[1].push(true);
            assert_eq!(
                r.pool.retain_shared_request_pages(owner, &masks),
                Err(CachePoolError::StaleHandle)
            );
            masks[1].pop();
            for mask in &mut masks {
                mask.fill(true);
            }
            r.pool.retain_shared_request_pages(owner, &masks).unwrap();
            r.retire(request).unwrap();
            r.clear_prefix_cache().unwrap();
            assert_eq!(r.metrics().occupied_slabs, held);
            // Allocate every released guard while the source remains in flight.
            let demands = [
                GroupDemand::new(GroupId::new(0), (capacity - held) as usize),
                GroupDemand::new(GroupId::new(1), 0),
            ];
            let sequence = SequenceId::new(2);
            let filler = r.pool.allocate_request(sequence, &demands).unwrap();
            assert_eq!(r.metrics().occupied_slabs, capacity);
            r.poll_storage(false, |_, _, pages| pages).unwrap();
            assert_eq!(r.jobs.len(), 1);
            assert!(
                live.iter()
                    .all(|&handle| r.pool.physical_address(handle).is_ok())
            );
            store.0.store(true, Ordering::Release);
            r.poll_storage(false, |_, _, pages| pages).unwrap();
            assert!(r.pool.physical_address(live[0]).is_ok());
            assert_eq!(r.metrics().occupied_slabs, capacity - held + 1);
            r.pool.release_writer_access(reader);
            assert!(
                live.iter()
                    .all(|&handle| r.pool.physical_address(handle).is_err())
            );
            r.pool.retire_request(filler).unwrap();
            assert_eq!(r.pool.free_parent_count(), capacity as usize);
        }
    }

    #[test]
    fn ancestor_eviction_counts_no_reclaimed_storage_until_the_last_checkpoint() {
        let layout = KvLayout::new(
            2,
            vec![KvGroupLayout::new(2, 2, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        resources.set_prefix_cache_policy(256, 2).unwrap();
        let mut request = resources.attach(id, 0).unwrap();
        resources.ensure_context(&mut request, 0, 2).unwrap();
        resources
            .publish_prefix(&mut request, &key(&[1, 2]), 2)
            .unwrap();
        resources.ensure_context(&mut request, 2, 4).unwrap();
        resources
            .publish_prefix(&mut request, &key(&[1, 2, 3, 4]), 4)
            .unwrap();
        assert_eq!(resources.metrics().groups[0].reclaimable_blocks, 0);
        resources.retire(request).unwrap();

        let cached = resources.metrics();
        assert_eq!(cached.reclaimable_slabs, 1);
        assert_eq!(cached.groups[0].reclaimable_blocks, 2);
        assert!(resources.evict_one_prefix().unwrap());
        let ancestor = resources.metrics();
        assert_eq!(ancestor.groups[0].occupied_blocks, 2);
        assert_eq!(ancestor.prefix.unwrap().reclaimed_blocks, 0);

        assert!(resources.evict_one_prefix().unwrap());
        let empty = resources.metrics();
        assert_eq!(empty.free_slabs, 2);
        assert_eq!(empty.prefix.unwrap().reclaimed_blocks, 2);
        assert_eq!(empty.prefix.unwrap().reclaimed_slabs, 1);
    }

    #[test]
    fn layout_estimate_matches_fresh_pool_allocation() {
        let layout = KvLayout::new(
            20,
            vec![
                KvGroupLayout::new(4, 2, KvRetention::FullContext).unwrap(),
                KvGroupLayout::new(
                    4,
                    4,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(5).unwrap(),
                    },
                )
                .unwrap(),
                KvGroupLayout::new_with_family(
                    8,
                    2,
                    KvRetention::FullContext,
                    super::super::kv::KvGroupFamily::State,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let contexts = [0, 1, 4, 5, 17];
        let expected = layout.estimated_parent_count(&contexts).unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        assert_eq!(
            resources.layout.estimated_parent_count(&contexts).unwrap(),
            expected
        );
        let states: Vec<_> = contexts
            .into_iter()
            .enumerate()
            .map(|(index, context)| {
                resources
                    .attach(
                        RequestId::new(NonZeroU64::new(index as u64 + 1).unwrap()),
                        context,
                    )
                    .unwrap()
            })
            .collect();
        assert_eq!(
            u64::from(resources.parent_capacity()) - resources.pool().free_parent_count() as u64,
            expected
        );
        for state in states {
            resources.retire(state).unwrap();
        }
        assert_eq!(resources.pool().free_parent_count(), 20);
    }

    #[test]
    fn admission_preserves_fragmented_shared_prefix_parents() {
        let layout = KvLayout::new(
            8,
            vec![
                KvGroupLayout::new(1, 8, KvRetention::FullContext).unwrap(),
                KvGroupLayout::new(8, 1, KvRetention::FullContext).unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let id = |value| RequestId::new(NonZeroU64::new(value).unwrap());
        let demands = |blocks| {
            [
                GroupDemand::new(GroupId::new(0), blocks),
                GroupDemand::new(GroupId::new(1), 0),
            ]
        };
        let mut seed = resources.attach(id(1), 0).unwrap();
        let mut fillers = Vec::new();
        for blocks in 1..=3 {
            resources
                .pool
                .grow_request(&mut seed, &demands(blocks))
                .unwrap();
            // Fill each parent before growing the prefix into another parent.
            let mut filler = resources.attach(id(10 + blocks as u64), 0).unwrap();
            resources
                .pool
                .grow_request(&mut filler, &demands(7))
                .unwrap();
            fillers.push(filler);
        }
        let prefix = resources
            .pool
            .share_request_prefix(&mut seed, &demands(3))
            .unwrap();
        for filler in fillers {
            resources.retire(filler).unwrap();
        }
        resources.retire(seed).unwrap();

        let mut requests = Vec::new();
        for index in 0..2 {
            let mut request = resources.attach(id(20 + index), 0).unwrap();
            resources
                .pool
                .attach_shared_prefix(&mut request, &prefix)
                .unwrap();
            resources.ensure_context(&mut request, 3, 4).unwrap();
            requests.push(request);
        }
        let mut estimate = resources.admission_estimate();
        assert_eq!(estimate.include(Some(&requests[0]), 4).unwrap(), 4);
        assert_eq!(estimate.include(Some(&requests[1]), 4).unwrap(), 5);
        // Three immutable child handles count once, but pin three parents.
        // Each request also owns one private child and a second-group parent.
        assert_eq!(estimate.blocks, [5, 2]);
        assert_eq!(resources.layout.estimated_parent_count(&[4, 4]).unwrap(), 3);
        assert_eq!(8 - resources.pool().free_parent_count(), 5);
        drop(estimate);
        for request in requests {
            resources.retire(request).unwrap();
        }
        resources.pool.retire_cached_prefix(prefix).unwrap();
        assert_eq!(resources.pool().free_parent_count(), 8);
    }

    #[test]
    fn full_and_sliding_groups_share_one_current_batch_lease() {
        let layout = KvLayout::new(
            8,
            vec![
                KvGroupLayout::new(4, 1, KvRetention::FullContext).unwrap(),
                KvGroupLayout::new(
                    2,
                    2,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(7).unwrap(),
                    },
                )
                .unwrap()
                .with_read_window_tokens(4)
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let state = resources.attach(id, 12).unwrap();
        let step = SequenceStep {
            phase: Phase::Prefill,
            tokens: TokenRange {
                start: 0,
                count: NonZeroU32::new(4).unwrap(),
            },
            sample: false,
        };
        let requests = [RequestResourceRef {
            request_id: id,
            state: &state,
        }];
        let access = resources.acquire(&requests, &[step], 0).unwrap();
        assert_eq!(access.groups.len(), 2);
        assert!(resources.acquire(&requests, &[step], 0).is_err());
        resources.release(access.lease);
        resources.retire(state).unwrap();
    }

    #[test]
    fn optional_growth_matches_exclusive_window_reuse_after_snapshot_eviction() {
        let layout = KvLayout::new(
            2,
            vec![
                KvGroupLayout::new(
                    1,
                    1,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(2).unwrap(),
                    },
                )
                .unwrap()
                .with_read_window_tokens(1)
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let mut source = resources
            .attach(RequestId::new(NonZeroU64::new(1).unwrap()), 0)
            .unwrap();
        resources.ensure_context(&mut source, 0, 2).unwrap();
        resources
            .publish_prefix(&mut source, &key(&[1, 2]), 2)
            .unwrap();
        let mut peer = resources
            .attach(RequestId::new(NonZeroU64::new(2).unwrap()), 0)
            .unwrap();
        assert_eq!(
            resources
                .restore_prefix(&mut peer, &key(&[1, 2, 3]))
                .unwrap(),
            2
        );
        resources.clear_prefix_cache().unwrap();
        let handles = source.groups()[0]
            .pages()
            .iter()
            .map(|page| page.handle())
            .collect::<Vec<_>>();
        assert!(!resources.can_ensure_contexts(&[(&source, 2, 4)]).unwrap());
        assert!(matches!(
            resources.ensure_context(&mut source, 2, 4),
            Err(CachePoolError::InsufficientCapacity { .. })
        ));
        resources.retire(peer).unwrap();
        assert!(resources.can_ensure_contexts(&[(&source, 2, 4)]).unwrap());
        assert!(
            source.groups()[0]
                .pages()
                .iter()
                .all(|page| !page.is_writable())
        );
        resources.ensure_context(&mut source, 2, 4).unwrap();
        assert_eq!(
            source.groups()[0]
                .pages()
                .iter()
                .map(|page| page.handle())
                .collect::<Vec<_>>(),
            handles
        );
        assert!(
            source.groups()[0]
                .pages()
                .iter()
                .all(|page| page.is_writable())
        );
        resources.retire(source).unwrap();
        assert_eq!(resources.pool().free_parent_count(), 2);
    }

    #[test]
    fn optional_growth_checks_busy_ownership_even_with_free_parents() {
        let layout = KvLayout::new(
            8,
            vec![KvGroupLayout::new(1, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let mut state = resources
            .attach(RequestId::new(NonZeroU64::new(1).unwrap()), 0)
            .unwrap();
        assert!(!resources.reclaimable(&state));
        resources.ensure_context(&mut state, 0, 1).unwrap();
        assert!(resources.reclaimable(&state));
        let claims = state
            .groups()
            .iter()
            .flat_map(|group| group.pages())
            .map(|page| state.access_claim(page))
            .collect();
        let lease = resources.pool.acquire_writer_access(claims).unwrap();
        assert!(!resources.reclaimable(&state));
        assert!(matches!(
            resources.can_ensure_contexts(&[(&state, 1, 2)]),
            Err(CachePoolError::AccessConflict)
        ));
        assert!(matches!(
            resources.ensure_context(&mut state, 1, 2),
            Err(CachePoolError::AccessConflict)
        ));
        resources.pool.release_writer_access(lease);
        assert!(resources.reclaimable(&state));
        assert!(resources.can_ensure_contexts(&[(&state, 1, 2)]).unwrap());
        resources.ensure_context(&mut state, 1, 2).unwrap();
        resources.retire(state).unwrap();
        assert_eq!(resources.pool().free_parent_count(), 8);
    }

    #[test]
    fn prefix_eviction_recycles_window_pages_when_live_history_fills_the_pool() {
        let layout = KvLayout::new(
            6,
            vec![
                KvGroupLayout::new(1, 1, KvRetention::FullContext).unwrap(),
                KvGroupLayout::new(
                    1,
                    1,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(2).unwrap(),
                    },
                )
                .unwrap()
                .with_read_window_tokens(1)
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let mut state = resources
            .attach(RequestId::new(NonZeroU64::new(1).unwrap()), 0)
            .unwrap();
        resources.ensure_context(&mut state, 0, 2).unwrap();
        assert!(
            resources
                .publish_prefix(&mut state, &key(&[1, 2]), 2)
                .unwrap()
        );
        let window = state.groups()[1]
            .pages()
            .iter()
            .map(|page| page.handle())
            .collect::<Vec<_>>();
        resources.ensure_context(&mut state, 2, 4).unwrap();
        assert_eq!(resources.pool().free_parent_count(), 0);
        assert_eq!(
            state.groups()[1]
                .pages()
                .iter()
                .map(|page| page.handle())
                .collect::<Vec<_>>(),
            window
        );
        assert!(
            state.groups()[1]
                .pages()
                .iter()
                .all(|page| page.is_writable())
        );
        resources.retire(state).unwrap();
        resources.clear_prefix_cache().unwrap();
        assert_eq!(resources.pool().free_parent_count(), 6);
    }

    #[test]
    fn request_pages_grow_on_demand_and_reset_for_replay() {
        let layout = KvLayout::new(
            2,
            vec![KvGroupLayout::new(4, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut state = resources.attach(id, 0).unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 0);

        resources.ensure_context(&mut state, 0, 5).unwrap();
        assert_eq!(state.groups()[0].pages().len(), 2);
        assert_eq!(resources.pool().occupied_block_count(), 2);
        assert!(matches!(
            resources.ensure_context(&mut state, 5, 9),
            Err(CachePoolError::InsufficientCapacity { .. })
        ));
        assert_eq!(state.groups()[0].pages().len(), 2);

        resources.reset(&mut state).unwrap();
        assert!(state.groups()[0].pages().is_empty());
        assert_eq!(resources.pool().occupied_block_count(), 0);
        resources.ensure_context(&mut state, 0, 4).unwrap();
        assert_eq!(state.groups()[0].pages().len(), 1);
        resources.retire(state).unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 0);
    }

    #[test]
    fn decode_write_lookahead_is_leased_but_not_reported_as_input_append() {
        let layout = KvLayout::new(
            2,
            vec![KvGroupLayout::new(4, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut state = resources.attach(id, 0).unwrap();
        resources.ensure_context(&mut state, 4, 8).unwrap();
        let step = SequenceStep {
            phase: Phase::Decode,
            tokens: TokenRange {
                start: 4,
                count: NonZeroU32::new(1).unwrap(),
            },
            sample: true,
        };
        let access = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: id,
                    state: &state,
                }],
                &[step],
                3,
            )
            .unwrap();
        let group = &access.groups[0];
        assert_eq!(group.block_slab_ids.len(), 2);
        assert_eq!(group.block_slotnums.len(), 2);
        assert_eq!(group.append_slab_ids, vec![group.block_slab_ids[1]]);
        assert_eq!(group.append_slotnums, vec![group.block_slotnums[1]]);
        assert_eq!(group.append_block_offsets, vec![0]);
        resources.release(access.lease);
        resources.retire(state).unwrap();
    }

    #[test]
    fn immutable_history_prefix_is_shared_and_suffix_stays_writable() {
        let layout = KvLayout::new(
            4,
            vec![KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let first_id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut first = resources.attach(first_id, 0).unwrap();
        resources.ensure_context(&mut first, 0, 4).unwrap();
        let write = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: first_id,
                    state: &first,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 0,
                        count: NonZeroU32::new(4).unwrap(),
                    },
                    sample: false,
                }],
                0,
            )
            .unwrap();
        resources.release(write.lease);
        assert!(
            resources
                .publish_prefix(&mut first, &key(&[10, 11, 12, 13]), 4)
                .unwrap()
        );

        let second_id = RequestId::new(NonZeroU64::new(2).unwrap());
        let mut second = resources.attach(second_id, 0).unwrap();
        assert_eq!(
            resources
                .restore_prefix(&mut second, &key(&[10, 11, 12, 13, 14]))
                .unwrap(),
            4
        );
        assert_eq!(resources.pool().occupied_block_count(), 2);
        resources.ensure_context(&mut second, 4, 5).unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 3);
        let access = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: second_id,
                    state: &second,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 4,
                        count: NonZeroU32::new(1).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        assert_eq!(access.groups[0].block_slab_ids.len(), 3);
        resources.release(access.lease);
        assert_eq!(
            resources.prefix_metrics(),
            Some(PrefixCacheMetrics {
                entries: 1,
                hits: 1,
                ..PrefixCacheMetrics::default()
            })
        );
        resources.retire(second).unwrap();
        resources.retire(first).unwrap();
    }

    #[test]
    fn shared_batch_read_claims_keep_all_tables_and_pin_retired_owners() {
        let layout = KvLayout::new(
            4,
            vec![KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let seed_id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut seed = resources.attach(seed_id, 0).unwrap();
        resources.ensure_context(&mut seed, 0, 4).unwrap();
        resources
            .publish_prefix(&mut seed, &key(&[10, 11, 12, 13]), 4)
            .unwrap();
        resources.retire(seed).unwrap();

        let mut owners = Vec::new();
        for value in 2..=3 {
            let id = RequestId::new(NonZeroU64::new(value).unwrap());
            let mut state = resources.attach(id, 0).unwrap();
            assert_eq!(
                resources
                    .restore_prefix(&mut state, &key(&[10, 11, 12, 13, 20]))
                    .unwrap(),
                4
            );
            resources.ensure_context(&mut state, 4, 5).unwrap();
            owners.push((id, state));
        }
        let steps = [SequenceStep {
            phase: Phase::Decode,
            tokens: TokenRange {
                start: 4,
                count: NonZeroU32::new(1).unwrap(),
            },
            sample: true,
        }; 2];
        let requests = owners
            .iter()
            .map(|(id, state)| RequestResourceRef {
                request_id: *id,
                state,
            })
            .collect::<Vec<_>>();
        let access = resources.acquire(&requests, &steps, 0).unwrap();
        assert_eq!(access.groups[0].block_indptr, [0, 3, 6]);
        let addresses = &access.groups[0].block_slab_ids;
        assert_eq!(&addresses[..2], &addresses[3..5]);
        assert_ne!(addresses[2], addresses[5]);
        assert_eq!(access.lease.len(), 4); // Two shared reads, two distinct writers.
        drop(requests);
        for (_, state) in owners {
            resources.retire(state).unwrap();
        }
        let pinned = resources.metrics();
        assert_eq!(pinned.reclaimable_slabs, 0);
        assert_eq!(pinned.groups[0].cached_blocks, 2);
        assert_eq!(pinned.groups[0].reclaimable_blocks, 0);
        assert_eq!(pinned.groups[0].pinned_blocks, 4);
        resources.clear_prefix_cache().unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 4);
        let evicted = resources.metrics();
        assert_eq!(evicted.groups[0].cached_blocks, 0);
        assert_eq!(evicted.groups[0].pinned_blocks, 4);
        assert_eq!(evicted.prefix.unwrap().reclaimed_blocks, 0);
        assert_eq!(evicted.prefix.unwrap().reclaimed_slabs, 0);
        resources.release(access.lease);
        assert_eq!(resources.pool().free_parent_count(), 4);
        assert_eq!(resources.metrics().groups[0].pinned_blocks, 0);
    }

    #[test]
    fn batch_shared_read_deduplication_never_hides_duplicate_writers() {
        let layout = KvLayout::new(
            1,
            vec![KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let state = resources.attach(id, 2).unwrap();
        let requests = [
            RequestResourceRef {
                request_id: id,
                state: &state,
            },
            RequestResourceRef {
                request_id: id,
                state: &state,
            },
        ];
        let steps = [SequenceStep {
            phase: Phase::Decode,
            tokens: TokenRange {
                start: 0,
                count: NonZeroU32::new(1).unwrap(),
            },
            sample: true,
        }; 2];
        assert!(matches!(
            resources.acquire(&requests, &steps, 0),
            Err(PagedKvError::Cache(CachePoolError::DuplicateAccessClaim))
        ));
        assert!(!resources.batch_active);
        resources.retire(state).unwrap();
        assert_eq!(resources.pool().free_parent_count(), 1);
    }

    #[test]
    fn shared_sliding_snapshot_is_copy_on_write_when_ring_advances() {
        let layout = KvLayout::new(
            5,
            vec![
                KvGroupLayout::new(
                    2,
                    1,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(4).unwrap(),
                    },
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let first_id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut first = resources.attach(first_id, 0).unwrap();
        for position in 0..6 {
            resources
                .ensure_context(&mut first, position, position + 1)
                .unwrap();
        }
        let write = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: first_id,
                    state: &first,
                }],
                &[SequenceStep {
                    phase: Phase::Decode,
                    tokens: TokenRange {
                        start: 5,
                        count: NonZeroU32::new(1).unwrap(),
                    },
                    sample: false,
                }],
                0,
            )
            .unwrap();
        resources.release(write.lease);
        resources
            .publish_prefix(&mut first, &key(&[1, 2, 3, 4, 5, 6]), 6)
            .unwrap();

        let second_id = RequestId::new(NonZeroU64::new(2).unwrap());
        let mut second = resources.attach(second_id, 0).unwrap();
        assert_eq!(
            resources
                .restore_prefix(&mut second, &key(&[1, 2, 3, 4, 5, 6, 7]))
                .unwrap(),
            6
        );
        resources.ensure_context(&mut second, 6, 7).unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 4);
        assert!(second.groups()[0].pages()[0].is_writable());
        resources.retire(second).unwrap();
        resources.retire(first).unwrap();
    }

    #[test]
    fn unsafe_window_write_is_rejected_before_copy_on_write() {
        let layout = KvLayout::new(
            20,
            vec![
                KvGroupLayout::new(
                    2,
                    1,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(4).unwrap(),
                    },
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut state = resources.attach(id, 0).unwrap();
        for position in 0..6 {
            resources
                .ensure_context(&mut state, position, position + 1)
                .unwrap();
        }
        resources
            .publish_prefix(&mut state, &key(&(0..6).collect::<Vec<_>>()), 6)
            .unwrap();
        let original = state.groups()[0]
            .pages()
            .iter()
            .map(|page| page.handle())
            .collect::<Vec<_>>();
        assert_eq!(
            resources.ensure_context(&mut state, 6, 12),
            Err(CachePoolError::InvalidWriteSpan {
                requested: 6,
                maximum: 1
            })
        );
        assert_eq!(
            state.groups()[0]
                .pages()
                .iter()
                .map(|page| page.handle())
                .collect::<Vec<_>>(),
            original
        );
        assert_eq!(resources.pool().occupied_block_count(), 3);
        resources.retire(state).unwrap();
    }

    #[test]
    fn chunked_window_prefill_keeps_early_query_history_after_prefix_cow() {
        let group = KvGroupLayout::new(
            2,
            1,
            KvRetention::SlidingWindow {
                tokens: NonZeroU32::new(9).unwrap(),
            },
        )
        .unwrap()
        .with_read_window_tokens(4)
        .unwrap();
        let mut resources =
            PagedKvResources::with_prefix_cache(KvLayout::new(20, vec![group]).unwrap()).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut state = resources.attach(id, 0).unwrap();
        resources.ensure_context(&mut state, 0, 6).unwrap();
        let history = state.groups()[0]
            .pages()
            .iter()
            .map(|page| resources.pool().physical_address(page.handle()).unwrap())
            .collect::<Vec<_>>();
        resources
            .publish_prefix(&mut state, &key(&(0..6).collect::<Vec<_>>()), 6)
            .unwrap();
        resources.ensure_context(&mut state, 6, 12).unwrap();
        let access = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: id,
                    state: &state,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 6,
                        count: NonZeroU32::new(6).unwrap(),
                    },
                    sample: false,
                }],
                0,
            )
            .unwrap();
        let plan = &access.groups[0];
        assert_eq!(plan.block_table_start_indices, vec![1]);
        let addresses = plan
            .block_slab_ids
            .iter()
            .copied()
            .zip(plan.block_slotnums.iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(&addresses[..2], &history[1..]);
        assert_eq!(addresses.len(), 5);
        for (offset, (&slab, &slot)) in plan
            .append_slab_ids
            .iter()
            .zip(&plan.append_slotnums)
            .enumerate()
        {
            assert_eq!((slab, slot), addresses[(6 + offset) / 2 - 1]);
            assert!(!history[1..].contains(&(slab, slot)));
        }
        resources.release(access.lease);
        resources.retire(state).unwrap();
    }

    #[test]
    fn live_allocation_evicts_lru_prefix_pages_under_pressure() {
        let layout = KvLayout::new(
            2,
            vec![KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let cached_id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut cached = resources.attach(cached_id, 0).unwrap();
        resources.ensure_context(&mut cached, 0, 4).unwrap();
        resources
            .publish_prefix(&mut cached, &key(&[1, 2, 3, 4]), 4)
            .unwrap();
        resources.retire(cached).unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 2);

        let live_id = RequestId::new(NonZeroU64::new(2).unwrap());
        let mut live = resources.attach(live_id, 0).unwrap();
        resources.ensure_context(&mut live, 0, 4).unwrap();
        let prefix_metrics = resources.prefix_metrics().unwrap();
        assert_eq!(prefix_metrics.entries, 0);
        assert_eq!(prefix_metrics.evictions, 1);
        assert_eq!(resources.pool().occupied_block_count(), 2);
        resources.retire(live).unwrap();
    }

    #[test]
    fn recurrent_prefix_keeps_input_shared_and_allocates_a_writable_output() {
        let layout = KvLayout::new(
            10,
            vec![
                KvGroupLayout::new(16, 1, KvRetention::FullContext).unwrap(),
                KvGroupLayout::new_with_family(
                    128,
                    6,
                    KvRetention::FullContext,
                    crate::resources::kv::KvGroupFamily::State,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let storage = HeldStorage::default();
        resources.storage = Some((
            Box::new(storage.clone()),
            NonZeroUsize::new(1).unwrap(),
            PrefixStoragePolicy::WriteThroughSelective,
        ));
        let first_id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut first = resources.attach(first_id, 0).unwrap();
        resources.ensure_context(&mut first, 0, 128).unwrap();
        // Native owns a distinct snapshot destination; acknowledgement never
        // freezes the live mutable state page.
        let access = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: first_id,
                    state: &first,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 0,
                        count: NonZeroU32::new(128).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        let state_plan = access.groups[1].state.as_ref().unwrap();
        assert_eq!(state_plan.restore_copies[0].source_slab_id, 0);
        let live = (
            access.groups[1].block_slab_ids[0],
            access.groups[1].block_slotnums[0],
        );
        let slot = &state_plan.checkpoint_slots[0];
        let snapshot_address = (slot.destination_slab_id, slot.destination_slotnum);
        assert_ne!(live, snapshot_address);
        let receipt = slot.reservation_id;
        let progress = [(first_id.get(), 128, 128, false)];
        assert!(
            resources
                .accept_state_checkpoints(progress, &[receipt + 1])
                .is_err()
        );
        assert!(
            resources
                .accept_state_checkpoints([(first_id.get(), 127, 128, false)], &[receipt])
                .is_err()
        );
        assert!(
            resources
                .accept_state_checkpoints(progress, &[receipt, receipt])
                .is_err()
        );
        assert!(
            resources
                .accept_state_checkpoints([(first_id.get() + 1, 128, 128, false)], &[receipt])
                .is_err()
        );
        assert!(
            resources
                .accept_state_checkpoints(progress, &[receipt, receipt + 1])
                .is_err()
        );
        assert!(
            resources.state_resources[&first_id.get()]
                .snapshots
                .iter()
                .all(|slot| !slot.ready)
        );
        resources
            .accept_state_checkpoints(progress, &[receipt])
            .unwrap();
        resources.finish_state_initialization([first_id.get()]);
        resources.release(access.lease);
        resources
            .publish_state_prefix(
                &mut first,
                receipt,
                &key(&(0..128).collect::<Vec<_>>()),
                128,
            )
            .unwrap();
        assert!(resources.jobs.is_empty()); // A cold STATE checkpoint is not exported.
        assert!(first.groups()[1].pages()[0].is_writable());
        assert_eq!(
            resources
                .pool
                .physical_address(first.groups()[1].pages()[0].handle())
                .unwrap(),
            live
        );
        resources.retire(first).unwrap();

        let second_id = RequestId::new(NonZeroU64::new(2).unwrap());
        let mut second = resources.attach(second_id, 0).unwrap();
        assert_eq!(
            resources
                .restore_prefix(&mut second, &key(&(0..129).collect::<Vec<_>>()))
                .unwrap(),
            128
        );
        assert_eq!(storage.1.lock().unwrap()[1].1, vec![snapshot_address]);
        let owner = resources.jobs[0].3.as_ref().unwrap();
        let held = owner.groups()[1].pages()[0].handle();
        resources.ensure_context(&mut second, 128, 129).unwrap();
        let state_pages = second.groups()[1].pages();
        assert_eq!(state_pages.len(), 1);
        assert!(state_pages[0].is_writable());

        let access = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: second_id,
                    state: &second,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 128,
                        count: NonZeroU32::new(1).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        let state = &access.groups[1];
        assert_eq!(state.block_slab_ids.len(), 1);
        assert_eq!(state.block_slotnums.len(), 1);
        assert_eq!(state.append_slab_ids, vec![state.block_slab_ids[0]]);
        assert_eq!(state.append_slotnums, vec![state.block_slotnums[0]]);
        let copy = &state.state.as_ref().unwrap().restore_copies[0];
        assert_eq!((copy.source_slab_id, copy.source_slotnum), snapshot_address);
        assert_ne!(
            (state.block_slab_ids[0], state.block_slotnums[0]),
            snapshot_address
        );
        resources.release(access.lease);
        resources.retire(second).unwrap();
        resources.clear_prefix_cache().unwrap();
        resources.poll_storage(false, |_, _, pages| pages).unwrap();
        assert_eq!(
            resources.pool.physical_address(held).unwrap(),
            snapshot_address
        );
        storage.0.store(true, Ordering::Release);
        resources.poll_storage(false, |_, _, pages| pages).unwrap();
        assert_eq!(resources.pool.free_parent_count(), 10);
    }

    #[test]
    fn private_live_state_is_stable_across_checkpoint_boundaries() {
        let layout = KvLayout::new(
            2,
            vec![
                KvGroupLayout::new_with_family(
                    128,
                    6,
                    KvRetention::FullContext,
                    crate::resources::kv::KvGroupFamily::State,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut state = resources.attach(id, 0).unwrap();

        resources.ensure_context(&mut state, 0, 257).unwrap();

        assert_eq!(state.groups()[0].pages().len(), 1);
        let live = state.groups()[0].pages()[0].handle();
        resources.ensure_context(&mut state, 257, 385).unwrap();
        assert_eq!(state.groups()[0].pages()[0].handle(), live);
        assert!(
            state.groups()[0]
                .pages()
                .iter()
                .all(|page| page.is_writable())
        );
        resources.retire(state).unwrap();
    }

    #[test]
    fn state_initialization_retries_until_a_successful_completion() {
        let layout = KvLayout::new(
            1,
            vec![
                KvGroupLayout::new_with_family(
                    4,
                    1,
                    KvRetention::FullContext,
                    super::super::kv::KvGroupFamily::State,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::new(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let state = resources.attach(id, 1).unwrap();
        for attempt in 0..3 {
            let access = resources
                .acquire(
                    &[RequestResourceRef {
                        request_id: id,
                        state: &state,
                    }],
                    &[SequenceStep {
                        phase: Phase::Prefill,
                        tokens: TokenRange {
                            start: 0,
                            count: NonZeroU32::new(1).unwrap(),
                        },
                        sample: true,
                    }],
                    0,
                )
                .unwrap();
            let copies = &access.groups[0].state.as_ref().unwrap().restore_copies;
            assert_eq!(copies.len(), usize::from(attempt < 2));
            if attempt == 1 {
                resources.finish_state_initialization([id.get()]);
            }
            // Attempt0 models a pre-accept rejection, which must not consume
            // the zero/restore instruction. Attempt1 actually commits it.
            resources.release(access.lease);
        }
        resources.retire(state).unwrap();
        assert_eq!(resources.pool().free_parent_count(), 1);
    }

    #[test]
    fn private_restore_capacity_miss_keeps_the_request_empty() {
        let layout = KvLayout::new(
            2,
            vec![
                KvGroupLayout::new_with_family(
                    2,
                    1,
                    KvRetention::FullContext,
                    super::super::kv::KvGroupFamily::State,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let first_id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut first = resources.attach(first_id, 2).unwrap();
        let access = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: first_id,
                    state: &first,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 0,
                        count: NonZeroU32::new(2).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        let slot = &access.groups[0].state.as_ref().unwrap().checkpoint_slots[0];
        let receipt = slot.reservation_id;
        resources
            .accept_state_checkpoints([(first_id.get(), 2, 2, false)], &[receipt])
            .unwrap();
        resources.finish_state_initialization([first_id.get()]);
        resources.release(access.lease);
        resources
            .publish_state_prefix(&mut first, receipt, &key(&[1, 2]), 2)
            .unwrap();
        resources.retire(first).unwrap();

        let blocker = resources
            .attach(RequestId::new(NonZeroU64::new(2).unwrap()), 1)
            .unwrap();
        let id = RequestId::new(NonZeroU64::new(3).unwrap());
        let mut request = resources.attach(id, 0).unwrap();
        assert_eq!(
            resources
                .restore_prefix(&mut request, &key(&[1, 2, 3]))
                .unwrap(),
            0
        );
        assert!(request.groups()[0].pages().is_empty());
        assert!(resources.state_resources[&id.get()].restore.is_none());
        assert_eq!(resources.prefix_metrics().unwrap().entries, 1);
        resources.retire(blocker).unwrap();
        resources.ensure_context(&mut request, 0, 1).unwrap();
        assert!(request.groups()[0].pages()[0].is_writable());
        resources.retire(request).unwrap();
        resources.clear_prefix_cache().unwrap();
        assert_eq!(resources.pool().free_parent_count(), 2);
    }

    #[test]
    fn delayed_window_state_checkpoint_requires_its_read_window() {
        for (delayed, overwritten) in [(false, false), (true, false), (true, true)] {
            let layout = KvLayout::new(
                6,
                vec![
                    KvGroupLayout::new(
                        2,
                        1,
                        KvRetention::SlidingWindow {
                            tokens: NonZeroU32::new(5).unwrap(),
                        },
                    )
                    .unwrap()
                    .with_read_window_tokens(2)
                    .unwrap(),
                    KvGroupLayout::new_with_family(
                        4,
                        1,
                        KvRetention::FullContext,
                        super::super::kv::KvGroupFamily::State,
                    )
                    .unwrap(),
                ],
            )
            .unwrap();
            let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
            let id = RequestId::new(NonZeroU64::new(1).unwrap());
            let mut request = resources.attach(id, 0).unwrap();
            let (phase, start, count, lookahead) = if delayed {
                // The lease reuses block0, but checkpoint4 only reads block1.
                resources.ensure_context(&mut request, 3, 7).unwrap();
                (Phase::Decode, 3, 1, 3)
            } else {
                resources.ensure_context(&mut request, 0, 4).unwrap();
                (Phase::Prefill, 0, 4, 0)
            };
            let access = resources
                .acquire(
                    &[RequestResourceRef {
                        request_id: id,
                        state: &request,
                    }],
                    &[SequenceStep {
                        phase,
                        tokens: TokenRange {
                            start,
                            count: NonZeroU32::new(count).unwrap(),
                        },
                        sample: true,
                    }],
                    lookahead,
                )
                .unwrap();
            let slot = &access.groups[1].state.as_ref().unwrap().checkpoint_slots[0];
            let receipt = slot.reservation_id;
            // Reset cannot drop pending copies/snapshots while the lease is live.
            assert!(matches!(
                resources.reset(&mut request),
                Err(CachePoolError::AccessConflict)
            ));
            assert_eq!(resources.state_resources[&id.get()].snapshots.len(), 1);
            resources
                .accept_state_checkpoints([(id.get(), 4, 4, false)], &[receipt])
                .unwrap();
            resources.finish_state_initialization([id.get()]);
            resources.release(access.lease);
            if overwritten {
                // An excessively delayed publication must still reject a
                // snapshot once the required block1 has also been overwritten.
                resources
                    .state_resources
                    .get_mut(&id.get())
                    .unwrap()
                    .snapshots[0]
                    .history_write_end = 9;
            }
            resources
                .publish_state_prefix(&mut request, receipt, &key(&[1, 2, 3, 4]), 4)
                .unwrap();
            assert_eq!(
                resources.prefix_metrics().unwrap().entries,
                u64::from(!overwritten)
            );
            assert!(request.groups()[1].pages()[0].is_writable());
            resources.retire(request).unwrap();
            resources.clear_prefix_cache().unwrap();
            assert_eq!(resources.pool().free_parent_count(), 6);
        }
    }

    #[test]
    fn full_history_publish_rounds_down_once_leaving_partial_tail_writable() {
        let layout = KvLayout::new(
            8,
            vec![KvGroupLayout::new(4, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        resources.set_kv_events_enabled(true);
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut request = resources.attach(id, 0).unwrap();

        resources.ensure_context(&mut request, 0, 6).unwrap();
        assert!(
            !resources
                .publish_prefix(&mut request, &key(&[1, 2, 3]), 3)
                .unwrap()
        );
        // Reject resident progress longer than the supplied prefix key.
        assert!(
            !resources
                .publish_prefix(&mut request, &key(&[1, 2, 3, 4]), 6)
                .unwrap()
        );
        assert!(
            resources
                .publish_prefix(&mut request, &key(&[1, 2, 3, 4, 5, 6]), 6)
                .unwrap()
        );
        assert!(!request.groups()[0].pages()[0].is_writable());
        assert!(request.groups()[0].pages()[1].is_writable());
        assert_eq!(resources.prefix_metrics().unwrap().entries, 1);
        assert_eq!(resources.drain_kv_events().len(), 1);

        // Subsequent unaligned progress before the next boundary is a no-op.
        resources.ensure_context(&mut request, 6, 7).unwrap();
        assert!(
            !resources
                .publish_prefix(&mut request, &key(&[1, 2, 3, 4, 5, 6, 7]), 7)
                .unwrap()
        );
        assert!(resources.drain_kv_events().is_empty());

        // Crossing the next aligned boundary publishes 0..8 and leaves 8..9 writable.
        resources.ensure_context(&mut request, 7, 9).unwrap();
        assert!(
            resources
                .publish_prefix(&mut request, &key(&[1, 2, 3, 4, 5, 6, 7, 8, 9]), 9)
                .unwrap()
        );
        assert!(!request.groups()[0].pages()[1].is_writable());
        assert!(request.groups()[0].pages()[2].is_writable());
        assert_eq!(resources.prefix_metrics().unwrap().entries, 2);
        assert_eq!(resources.drain_kv_events().len(), 1);
        resources.retire(request).unwrap();
    }

    #[test]
    fn full_history_reset_allows_republishing_after_cache_eviction() {
        let layout = KvLayout::new(
            8,
            vec![KvGroupLayout::new(4, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        resources.set_kv_events_enabled(true);
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut request = resources.attach(id, 0).unwrap();

        resources.ensure_context(&mut request, 0, 9).unwrap();
        assert!(
            resources
                .publish_prefix(&mut request, &key(&[1, 2, 3, 4, 5, 6, 7, 8, 9]), 9)
                .unwrap()
        );
        resources.reset(&mut request).unwrap();
        resources.clear_prefix_cache().unwrap();
        resources.drain_kv_events();

        resources.ensure_context(&mut request, 0, 9).unwrap();
        assert!(
            resources
                .publish_prefix(&mut request, &key(&[1, 2, 3, 4, 5, 6, 7, 8, 9]), 9)
                .unwrap()
        );
        assert_eq!(resources.prefix_metrics().unwrap().entries, 1);
        assert_eq!(resources.drain_kv_events().len(), 1);
        resources.retire(request).unwrap();
    }

    #[test]
    fn sliding_window_publish_requires_exact_alignment() {
        let layout = KvLayout::new(
            8,
            vec![
                KvGroupLayout::new(
                    4,
                    1,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(8).unwrap(),
                    },
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut request = resources.attach(id, 0).unwrap();
        for position in 0..6 {
            resources
                .ensure_context(&mut request, position, position + 1)
                .unwrap();
        }
        assert!(
            !resources
                .publish_prefix(&mut request, &key(&[1, 2, 3, 4, 5, 6]), 6)
                .unwrap()
        );
        assert_eq!(resources.prefix_metrics().unwrap().entries, 0);
        resources.retire(request).unwrap();
    }

    #[test]
    fn multi_group_full_history_publish_uses_lcm_alignment_and_packed_slabs() {
        let layout = KvLayout::new(
            8,
            vec![
                KvGroupLayout::new(2, 2, KvRetention::FullContext).unwrap(),
                KvGroupLayout::new(4, 1, KvRetention::FullContext).unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        assert_eq!(resources.prefix_alignment(), Some(4));
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut request = resources.attach(id, 0).unwrap();

        resources.ensure_context(&mut request, 0, 6).unwrap();
        assert!(
            resources
                .publish_prefix(&mut request, &key(&[1, 2, 3, 4, 5, 6]), 6)
                .unwrap()
        );
        // Group 0 (block_tokens=2, packed 2/slab): blocks 0..2 are shared, block 2 stays writable.
        assert!(!request.groups()[0].pages()[0].is_writable());
        assert!(!request.groups()[0].pages()[1].is_writable());
        assert!(request.groups()[0].pages()[2].is_writable());
        // Group 1 (block_tokens=4): block 0 is shared, partial tail block 1 stays writable.
        assert!(!request.groups()[1].pages()[0].is_writable());
        assert!(request.groups()[1].pages()[1].is_writable());

        // Growing and acquiring the partial tail must still succeed in both groups.
        resources.ensure_context(&mut request, 6, 8).unwrap();
        let access = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: id,
                    state: &request,
                }],
                &[SequenceStep {
                    phase: Phase::Decode,
                    tokens: TokenRange {
                        start: 6,
                        count: NonZeroU32::new(1).unwrap(),
                    },
                    sample: true,
                }],
                1,
            )
            .unwrap();
        resources.release(access.lease);
        resources.retire(request).unwrap();
    }

    #[test]
    fn context_plan_rejects_replacing_shared_partial_window_block() {
        let layout = KvLayout::new(
            8,
            vec![
                KvGroupLayout::new(
                    4,
                    1,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(8).unwrap(),
                    },
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut request = resources.attach(id, 0).unwrap();

        for position in 0..8 {
            resources
                .ensure_context(&mut request, position, position + 1)
                .unwrap();
        }
        assert!(
            resources
                .publish_prefix(&mut request, &key(&[1, 2, 3, 4, 5, 6, 7, 8]), 8)
                .unwrap()
        );
        // Writing mid-block (start = 5, offset 1) into a Shared WINDOW page cannot
        // silently replace the page without copying tokens [4..5).
        assert!(matches!(
            resources.ensure_context(&mut request, 5, 6),
            Err(CachePoolError::PageNotWritable)
        ));
        resources.retire(request).unwrap();
    }
}
