//! Prefix-cache lifecycle events for external KV routers.

use super::prefix::PrefixKey;

#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
pub enum KvCacheEvent {
    BlockStored {
        block_hash: [u8; 32],
        parent_block_hash: Option<[u8; 32]>,
        prefix_block_hashes: Vec<[u8; 32]>,
        token_ids: Vec<u32>,
        block_size: u32,
        request_id: u64,
        /// True when the entry includes recurrent state checkpoints alongside attention KV.
        includes_state: bool,
    },
    BlockRemoved {
        block_hash: [u8; 32],
        includes_state: bool,
    },
    AllBlocksCleared,
}

#[derive(Debug, Default)]
pub(crate) struct KvEventLog {
    enabled: bool,
    events: Vec<KvCacheEvent>,
}

impl KvEventLog {
    pub(crate) fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.events.clear();
        }
    }

    pub(crate) const fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn drain(&mut self) -> Vec<KvCacheEvent> {
        std::mem::take(&mut self.events)
    }

    pub(crate) fn record_stored(
        &mut self,
        block_hash: [u8; 32],
        key: &PrefixKey<'_>,
        alignment: u32,
        request_id: u64,
        includes_state: bool,
    ) {
        if !self.enabled {
            return;
        }
        let prefix_block_hashes = key.block_hashes(alignment).into_owned();
        let parent_block_hash = prefix_block_hashes
            .len()
            .checked_sub(2)
            .map(|index| prefix_block_hashes[index]);
        self.events.push(KvCacheEvent::BlockStored {
            block_hash,
            parent_block_hash,
            prefix_block_hashes,
            token_ids: key.parts().1.to_vec(),
            block_size: alignment,
            request_id,
            includes_state,
        });
    }

    pub(crate) fn record_removed(&mut self, block_hash: [u8; 32], includes_state: bool) {
        if self.enabled {
            self.events.push(KvCacheEvent::BlockRemoved {
                block_hash,
                includes_state,
            });
        }
    }

    pub(crate) fn record_cleared(&mut self) {
        if self.enabled {
            self.events.push(KvCacheEvent::AllBlocksCleared);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroU64};

    use super::KvCacheEvent;
    use crate::resources::kv::{KvGroupFamily, KvGroupLayout, KvLayout, KvRetention};
    use crate::resources::paged_kv::{PagedKvResources, PrefixKey, RequestResourceRef};
    use crate::{Phase, RequestId, SequenceStep, TokenRange};

    fn key(tokens: &[u32]) -> PrefixKey<'_> {
        PrefixKey::new(tokens, &[])
    }

    #[test]
    fn kv_events_track_store_dedup_eviction_and_clear() {
        let layout = KvLayout::new(
            4,
            vec![KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap()],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        resources.set_kv_events_enabled(true);
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut req = resources.attach(id, 0).unwrap();
        resources.ensure_context(&mut req, 0, 4).unwrap();

        resources
            .publish_prefix(&mut req, &key(&[10, 11]), 2)
            .unwrap();
        resources
            .publish_prefix(&mut req, &key(&[10, 11]), 2)
            .unwrap();
        resources
            .publish_prefix(&mut req, &key(&[10, 11, 12, 13]), 4)
            .unwrap();
        resources.retire(req).unwrap();

        let h1 = key(&[10, 11]).hash(2).1;
        let h2 = key(&[10, 11, 12, 13]).hash(2).1;
        assert_eq!(
            resources.drain_kv_events(),
            vec![
                KvCacheEvent::BlockStored {
                    block_hash: h1,
                    parent_block_hash: None,
                    prefix_block_hashes: vec![h1],
                    token_ids: vec![10, 11],
                    block_size: 2,
                    request_id: 1,
                    includes_state: false,
                },
                KvCacheEvent::BlockStored {
                    block_hash: h2,
                    parent_block_hash: Some(h1),
                    prefix_block_hashes: vec![h1, h2],
                    token_ids: vec![10, 11, 12, 13],
                    block_size: 2,
                    request_id: 1,
                    includes_state: false,
                },
            ]
        );

        assert!(resources.evict_one_prefix().unwrap());
        assert_eq!(
            resources.drain_kv_events(),
            vec![KvCacheEvent::BlockRemoved {
                block_hash: h1,
                includes_state: false,
            }]
        );

        resources.clear_prefix_cache().unwrap();
        assert_eq!(
            resources.drain_kv_events(),
            vec![KvCacheEvent::AllBlocksCleared]
        );
        resources.clear_prefix_cache().unwrap();
        assert!(resources.drain_kv_events().is_empty());
    }

    #[test]
    fn kv_events_emit_atomic_hybrid_state_checkpoints() {
        let layout = KvLayout::new(
            8,
            vec![
                KvGroupLayout::new(2, 1, KvRetention::FullContext).unwrap(),
                KvGroupLayout::new_with_family(
                    4,
                    1,
                    KvRetention::FullContext,
                    KvGroupFamily::State,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut resources = PagedKvResources::with_prefix_cache(layout).unwrap();
        resources.set_kv_events_enabled(true);
        let id = RequestId::new(NonZeroU64::new(1).unwrap());
        let mut req = resources.attach(id, 0).unwrap();
        resources.ensure_context(&mut req, 0, 4).unwrap();

        let access = resources
            .acquire(
                &[RequestResourceRef {
                    request_id: id,
                    state: &req,
                }],
                &[SequenceStep {
                    phase: Phase::Prefill,
                    tokens: TokenRange {
                        start: 0,
                        count: NonZeroU32::new(4).unwrap(),
                    },
                    sample: true,
                }],
                0,
            )
            .unwrap();
        let receipt = access.groups[1].state.as_ref().unwrap().checkpoint_slots[0].reservation_id;
        resources
            .accept_state_checkpoints([(id.get(), 4, 4, false)], &[receipt])
            .unwrap();
        resources.finish_state_initialization([id.get()]);
        resources.release(access.lease);
        resources
            .publish_ready_prefixes(&mut req, &key(&[1, 2, 3, 4]), 4, &[])
            .unwrap();
        resources.retire(req).unwrap();

        let h4 = key(&[1, 2, 3, 4]).hash(4).1;
        assert_eq!(
            resources.drain_kv_events(),
            vec![KvCacheEvent::BlockStored {
                block_hash: h4,
                parent_block_hash: None,
                prefix_block_hashes: vec![h4],
                token_ids: vec![1, 2, 3, 4],
                block_size: 4,
                request_id: 1,
                includes_state: true,
            }]
        );

        assert!(resources.evict_one_prefix().unwrap());
        assert_eq!(
            resources.drain_kv_events(),
            vec![KvCacheEvent::BlockRemoved {
                block_hash: h4,
                includes_state: true,
            }]
        );
    }
}
