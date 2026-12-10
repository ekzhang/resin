//! Python wrapper for prefix-cache lifecycle events.

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};
use resin_core::engine::KvCacheEvent as NativeKvCacheEvent;

#[pyclass(frozen, module = "resin._resin", skip_from_py_object)]
#[derive(Clone, Debug)]
pub(crate) struct KvCacheEvent {
    pub(crate) inner: NativeKvCacheEvent,
}

#[pymethods]
impl KvCacheEvent {
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.inner {
            NativeKvCacheEvent::BlockStored { .. } => "block_stored",
            NativeKvCacheEvent::BlockRemoved { .. } => "block_removed",
            NativeKvCacheEvent::AllBlocksCleared => "all_blocks_cleared",
        }
    }

    #[getter]
    fn block_hash<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        match &self.inner {
            NativeKvCacheEvent::BlockStored { block_hash, .. }
            | NativeKvCacheEvent::BlockRemoved { block_hash, .. } => {
                Some(PyBytes::new(py, block_hash))
            }
            NativeKvCacheEvent::AllBlocksCleared => None,
        }
    }

    #[getter]
    fn parent_block_hash<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        match &self.inner {
            NativeKvCacheEvent::BlockStored {
                parent_block_hash, ..
            } => parent_block_hash.map(|hash| PyBytes::new(py, &hash)),
            _ => None,
        }
    }

    #[getter]
    fn prefix_block_hashes<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        match &self.inner {
            NativeKvCacheEvent::BlockStored {
                prefix_block_hashes,
                ..
            } => {
                let items = prefix_block_hashes
                    .iter()
                    .map(|hash| PyBytes::new(py, hash));
                Ok(Some(PyTuple::new(py, items)?))
            }
            _ => Ok(None),
        }
    }

    #[getter]
    fn token_ids(&self) -> Option<Vec<u32>> {
        match &self.inner {
            NativeKvCacheEvent::BlockStored { token_ids, .. } => Some(token_ids.clone()),
            _ => None,
        }
    }

    #[getter]
    fn block_size(&self) -> Option<u32> {
        match &self.inner {
            NativeKvCacheEvent::BlockStored { block_size, .. } => Some(*block_size),
            _ => None,
        }
    }

    #[getter]
    fn request_id(&self) -> Option<u64> {
        match &self.inner {
            NativeKvCacheEvent::BlockStored { request_id, .. } => Some(*request_id),
            _ => None,
        }
    }

    #[getter]
    fn includes_state(&self) -> Option<bool> {
        match &self.inner {
            NativeKvCacheEvent::BlockStored { includes_state, .. }
            | NativeKvCacheEvent::BlockRemoved { includes_state, .. } => Some(*includes_state),
            NativeKvCacheEvent::AllBlocksCleared => None,
        }
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            NativeKvCacheEvent::BlockStored {
                block_hash,
                token_ids,
                block_size,
                request_id,
                includes_state,
                ..
            } => format!(
                "KvCacheEvent(kind='block_stored', block_hash={:08x}.., tokens={}, block_size={}, request_id={}, includes_state={})",
                u32::from_be_bytes([block_hash[0], block_hash[1], block_hash[2], block_hash[3]]),
                token_ids.len(),
                block_size,
                request_id,
                includes_state,
            ),
            NativeKvCacheEvent::BlockRemoved {
                block_hash,
                includes_state,
            } => format!(
                "KvCacheEvent(kind='block_removed', block_hash={:08x}.., includes_state={})",
                u32::from_be_bytes([block_hash[0], block_hash[1], block_hash[2], block_hash[3]]),
                includes_state,
            ),
            NativeKvCacheEvent::AllBlocksCleared => {
                "KvCacheEvent(kind='all_blocks_cleared')".to_owned()
            }
        }
    }
}
