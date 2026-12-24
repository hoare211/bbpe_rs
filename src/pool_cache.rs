//! 有界推理池缓存；默认池与显式容量池均使用共享预算，不使用 Rayon 全局池。
use std::sync::{Arc, Mutex, OnceLock, mpsc};

#[cfg(test)]
use crate::inference_runtime::ThreadBudget;
use crate::inference_runtime::{self, ThreadReservation};
use rayon::ThreadPool;

const MAX_CACHED_POOLS: usize = 3;
type Slot = Arc<OnceLock<Result<Arc<ThreadPool>, String>>>;

#[derive(Default)]
struct Registry {
    pools: Mutex<Vec<(usize, Slot)>>,
}

impl Registry {
    fn get(
        &self,
        n: usize,
        reserve: impl FnOnce() -> Result<ThreadReservation, String>,
    ) -> Result<Arc<ThreadPool>, String> {
        if n == 0 {
            return Err("线程数必须大于 0".into());
        }
        let slot = {
            let mut pools = self.pools.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, slot)) = pools.iter().find(|(size, _)| *size == n) {
                slot.clone()
            } else {
                if pools.len() >= MAX_CACHED_POOLS {
                    return Err(format!("受限线程池缓存已满（上限 {MAX_CACHED_POOLS} 个）"));
                }
                let slot = Arc::new(OnceLock::new());
                pools.push((n, slot.clone()));
                slot
            }
        };
        let result = slot
            .get_or_init(|| {
                let reservation = Arc::new(reserve()?);
                let (started_tx, started_rx) = mpsc::channel();
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .thread_name(|i| format!("bbpe-par-{i}"))
                    .start_handler(move |_| {
                        // 发布前每个 worker 通知一次；部分构建失败时接收端可以先退出。
                        let _ = started_tx.send(());
                    })
                    .spawn_handler(move |thread| {
                        let reservation = reservation.clone();
                        let mut builder = std::thread::Builder::new();
                        if let Some(name) = thread.name() {
                            builder = builder.name(name.to_owned());
                        }
                        if let Some(size) = thread.stack_size() {
                            builder = builder.stack_size(size);
                        }
                        builder.spawn(move || {
                            let _reservation = reservation;
                            thread.run();
                        })?;
                        Ok(())
                    })
                    .build()
                    .map_err(|e| format!("构建 {n} 线程受限池失败: {e}"))?;
                // recv 只阻塞当前 OS 线程，不会像 Rayon broadcast 那样执行宿主池的
                // 其他任务，避免同一线程重入尚未发布的 OnceLock。通知来自新池 worker，
                // 不依赖宿主执行任何任务；构建失败则不会等待未创建的 worker。
                for _ in 0..pool.current_num_threads() {
                    started_rx
                        .recv()
                        .map_err(|e| format!("等待 {n} 线程受限池启动失败: {e}"))?;
                }
                Ok(Arc::new(pool))
            })
            .clone();
        if result.is_err() {
            self.pools
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, cached)| !Arc::ptr_eq(cached, &slot));
        }
        result
    }
}

fn registry() -> &'static Registry {
    static REGISTRY: OnceLock<Registry> = OnceLock::new();
    REGISTRY.get_or_init(Registry::default)
}

pub fn with_pool<R: Send, F: FnOnce() -> R + Send>(n: usize, f: F) -> Result<R, String> {
    inference_runtime::claim_process()?;
    let pool = registry().get(n, || inference_runtime::reserve_threads(n))?;
    Ok(pool.install(f))
}

/// 默认容量为可用核数；显式池已占据预算时可缩小默认容量，显式 n 不降级。
pub fn with_default_pool<R: Send, F: FnOnce() -> R + Send>(f: F) -> Result<R, String> {
    inference_runtime::claim_process()?;
    let existing = {
        let pools = registry().pools.lock().unwrap_or_else(|e| e.into_inner());
        pools
            .iter()
            .filter_map(|(_, slot)| slot.get().and_then(|r| r.as_ref().ok()).cloned())
            .max_by_key(|pool| pool.current_num_threads())
    };
    if let Some(pool) = existing {
        return Ok(pool.install(f));
    }
    let (used, limit) = inference_runtime::thread_snapshot()?;
    let n = inference_runtime::cpu_count().min(limit.saturating_sub(used));
    if n == 0 {
        return Err("线程总预算不足：无法创建默认推理池".into());
    }
    with_pool(n, f)
}

pub fn snapshot() -> (Vec<usize>, usize) {
    if inference_runtime::claim_process().is_err() {
        return (Vec::new(), 0);
    }
    let pools = registry().pools.lock().unwrap_or_else(|e| e.into_inner());
    let caps = pools
        .iter()
        .filter(|(_, s)| matches!(s.get(), Some(Ok(_))))
        .map(|(n, _)| *n)
        .collect();
    let reserved = inference_runtime::thread_snapshot()
        .map(|(r, _)| r)
        .unwrap_or(0);
    (caps, reserved)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_capacity_is_reused() {
        let registry = Registry::default();
        let budget = ThreadBudget::new(2);
        let a = registry.get(2, || budget.reserve(2)).unwrap();
        let b = registry.get(2, || budget.reserve(2)).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(budget.snapshot(), (2, 2));
    }

    #[test]
    fn budget_rejects_unbounded_pools() {
        let registry = Registry::default();
        let budget = ThreadBudget::new(2);
        assert!(
            registry
                .get(3, || budget.reserve(3))
                .unwrap_err()
                .contains("预算")
        );
        assert!(registry.get(1, || budget.reserve(1)).is_ok());
    }

    #[test]
    fn cache_full_is_reported_after_three_capacities() {
        let registry = Registry::default();
        let budget = ThreadBudget::new(16);
        for n in [1, 2, 3] {
            registry.get(n, || budget.reserve(n)).unwrap();
        }
        assert!(
            registry
                .get(4, || budget.reserve(4))
                .unwrap_err()
                .contains("缓存已满")
        );
    }

    #[test]
    fn concurrent_same_capacity_builds_once() {
        let registry = Registry::default();
        let budget = ThreadBudget::new(2);
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        registry.get(2, || budget.reserve(2)).unwrap()
                    })
                })
                .collect();
            let pools: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
            assert!(pools.iter().all(|p| Arc::ptr_eq(p, &pools[0])));
            assert_eq!(budget.snapshot(), (2, 2));
        });
    }
}
