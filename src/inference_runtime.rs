//! 所有本库推理池共享的进程来源与线程预算；不接管宿主或训练的 Rayon 全局池。
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

static OWNER_PID: AtomicU32 = AtomicU32::new(0);
static BUDGET: OnceLock<Arc<ThreadBudget>> = OnceLock::new();

pub fn check_process() -> Result<(), String> {
    let owner = OWNER_PID.load(Ordering::Acquire);
    if owner != 0 && owner != std::process::id() {
        return Err("fork 子进程不能复用父进程初始化的推理池；请使用 spawn / forkserver（不得预初始化池）或 exec".into());
    }
    Ok(())
}

pub fn claim_process() -> Result<(), String> {
    let current = std::process::id();
    match OWNER_PID.compare_exchange(0, current, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => Ok(()),
        Err(owner) if owner == current => Ok(()),
        Err(_) => check_process(),
    }
}

pub fn cpu_count() -> usize {
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
}

pub struct ThreadBudget {
    limit: usize,
    reserved: AtomicUsize,
}

impl ThreadBudget {
    pub fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            reserved: AtomicUsize::new(0),
        })
    }

    pub fn reserve(self: &Arc<Self>, n: usize) -> Result<ThreadReservation, String> {
        if n == 0 {
            return Err("线程数必须大于 0".into());
        }
        let mut old = self.reserved.load(Ordering::Acquire);
        loop {
            let next = old
                .checked_add(n)
                .filter(|v| *v <= self.limit)
                .ok_or_else(|| {
                    format!(
                        "线程总预算不足：已预留 {old}，上限 {}，请求 {n}",
                        self.limit
                    )
                })?;
            match self.reserved.compare_exchange_weak(
                old,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(ThreadReservation {
                        budget: self.clone(),
                        n,
                    });
                }
                Err(actual) => old = actual,
            }
        }
    }

    pub fn snapshot(&self) -> (usize, usize) {
        (self.reserved.load(Ordering::Acquire), self.limit)
    }
}

pub struct ThreadReservation {
    budget: Arc<ThreadBudget>,
    n: usize,
}

impl Drop for ThreadReservation {
    fn drop(&mut self) {
        self.budget.reserved.fetch_sub(self.n, Ordering::AcqRel);
    }
}

fn budget() -> Result<&'static Arc<ThreadBudget>, String> {
    claim_process()?;
    Ok(BUDGET.get_or_init(|| ThreadBudget::new(cpu_count().saturating_mul(2))))
}

pub fn reserve_threads(n: usize) -> Result<ThreadReservation, String> {
    budget()?.reserve(n)
}

pub fn thread_snapshot() -> Result<(usize, usize), String> {
    Ok(budget()?.snapshot())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservations_are_bounded_and_released() {
        let b = ThreadBudget::new(2);
        let a = b.reserve(1).unwrap();
        assert!(b.reserve(2).is_err());
        assert!(b.reserve(usize::MAX).is_err());
        drop(a);
        assert_eq!(b.snapshot(), (0, 2));
        assert!(b.reserve(2).is_ok());
    }
}
