//! 进程级有界推理执行器：共享 FIFO、空闲 worker 调度与排队取消。

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use crate::inference_runtime::{check_process, claim_process, reserve_threads};

const QUEUE_CAP: usize = 64;
const MAX_WORKERS: usize = 4;
const CREATED: u8 = 0;
const QUEUED: u8 = 1;
const RUNNING: u8 = 2;
const COMPLETED: u8 = 3;
const FAILED: u8 = 4;
const CANCELLED: u8 = 5;

pub type Job = Box<dyn FnOnce() + Send + 'static>;

struct Task {
    state: AtomicU8,
}

struct Entry {
    task: Arc<Task>,
    job: Job,
    affinity: usize,
}

struct Queue {
    jobs: VecDeque<Entry>,
    idle: Vec<bool>,
    stopped: bool,
}

impl Queue {
    fn next_worker(&self) -> Option<usize> {
        let head = self.jobs.front()?;
        let preferred = head.affinity % self.idle.len();
        if self.idle[preferred] {
            Some(preferred)
        } else {
            self.idle.iter().position(|idle| *idle)
        }
    }
}

struct Shared {
    queue: Mutex<Queue>,
    ready: Condvar,
}

/// 不持有任务输入；只有仍在队列中的任务可以同步取消。
pub struct TaskHandle {
    shared: Weak<Shared>,
    task: Arc<Task>,
}

impl TaskHandle {
    #[cfg(feature = "bench-attribution")]
    pub(crate) fn is_queued(&self) -> bool {
        self.task.state.load(Ordering::Acquire) == QUEUED
    }

    pub fn cancel_queued(&self) -> bool {
        if check_process().is_err() {
            return false;
        }
        let Some(shared) = self.shared.upgrade() else {
            return false;
        };
        let removed = {
            let mut queue = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            let Some(index) = queue
                .jobs
                .iter()
                .position(|entry| Arc::ptr_eq(&entry.task, &self.task))
            else {
                return false;
            };
            let entry = queue.jobs.remove(index).expect("queued task disappeared");
            entry.task.state.store(CANCELLED, Ordering::Release);
            entry
        };
        shared.ready.notify_all();
        drop(removed);
        true
    }
}

struct Executor {
    shared: Arc<Shared>,
    workers: usize,
}

static EXECUTOR: OnceLock<Executor> = OnceLock::new();
static INITIALIZE: Mutex<()> = Mutex::new(());
static SHUTDOWN: AtomicBool = AtomicBool::new(false);

impl Executor {
    fn start(n: usize) -> Result<Self, String> {
        claim_process()?;
        let reservation = Arc::new(reserve_threads(n)?);
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue {
                jobs: VecDeque::new(),
                idle: vec![true; n],
                stopped: false,
            }),
            ready: Condvar::new(),
        });
        let mut workers = 0;
        for i in 0..n {
            let shared = shared.clone();
            let reservation = reservation.clone();
            match std::thread::Builder::new()
                .name(format!("bbpe-infer-{i}"))
                .spawn(move || {
                    let _reservation = reservation;
                    loop {
                        let entry = {
                            let mut queue = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
                            queue.idle[i] = true;
                            shared.ready.notify_all();
                            while !queue.stopped && queue.next_worker() != Some(i) {
                                queue = shared.ready.wait(queue).unwrap_or_else(|e| e.into_inner());
                            }
                            if queue.stopped {
                                break;
                            }
                            let entry = queue.jobs.pop_front().expect("ready queue is empty");
                            queue.idle[i] = false;
                            entry.task.state.store(RUNNING, Ordering::Release);
                            shared.ready.notify_all();
                            entry
                        };
                        let result =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(entry.job));
                        entry.task.state.store(
                            if result.is_ok() { COMPLETED } else { FAILED },
                            Ordering::Release,
                        );
                    }
                }) {
                Ok(_) => workers += 1,
                Err(_) => break,
            }
        }
        if workers == 0 {
            return Err("推理执行器不可用（worker 线程创建失败）".to_string());
        }
        shared
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .idle
            .truncate(workers);
        Ok(Self { shared, workers })
    }

    fn submit(&self, affinity: usize, job: Job) -> Result<TaskHandle, String> {
        check_process()?;
        let task = Arc::new(Task {
            state: AtomicU8::new(CREATED),
        });
        let mut queue = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        if queue.stopped {
            return Err("推理执行器已关闭".to_string());
        }
        let capacity = QUEUE_CAP * self.workers;
        if queue.jobs.len() >= capacity {
            return Err(format!(
                "推理执行器繁忙：{} 个 worker 的共享队列已满（容量 {}），请降低并发或拆分输入",
                self.workers, capacity
            ));
        }
        task.state.store(QUEUED, Ordering::Release);
        queue.jobs.push_back(Entry {
            task: task.clone(),
            job,
            affinity,
        });
        drop(queue);
        self.shared.ready.notify_all();
        Ok(TaskHandle {
            shared: Arc::downgrade(&self.shared),
            task,
        })
    }

    fn stop(&self) {
        if check_process().is_err() {
            return;
        }
        let jobs = {
            let mut queue = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            queue.stopped = true;
            let jobs = std::mem::take(&mut queue.jobs);
            for entry in &jobs {
                entry.task.state.store(CANCELLED, Ordering::Release);
            }
            jobs
        };
        self.shared.ready.notify_all();
        drop(jobs);
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        self.stop();
    }
}

fn executor() -> Result<&'static Executor, String> {
    check_process()?;
    if let Some(executor) = EXECUTOR.get() {
        return Ok(executor);
    }
    claim_process()?;
    let _initialize = INITIALIZE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(executor) = EXECUTOR.get() {
        return Ok(executor);
    }
    if SHUTDOWN.load(Ordering::Acquire) {
        return Err("推理执行器已关闭".to_string());
    }
    let n = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .clamp(1, MAX_WORKERS);
    let executor = Executor::start(n)?;
    if SHUTDOWN.load(Ordering::Acquire) {
        executor.stop();
        return Err("推理执行器已关闭".to_string());
    }
    let _ = EXECUTOR.set(executor);
    Ok(EXECUTOR
        .get()
        .expect("executor initialization was serialized"))
}

pub fn submit(affinity: usize, job: Job) -> Result<(), String> {
    submit_cancellable(affinity, job).map(|_| ())
}

pub fn submit_cancellable(affinity: usize, job: Job) -> Result<TaskHandle, String> {
    check_process()?;
    if SHUTDOWN.load(Ordering::Acquire) {
        return Err("推理执行器已关闭".to_string());
    }
    executor()?.submit(affinity, job)
}

/// 排队任务同步丢弃；正在运行的任务完成后 worker 退出。
pub fn shutdown() -> bool {
    if check_process().is_err() {
        return false;
    }
    if claim_process().is_err() {
        return false;
    }
    let _initialize = INITIALIZE.lock().unwrap_or_else(|e| e.into_inner());
    SHUTDOWN.store(true, Ordering::Release);
    if let Some(executor) = EXECUTOR.get() {
        executor.stop();
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affinity_selects_idle_worker_without_skipping_fifo_head() {
        let entry = |affinity| Entry {
            task: Arc::new(Task {
                state: AtomicU8::new(QUEUED),
            }),
            job: Box::new(|| {}),
            affinity,
        };
        let mut queue = Queue {
            jobs: VecDeque::from([entry(1), entry(0)]),
            idle: vec![true, true],
            stopped: false,
        };
        assert_eq!(queue.next_worker(), Some(1));
        queue.idle[1] = false;
        assert_eq!(queue.next_worker(), Some(0));
        queue.idle[0] = false;
        assert_eq!(queue.next_worker(), None);
        queue.idle[1] = true;
        assert_eq!(queue.next_worker(), Some(1));
        queue.jobs.pop_front();
        queue.idle[0] = true;
        assert_eq!(queue.next_worker(), Some(0));
    }
}
