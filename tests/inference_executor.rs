//! 独立测试进程中顺序验证全局执行器，避免 shutdown 污染其他用例。
#![cfg(feature = "python-extension")]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use bbpe_rs::bindings::inference_executor::{Job, shutdown, submit, submit_cancellable};

const TIMEOUT: Duration = Duration::from_secs(5);

type Gate = Arc<(Mutex<bool>, Condvar)>;

fn blocking_job(gate: &Gate, started: mpsc::Sender<()>) -> Job {
    let gate = gate.clone();
    Box::new(move || {
        started.send(()).unwrap();
        let (lock, cv) = &*gate;
        let mut open = lock.lock().unwrap();
        while !*open {
            open = cv.wait(open).unwrap();
        }
    })
}

struct OpenOnDrop(Gate);

impl Drop for OpenOnDrop {
    fn drop(&mut self) {
        *self.0.0.lock().unwrap() = true;
        self.0.1.notify_all();
    }
}

struct DropWitness {
    drops: Arc<AtomicUsize>,
    done: mpsc::Sender<()>,
}

impl Drop for DropWitness {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
        self.done.send(()).unwrap();
    }
}

#[test]
fn shared_fifo_cancellation_panic_and_shutdown() {
    let n = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .clamp(1, 4);
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let release = OpenOnDrop(gate.clone());
    let (started_tx, started_rx) = mpsc::channel();
    let running = submit_cancellable(0, blocking_job(&gate, started_tx.clone())).unwrap();
    started_rx.recv_timeout(TIMEOUT).unwrap();
    assert!(!running.cancel_queued(), "运行中的任务不能按排队任务取消");

    if n > 1 {
        let (tx, rx) = mpsc::channel();
        submit(0, Box::new(move || tx.send(()).unwrap())).unwrap();
        rx.recv_timeout(TIMEOUT)
            .expect("相同亲和键的短任务被忙 worker 阻塞");
    }
    for _ in 1..n {
        submit(0, blocking_job(&gate, started_tx.clone())).unwrap();
    }
    for _ in 1..n {
        started_rx.recv_timeout(TIMEOUT).unwrap();
    }

    let captured = Arc::new(());
    let weak = Arc::downgrade(&captured);
    let (result_tx, result_rx) = mpsc::channel::<()>();
    let queued = submit_cancellable(
        0,
        Box::new(move || {
            let _input = captured;
            result_tx.send(()).unwrap();
        }),
    )
    .unwrap();
    assert!(queued.cancel_queued());
    assert!(weak.upgrade().is_none(), "取消返回时输入仍被保留");
    assert!(matches!(
        result_rx.try_recv(),
        Err(mpsc::TryRecvError::Disconnected)
    ));
    assert!(!queued.cancel_queued(), "取消不能发布两次终态");

    let mut queued_handles = Vec::new();
    for _ in 0..(64 * n) {
        queued_handles.push(submit_cancellable(0, Box::new(|| {})).unwrap());
    }
    let error = submit(0, Box::new(|| {})).expect_err("共享队列必须有界");
    assert!(error.contains("繁忙"), "{error}");
    for handle in queued_handles {
        assert!(handle.cancel_queued());
    }

    // 所有 worker 仍阻塞，取消立即腾出整个队列的容量。
    let (panic_tx, panic_rx) = mpsc::channel::<()>();
    submit(
        0,
        Box::new(move || {
            let _sender = panic_tx;
            panic!("intentional worker-health test");
        }),
    )
    .unwrap();
    drop(release);
    assert!(matches!(
        panic_rx.recv_timeout(TIMEOUT),
        Err(mpsc::RecvTimeoutError::Disconnected)
    ));
    for _ in 0..256 {
        let runs = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let (done_tx, done_rx) = mpsc::channel();
        let witness = DropWitness {
            drops: drops.clone(),
            done: done_tx,
        };
        let task_runs = runs.clone();
        let handle = submit_cancellable(
            0,
            Box::new(move || {
                task_runs.fetch_add(1, Ordering::SeqCst);
                drop(witness);
            }),
        )
        .unwrap();
        let cancelled = handle.cancel_queued();
        done_rx.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(runs.load(Ordering::SeqCst), usize::from(!cancelled));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(!handle.cancel_queued(), "竞态后的终态只能发布一次");
        assert!(matches!(
            done_rx.recv_timeout(TIMEOUT),
            Err(mpsc::RecvTimeoutError::Disconnected)
        ));
    }

    // panic 后同时阻塞 n 个任务，证明池没有悄悄缩容。
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let release = OpenOnDrop(gate.clone());
    let (started_tx, started_rx) = mpsc::channel();
    for _ in 0..n {
        submit(0, blocking_job(&gate, started_tx.clone())).unwrap();
    }
    for _ in 0..n {
        started_rx.recv_timeout(TIMEOUT).unwrap();
    }
    let captured = Arc::new(());
    let weak = Arc::downgrade(&captured);
    let (tx, rx) = mpsc::channel::<()>();
    let handle = submit_cancellable(
        0,
        Box::new(move || {
            let _input = captured;
            let _ = tx.send(());
        }),
    )
    .unwrap();
    assert!(shutdown());
    assert!(weak.upgrade().is_none(), "shutdown 必须同步释放排队输入");
    assert!(matches!(
        rx.try_recv(),
        Err(mpsc::TryRecvError::Disconnected)
    ));
    assert!(!handle.cancel_queued());
    let error = submit(0, Box::new(|| {})).expect_err("shutdown 后不应接单");
    assert!(error.contains("关闭"), "{error}");
    drop(release);
}
