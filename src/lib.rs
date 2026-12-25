//! 字节级 BPE 训练和分词。
//!
//! # 加载模型并编码
//!
//! ```no_run
//! use bbpe_rs::{BBPETokenizer, BbpeError};
//!
//! fn main() -> Result<(), BbpeError> {
//!     let tokenizer = BBPETokenizer::load("tokenizer.json")?;
//!     let text = "你好，世界！";
//!     let ids = tokenizer.encode_ordinary_checked(text)?;
//!     assert_eq!(tokenizer.decode(&ids)?, text);
//!     Ok(())
//! }
//! ```
//!
//! 普通编码不会把文本中的特殊标记解释为 special token。需要 UTF-8 字节偏移和
//! special 白名单时，用 [`BBPETokenizer::encode_checked`]；批量取 ID 时用
//! [`BBPETokenizer::encode_ordinary_batch_checked`]。优先选严格接口：它们在失败时
//! 返回错误而不是不完整结果。兼容入口 `encode`、`encode_ordinary` 及
//! `encode_ordinary_batch` 只做尽力编码。按原 token ID 分配 embedding 行时，使用
//! [`BBPETokenizer::id_span`]，而不是实际条目数 [`BBPETokenizer::vocab_size`]。
//!
//! # 训练、保存与回载
//!
//! 把语料保存为 UTF-8 文本 `corpus.txt`，每行一条。下例将模型写到当前目录，
//! 同名模型文件会被替换。`300` 是训练目标，不是实际条目数；训练可能提前停止。
//!
//! ```no_run
//! use bbpe_rs::{BBPETokenizer, BBPETrainer, BbpeError, CorpusReader, TrainerConfig};
//!
//! fn main() -> Result<(), BbpeError> {
//!     let reader = CorpusReader::Text { filepath: "corpus.txt".into() };
//!     let mut trainer = BBPETrainer::new(TrainerConfig::new(300), None)?;
//!     trainer.train(&reader)?;
//!     trainer.save("tokenizer.json")?;
//!     let tokenizer = BBPETokenizer::load("tokenizer.json")?;
//!     let ids = tokenizer.encode_ordinary_checked("你好，世界！")?;
//!     assert_eq!(tokenizer.decode(&ids)?, "你好，世界！");
//!     Ok(())
//! }
//! ```
//!
//! # 接口边界
//!
//! - **常规集成**：优先使用根模块导出的训练器、分词器、配置、语料 reader、取消令牌和
//!   错误类型。Rust `train` 不自动执行 CLI 的采样与内存预检流程；分开采样可用
//!   [`sampling::sample_lines`]。
//! - **底层模型访问**：`trainer.state` 保留给高级调用方和诊断。直接调用
//!   `trainer.state.save` 不检查训练是否完成；请用 [`BBPETrainer::save`] 保存成品。
//! - **实现与诊断**：`bench_variant`、`inference_runtime`、`pool_cache`、`external`，
//!   以及训练/推理的观测钩子、计数器和实验开关不是面向常规集成的稳定接口。
//! - **命令行**：[`cli`] 供可执行程序复用，可能读写标准流和操作进程级资源。
//!   在库中训练、加载和编码请直接调用核心 API，不要通过 CLI 分发层。
//!
//! [`BbpeError`] 保持可穷举以兼容现有代码；只处理特定错误的调用方建议为未知错误保留传播分支。

/// 绑定成本归因用的分配计数器（仅 `bench-attribution` 构建）。
///
/// 用全局分配器钩子统计**整个进程**的分配次数与字节，供 Python 侧的归因脚本在
/// 一段调用前后做差。会进入所有热路径（一次原子加），绝不用于发布产物。
#[cfg(feature = "bench-attribution")]
pub mod bench_alloc {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicU64, Ordering};

    static ALLOCS: AtomicU64 = AtomicU64::new(0);
    static BYTES: AtomicU64 = AtomicU64::new(0);

    pub struct Counting;

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    /// 累计的 `(分配次数, 分配字节)`；[`reset`] 清零。
    pub fn counts() -> (u64, u64) {
        (
            ALLOCS.load(Ordering::Relaxed),
            BYTES.load(Ordering::Relaxed),
        )
    }

    pub fn reset() {
        ALLOCS.store(0, Ordering::Relaxed);
        BYTES.store(0, Ordering::Relaxed);
    }
}

#[cfg(feature = "bench-attribution")]
#[global_allocator]
static BENCH_COUNTING_ALLOC: bench_alloc::Counting = bench_alloc::Counting;

pub mod cancel;
pub mod compare;
pub mod error;
/// 外排训练实现，目前面向内部与实验用途。
pub mod external;
pub mod inference_runtime;
pub mod pool_cache;
pub mod pre_tokenizer;
pub mod tokenizer;
pub mod trainer;

pub use cancel::{CancelReason, CancelToken};
pub use error::{BatchEncodeError, BbpeError};
pub use tokenizer::BBPETokenizer;
pub use trainer::BBPETrainer;
pub use trainer::RuntimeConfig;
pub use trainer::TrainerConfig;

pub mod bench_variant;
pub mod bindings;
pub mod reader;
pub mod sampling;

// 统一命令行实现（供 `bbpe` 与各单命令 bin 共用，避免行为分叉）
pub mod cli;

pub use reader::{CorpusReader, CorpusStats};

/// 编译期启用的**实验特性**列表。
///
/// 发布产物必须为空：`experiment-no-cancel-checks` 会关闭推理取消检查点
/// （Ctrl+C 不再能打断长推理），只允许出现在基准 A/B 的临时构建里。
/// 发布门禁在 `tests/installed_artifact_smoke.py` 与
/// `tests/test_release_policy.py` 两处断言其为空 / 不被任何脚本启用。
pub fn experimental_features() -> Vec<&'static str> {
    let mut enabled = Vec::new();
    if cfg!(feature = "experiment-no-cancel-checks") {
        enabled.push("experiment-no-cancel-checks");
    }
    // 绑定成本归因的对照入口只允许出现在基准构建；同样不得进入发布产物。
    if cfg!(feature = "bench-attribution") {
        enabled.push("bench-attribution");
    }
    enabled
}
