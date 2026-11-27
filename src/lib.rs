pub mod cancel;
pub mod compare;
pub mod error;
pub mod external;
pub mod inference_runtime;
pub mod pool_cache;
pub mod pre_tokenizer;
pub mod tokenizer;
pub mod trainer;

pub use cancel::{CancelReason, CancelToken};
pub use error::BbpeError;
pub use tokenizer::BBPETokenizer;
pub use trainer::BBPETrainer;
pub use trainer::RuntimeConfig;
pub use trainer::TrainerConfig;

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
