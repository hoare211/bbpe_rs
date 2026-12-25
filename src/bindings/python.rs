use pyo3::create_exception;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyDict, PyList, PyString};

// R6-1 P2：程序化取消 / 超时使用独立异常类型，便于用户与 KeyboardInterrupt 区分。
// 信号路径仍原样返回 signal handler 抛出的 PyErr。
create_exception!(bbpe_tokenizer.bbpe_rs, TrainingCancelled, PyRuntimeError);
create_exception!(bbpe_tokenizer.bbpe_rs, CorpusFileError, PyRuntimeError);
create_exception!(bbpe_tokenizer.bbpe_rs, ModelLoadError, PyValueError);
create_exception!(bbpe_tokenizer.bbpe_rs, ModelSaveError, PyRuntimeError);
use std::collections::HashSet;
use std::ffi::CStr;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::cancel::{CancelReason, CancelToken};
use crate::cli::util::{
    PEAK_MEM_FACTOR, TempFileGuard, available_ram_bytes, ensure_parent, exceeds_memory_budget,
    human_bytes, same_path, temp_path, validate_output_paths,
};
use crate::compare::{CompareReport, DEFAULT_AT, compare_states};
use crate::error::BbpeError;
use crate::pre_tokenizer::PreTokenizer;
use crate::sampling::{SampleOperation, SampleParams, sample_lines_with_context};
use crate::tokenizer::{BBPETokenizer, BpeState, LoadOptions, SamplingMeta, SaveOptions};
use crate::trainer::BBPETrainer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};

use crate::reader::{CorpusReader, CorpusStats};
// 引入

use crate::trainer::{RuntimeConfig, TrainerConfig};

use crate::tokenizer::Encoding as RustEncoding;

/// 编码结果，包含只读 `ids`、`tokens` 和 `offsets` 属性。
///
/// `offsets` 是原文 UTF-8 的半开字节区间，不是 Python 字符下标。
/// `tokens` 仅用于展示：一个 token 可能只含半个 UTF-8 字符，此时显示替换字符。
/// 要还原原文，请调用 `tokenizer.decode(result.ids)`，不要拼接 `tokens`。
#[pyclass(name = "Encoding", module = "bbpe_tokenizer.bbpe_rs", get_all)]
pub struct PyEncoding {
    pub ids: Vec<i32>,
    pub tokens: Vec<String>,
    pub offsets: Vec<(usize, usize)>,
}

// 优雅的类型转换 trait
impl From<RustEncoding> for PyEncoding {
    fn from(enc: RustEncoding) -> Self {
        Self {
            ids: enc.ids,
            tokens: enc.tokens,
            offsets: enc.offsets,
        }
    }
}

// 【统一的 Flavor 枚举】
#[pyclass(
    name = "PatternFlavor",
    module = "bbpe_tokenizer.bbpe_rs",
    from_py_object
)]
#[derive(Clone)]
pub enum PyPatternFlavor {
    Gpt4(),
    Llama3(),
    Custom { pattern: String },
}

#[pymethods]
impl PyPatternFlavor {
    #[staticmethod]
    pub fn gpt4() -> Self {
        Self::Gpt4()
    }
    #[staticmethod]
    pub fn llama3() -> Self {
        Self::Llama3()
    }
    #[staticmethod]
    pub fn custom(pattern: String) -> Self {
        Self::Custom { pattern }
    }
}

// =========================================================
// 暴露 PreTokenizer 给 Python
// =========================================================
/// 预分词器（pattern 的直接载体）。
///
/// 存在意义：此前 Python 侧**只能训练时设 pattern、却无法在编码前验证它**。
/// pattern 的"全文覆盖"约束（未被任何匹配覆盖的字节会被静默丢弃，见
/// `PreTokenizer::tokenize_with_checked`）只能在 Rust 侧触发，用户拿到的是
/// "某些字符凭空消失"的编码结果。本类提供 `pre_tokenize` /
/// `pre_tokenize_checked` 两个预览入口，把这件事变成可观测、可断言的。
#[pyclass(name = "PreTokenizer", module = "bbpe_tokenizer.bbpe_rs")]
pub struct PyPreTokenizer {
    pub(crate) inner: PreTokenizer,
}

#[pymethods]
impl PyPreTokenizer {
    #[new]
    #[pyo3(signature = (pattern, max_chunk_bytes=None))]
    fn new(pattern: &str, max_chunk_bytes: Option<usize>) -> PyResult<Self> {
        if pattern.is_empty() {
            return Err(PyValueError::new_err("预分词 pattern 不能为空"));
        }
        let inner = match max_chunk_bytes {
            Some(n) => PreTokenizer::with_max_chunk_bytes(pattern, n),
            None => PreTokenizer::new(pattern),
        }
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// 预览切分结果（**非严格**，与 Rust `PreTokenizer::pre_tokenize` 同口径）：
    /// 未被 pattern 覆盖的间隙会被**静默丢弃**。要求"必须全覆盖"请用
    /// [`Self::pre_tokenize_checked`]。
    ///
    /// 返回 `[(bytes, start_offset), ...]`；`bytes` 是该片的原始字节（UTF-8，
    /// 切分点保证落在字符边界上）。
    fn pre_tokenize<'py>(&self, py: Python<'py>, text: &str) -> Vec<(Bound<'py, PyBytes>, usize)> {
        self.inner
            .pre_tokenize(text)
            .into_iter()
            .map(|(bytes, at)| (PyBytes::new(py, bytes), at))
            .collect()
    }

    /// 严格切分：pattern 未覆盖全部文本时抛 `RuntimeError`，消息里带缺失的
    /// 字节区间与内容样本。
    ///
    /// 这是 Python 侧**唯一**能事前验证自定义 pattern 的入口 —— 训练与编码
    /// 的 `*_checked` 路径要到真正处理语料时才会暴露问题。
    fn pre_tokenize_checked<'py>(
        &self,
        py: Python<'py>,
        text: &str,
    ) -> PyResult<Vec<(Bound<'py, PyBytes>, usize)>> {
        let mut out = Vec::new();
        self.inner
            .tokenize_with_checked(text, |bytes, at| {
                out.push((PyBytes::new(py, bytes), at));
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(out)
    }

    #[getter]
    fn pattern(&self) -> &str {
        self.inner.pattern()
    }

    #[getter]
    fn max_chunk_bytes(&self) -> usize {
        self.inner.max_chunk_bytes()
    }
}

// =========================================================
// 暴露 TrainerConfig 给 Python
// =========================================================
#[pyclass(
    name = "TrainerConfig",
    module = "bbpe_tokenizer.bbpe_rs",
    from_py_object
)]
#[derive(Clone)]
pub struct PyTrainerConfig {
    pub(crate) inner: TrainerConfig,
}

#[pymethods]
impl PyTrainerConfig {
    #[new]
    pub fn new(vocab_size: usize) -> Self {
        Self {
            inner: TrainerConfig::new(vocab_size),
        }
    }

    pub fn with_pattern(
        mut slf: PyRefMut<'_, Self>,
        flavor: PyPatternFlavor,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let pattern_str = match &flavor {
            PyPatternFlavor::Gpt4() => crate::pre_tokenizer::PATTERN_GPT4.to_string(),
            PyPatternFlavor::Llama3() => crate::pre_tokenizer::PATTERN_LLAMA3.to_string(),
            PyPatternFlavor::Custom { pattern } => pattern.clone(),
        };
        if pattern_str.is_empty() {
            return Err(PyValueError::new_err("预分词 pattern 不能为空"));
        }
        slf.inner.pre_tokenizer_pattern = pattern_str;
        Ok(slf)
    }

    pub fn with_min_frequency(
        mut slf: PyRefMut<'_, Self>,
        freq: u32,
    ) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.min_frequency = freq;
        Ok(slf) // 使得可以在 Python 端进行连缀调用：config.with_min_frequency(2)
    }

    pub fn with_special_tokens(
        mut slf: PyRefMut<'_, Self>,
        tokens: Vec<String>,
    ) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.special_tokens = tokens;
        Ok(slf)
    }

    // ---------- 读取面 ----------
    // 此前 Python 侧**只写不读**：设了 pattern/min_frequency 之后无法取回，
    // 断言/日志/复现都只能靠 Python 变量自己另存一份，很容易与实际生效值脱节。
    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }

    #[getter]
    fn min_frequency(&self) -> u32 {
        self.inner.min_frequency
    }

    #[getter]
    fn special_tokens(&self) -> Vec<String> {
        self.inner.special_tokens.clone()
    }

    /// 当前生效的预分词正则原文（`with_pattern` 写入的那份）。
    #[getter]
    fn pattern(&self) -> &str {
        &self.inner.pre_tokenizer_pattern
    }
}

// =========================================================
// 暴露 RuntimeConfig 给 Python
// =========================================================
#[pyclass(
    name = "RuntimeConfig",
    module = "bbpe_tokenizer.bbpe_rs",
    from_py_object
)]
// 同时派生 Default：clippy::new_without_default 指出存在 `new()` 却无 `Default`。
// 内层 `RuntimeConfig` 已实现 Default，故派生即可。
#[derive(Clone, Default)]
pub struct PyRuntimeConfig {
    pub(crate) inner: RuntimeConfig,
}

#[pymethods]
impl PyRuntimeConfig {
    /// 构造默认配置。
    ///
    /// 同时实现 [`Default`]（clippy::new_without_default）：pyo3 侧不需要它，
    /// 但"有无默认构造"是类型是否自洽的一部分，补上更符合 Rust 惯例，
    /// 也让 Python 之外的 Rust 调用方不必重复默认值。
    #[new]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_batch_size(
        mut slf: PyRefMut<'_, Self>,
        size: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.batch_size = size;
        Ok(slf)
    }

    pub fn with_num_shards(
        mut slf: PyRefMut<'_, Self>,
        shards: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.num_shards = shards;
        Ok(slf)
    }

    pub fn with_parallel_index(
        mut slf: PyRefMut<'_, Self>,
        parallel: bool,
    ) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.parallel_index_build = parallel;
        Ok(slf)
    }

    /// 单 chunk 字节上限（`0` = 不切分）。
    ///
    /// m4 之后该值**真正参与预分词切分**（`trainer.rs` 把它接到
    /// `PreTokenizer::with_max_chunk_bytes`，并写进 `meta.train.max_chunk_bytes`），
    /// 但 Python 侧此前完全没有入口 —— 于是同一个模型用 CLI 训练与用 Python
    /// 训练会得到不同的分块行为，且无法在 Python 里复现前者。本方法补齐该口子。
    pub fn with_max_chunk_bytes(
        mut slf: PyRefMut<'_, Self>,
        bytes: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.max_chunk_bytes = bytes;
        Ok(slf)
    }

    // ---------- 读取面 ----------
    #[getter]
    fn batch_size(&self) -> usize {
        self.inner.batch_size
    }

    #[getter]
    fn num_shards(&self) -> usize {
        self.inner.num_shards
    }

    #[getter]
    fn parallel_index(&self) -> bool {
        self.inner.parallel_index_build
    }

    #[getter]
    fn max_chunk_bytes(&self) -> usize {
        self.inner.max_chunk_bytes
    }
}

// ---------- 新增 Python 侧的 Reader 类 ----------
/// 行迭代器：Python 侧 `for line in reader.iter_lines()` 的载体。
///
/// `unsendable`：底层是 `Box<dyn Iterator<Item = String>>`（无 `Send` 约束），
/// 强制要求线程亲和，避免把文件句柄搬过线程后读到未定义状态。
#[pyclass(name = "LineIterator", module = "bbpe_tokenizer.bbpe_rs", unsendable)]
pub struct PyLineIter {
    inner: Box<dyn Iterator<Item = String>>,
}

#[pymethods]
impl PyLineIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<String> {
        slf.inner.next()
    }
}

/// 核心以 UTF-8 字符串保存路径；转换时不能损失字节或修改路径。
struct PyPath(String);

impl FromPyObject<'_, '_> for PyPath {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        if let Ok(path) = ob.cast::<PyString>() {
            return Ok(Self(path.to_str()?.to_owned()));
        }
        let path = ob.py().import("os")?.call_method1("fspath", (ob,))?;
        let path = path.cast::<PyString>().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err("路径应为 str 或返回 str 的 os.PathLike")
        })?;
        Ok(Self(path.to_str()?.to_owned()))
    }
}

fn corpus_file_error(path: &str, e: impl std::fmt::Display) -> PyErr {
    CorpusFileError::new_err(format!(
        "读取语料 {path:?} 失败（IO 错误）：{e}。请检查文件路径与读权限。"
    ))
}

fn preflight_sample_outputs(src: &str, outputs: &[(&str, &str)]) -> PyResult<()> {
    for &(flag, path) in outputs {
        if same_path(src, path) {
            return Err(PyValueError::new_err(format!(
                "{flag} {path:?} 不能指向原始输入语料 {src:?}"
            )));
        }
    }
    validate_output_paths(outputs).map_err(PyValueError::new_err)
}

fn sample_output_error(
    action: &str,
    path: &std::path::Path,
    error: impl std::fmt::Display,
) -> PyErr {
    PyRuntimeError::new_err(format!(
        "{action}失败：采样输出 {}：{error}。请检查目标的父目录是否存在且可写。",
        path.display()
    ))
}

fn create_sample_staging(path: &std::path::Path) -> PyResult<(File, PathBuf)> {
    let s = path
        .to_str()
        .ok_or_else(|| PyValueError::new_err("采样路径不是 UTF-8"))?;
    crate::tokenizer::create_staging_file(s)
        .map_err(|e| sample_output_error("创建暂存文件", path, e))
}

fn sample_io_error(
    operation: SampleOperation,
    error: std::io::Error,
    input: &str,
    train: &std::path::Path,
    heldout: Option<&std::path::Path>,
) -> PyErr {
    use SampleOperation::*;
    match operation {
        Cancel => PyRuntimeError::new_err(error.to_string()),
        Validate => PyValueError::new_err(error.to_string()),
        Read => corpus_file_error(input, error),
        WriteTrain => sample_output_error("写入暂存文件", train, error),
        FlushTrain => sample_output_error("刷新暂存文件", train, error),
        WriteHeldout | FlushHeldout => sample_output_error(
            if operation == WriteHeldout {
                "写入暂存文件"
            } else {
                "刷新暂存文件"
            },
            heldout.expect("held-out 写入需要输出路径"),
            error,
        ),
    }
}

fn corpus_file_size(reader: &CorpusReader) -> PyResult<u64> {
    let path = reader.filepath();
    let metadata = std::fs::metadata(path).map_err(|e| corpus_file_error(path, e))?;
    // FIFO 等非普通文件仍可由 reader 消费，只是不提供可用的长度。
    if metadata.is_dir() {
        return Err(corpus_file_error(path, "目标是目录，请提供语料文件"));
    }
    Ok(metadata.len())
}

/// 两个 Reader 类共用的行迭代构造。
fn iter_lines_of(reader: &CorpusReader) -> PyResult<PyLineIter> {
    // File::open 在部分平台允许打开目录，随后才发生读取错误。
    corpus_file_size(reader)?;
    reader
        .iter_lines()
        .map(|inner| PyLineIter { inner })
        .map_err(|e| corpus_file_error(reader.filepath(), e))
}

fn model_save_error(path: &str, error: BbpeError) -> PyErr {
    match error {
        BbpeError::IoError(_) => ModelSaveError::new_err(format!(
            "保存模型到 {path:?} 失败：{error}。请先创建父目录，并检查写权限。"
        )),
        _ => PyRuntimeError::new_err(error.to_string()),
    }
}

#[pyclass(name = "TextFileReader", module = "bbpe_tokenizer.bbpe_rs")]
pub struct PyTextFileReader {
    pub(crate) inner: CorpusReader,
}
#[pymethods]
impl PyTextFileReader {
    #[new]
    fn new(filepath: PyPath) -> Self {
        Self {
            inner: CorpusReader::Text {
                filepath: filepath.0,
            },
        }
    }

    /// 逐行读取原始语料（只读预览；训练仍走 `BBPETrainer.train`，
    /// 那条路径带批量聚合与统计，语义不同）。
    fn iter_lines(&self) -> PyResult<PyLineIter> {
        iter_lines_of(&self.inner)
    }

    #[getter]
    fn filepath(&self) -> String {
        self.inner.filepath().to_string()
    }

    /// `"text"` —— 与 Rust `CorpusReader::kind()` 同源。
    #[getter]
    fn kind(&self) -> &'static str {
        self.inner.kind()
    }

    /// 语料字节数；找不到文件或路径指向目录时抛 CorpusFileError。
    #[getter]
    fn file_size(&self) -> PyResult<u64> {
        corpus_file_size(&self.inner)
    }
}

#[pyclass(name = "JsonlFileReader", module = "bbpe_tokenizer.bbpe_rs")]
pub struct PyJsonlFileReader {
    pub(crate) inner: CorpusReader,
}

#[pymethods]
impl PyJsonlFileReader {
    #[staticmethod]
    fn static_text(filepath: PyPath) -> Self {
        Self {
            inner: CorpusReader::JsonlStaticText {
                filepath: filepath.0,
            },
        }
    }

    #[staticmethod]
    #[pyo3(signature = (filepath, separator="\n"))]
    fn static_conversations(filepath: PyPath, separator: &str) -> Self {
        Self {
            inner: CorpusReader::JsonlStaticConversations {
                filepath: filepath.0,
                sep: separator.to_string(),
            },
        }
    }

    /// 动态模式引擎：完美消化用户的 Schema
    ///
    /// n1：**按 dict 的插入顺序**构建规则。
    /// 原签名为 `HashMap<String, (String, String)>`，PyO3 把 Python dict 转成
    /// Rust HashMap 时会丢弃插入顺序；而 `CorpusReader::JsonlDynamic` 的
    /// schema_rules 语义是"按顺序逐个尝试、命中即提取"⟹ 多字段时到底命中哪个
    /// 字段会随 Rust HashMap 的随机迭代序漂移，同一份脚本两次运行可能读出
    /// 不同结果——这与项目"确定性/可复现"的底线直接冲突。
    /// 改为接收 `PyDict` 并按插入序遍历，顺序即用户书写顺序。
    #[staticmethod]
    fn dynamic(filepath: PyPath, schema: &Bound<'_, PyDict>) -> PyResult<Self> {
        let mut schema_rules = Vec::new();
        for (_key, value) in schema.iter() {
            let (path, ty): (String, String) = value.extract()?;
            let pointers = crate::reader::parse_dynamic_path(&path)
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
            schema_rules.push((pointers, ty.to_lowercase()));
        }

        Ok(Self {
            inner: CorpusReader::JsonlDynamic {
                filepath: filepath.0,
                schema_rules,
            },
        })
    }

    /// 逐行读取（按该 reader 的提取规则返回 `str`：static_text 取 `text` 字段、
    /// static_conversations 拼接多轮、dynamic 按 schema 命中即取）。
    fn iter_lines(&self) -> PyResult<PyLineIter> {
        iter_lines_of(&self.inner)
    }

    #[getter]
    fn filepath(&self) -> String {
        self.inner.filepath().to_string()
    }

    #[getter]
    fn kind(&self) -> &'static str {
        self.inner.kind()
    }

    /// 语料字节数；找不到文件或路径指向目录时抛 CorpusFileError。
    #[getter]
    fn file_size(&self) -> PyResult<u64> {
        corpus_file_size(&self.inner)
    }
}

// 自动类型转换枚举：用于接受 Python 任意类型的 Reader
#[derive(FromPyObject)]
pub enum PyReaderInput<'py> {
    Text(PyRef<'py, PyTextFileReader>),
    Jsonl(PyRef<'py, PyJsonlFileReader>),
}

/// R6-1 P2：可从任意 Python 线程 / 信号处理器调用的取消令牌。
///
/// 与训练器解耦的好处：信号处理器里调 `token.cancel()` 不会撞 PyO3 的
/// 对象借用（训练态已在 worker 线程，Python 侧只共享这个 Arc）。
#[pyclass(name = "CancellationToken", module = "bbpe_tokenizer.bbpe_rs")]
pub struct PyCancelToken {
    inner: Arc<CancelToken>,
}

#[pymethods]
impl PyCancelToken {
    #[new]
    fn new() -> Self {
        Self {
            inner: Arc::new(CancelToken::new()),
        }
    }

    /// 请求取消。可重复调用；取消原因以第一次为准。
    fn cancel(&self) {
        self.inner.cancel(CancelReason::User);
    }

    #[getter]
    fn cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }

    #[getter]
    fn reason(&self) -> &'static str {
        reason_str(self.inner.reason())
    }

    #[getter]
    fn merges_done(&self) -> usize {
        self.inner.progress()
    }
}

/// `py.check_signals()` 只在主线程生效。非主线程调用 `train()` 时发一条
/// 自解释的告警，把「Ctrl+C 没反应」变成「文档告诉我该传 token」。
fn is_main_thread(py: Python<'_>) -> bool {
    let Ok(threading) = py.import("threading") else {
        return true;
    };
    match (
        threading.call_method0("current_thread"),
        threading.call_method0("main_thread"),
    ) {
        (Ok(cur), Ok(main)) => cur.is(&main),
        _ => true,
    }
}

// ---------------- R6-1 P1：worker 线程 + 主线程信号泵 ----------------

enum PyTrainError {
    Core(BbpeError),
    Binding(PyErr),
}

impl From<PyErr> for PyTrainError {
    fn from(error: PyErr) -> Self {
        Self::Binding(error)
    }
}

/// 采样/预检/训练**整体**在 worker 内完成，主线程信号泵覆盖全流程。
/// 临时样本文件的 `TempFileGuard` 是 worker 的局部变量，worker 结束时
/// （成功 / 失败 / 取消）自动 drop —— 不依赖 `wait_cleanup()` 回压。
type TrainOutcome = (
    Result<(), PyTrainError>,
    BBPETrainer,
    Arc<CorpusStats>,
    Option<SamplingMeta>, // 只在训练成功时据实写入 G1 出身信息
    bool,                 // precheck_skipped：可用内存读不到，需主线程告警
    Vec<PathBuf>,         // 采样已提交的路径，训练失败时需说明仍保留
    Instant,
);

/// 训练态整体 move 进 worker 线程；`inner` 为 `None` 表示「训练进行中」或
/// 「训练已取消、状态已丢弃」。两种情况都不存在可保存的半截 state。
///
/// 取消后不 join worker（让几十 GB 训练态在后台释放），句柄暂存在 `cleanup`，
/// 由 `wait_cleanup()` 或下一次 `train()`/`reset()` 回压，避免旧状态与
/// 新一轮训练同时占据内存导致双份峰值 OOM。
///
/// `TrainerConfig.with_*` / `RuntimeConfig.with_*` 原地修改并返回同一对象；
/// 构造训练器时复制配置快照。建议按关键字传训练选项：
/// `trainer.train(reader, sample_rate=1.0, max_bytes=1024)`。
///
/// 普通输入错误（如文件不存在）可修正 reader 后直接重试。成功完成（即使
/// 0 次合并）后必须先 `reset()` 再训练。取消或超时返回不代表后台已经释放
/// 资源，可用 `wait_cleanup()` 等待；再训练需 `reset()` 并换一个令牌。
#[pyclass(name = "BBPETrainer", module = "bbpe_tokenizer.bbpe_rs")]
pub struct PyBBPETrainer {
    inner: Mutex<Option<BBPETrainer>>,
    cleanup: Mutex<Option<JoinHandle<TrainOutcome>>>,
    config: Mutex<(TrainerConfig, RuntimeConfig)>,
    operation: Mutex<()>,
}

impl PyBBPETrainer {
    fn lock_inner(&self) -> MutexGuard<'_, Option<BBPETrainer>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn lock_cleanup(&self) -> MutexGuard<'_, Option<JoinHandle<TrainOutcome>>> {
        self.cleanup.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// 等待上一次取消的后台释放完成；没有未完成任务时是 no-op。
    fn join_cleanup(&self, py: Python<'_>) {
        py.detach(|| {
            // 锁覆盖 join 和返回态析构：并发回压不能在清理完成前返回。
            // 获取锁也必须释放 GIL，避免另一个 Python 调用持 GIL 等锁。
            let mut cleanup = self.lock_cleanup();
            if let Some(handle) = cleanup.take() {
                drop(handle.join());
            }
        });
    }

    fn no_state_error() -> PyErr {
        PyRuntimeError::new_err(
            "没有可用的训练状态：训练进行中，或上次训练已被取消。\
             请调用 reset() 或新建 trainer",
        )
    }
}

fn reason_str(r: CancelReason) -> &'static str {
    match r {
        CancelReason::Signal => "signal",
        CancelReason::User => "user",
        CancelReason::Timeout => "timeout",
        CancelReason::None => "unknown",
    }
}

/// 构造取消异常：优先**原样**返回 signal handler 抛出的 PyErr，再附加
/// provenance 属性。不落盘、不改模型契约。
fn build_cancel_error(
    py: Python<'_>,
    signal_err: Option<PyErr>,
    token: &CancelToken,
    stats: &CorpusStats,
    started: Instant,
) -> PyErr {
    let err = signal_err.unwrap_or_else(|| match token.reason() {
        CancelReason::Signal => pyo3::exceptions::PyKeyboardInterrupt::new_err("训练已取消"),
        CancelReason::Timeout => {
            TrainingCancelled::new_err("训练超时已取消；请调用 reset() 或新建 trainer 重新训练")
        }
        _ => TrainingCancelled::new_err("训练已取消；请调用 reset() 或新建 trainer 重新训练"),
    });

    let (total_lines, total_bytes, skipped, replaced) = stats.snapshot();
    let d = PyDict::new(py);
    let _ = d.set_item("total_lines", total_lines);
    let _ = d.set_item("total_bytes", total_bytes);
    let _ = d.set_item("skipped_lines", skipped);
    let _ = d.set_item("replacement_chars", replaced);

    let value = err.value(py);
    let _ = value.setattr("merges_done", token.progress());
    let _ = value.setattr("reason", reason_str(token.reason()));
    let _ = value.setattr("elapsed_secs", started.elapsed().as_secs_f64());
    let _ = value.setattr("corpus_stats", &d);
    err
}

/// 推理侧可中断阈值：短任务（P99 微秒级）走零开销原路径，只有长文本/大批
/// decode 才值得起 worker 线程。
const INFERENCE_INTERRUPT_BYTES: usize = 1 << 20;
const INFERENCE_INTERRUPT_IDS: usize = 200_000;

thread_local! {
    /// 当前线程是否正处于「等待长任务 + 泵信号」的循环内。
    ///
    /// Python 信号处理器在主线程执行，处理器里再次调用本库时若继续提交到
    /// 执行器，就可能出现「外层任务占住 worker、内层任务排队等同一批 worker」
    /// 的循环等待。命中该标记的嵌套调用一律退回原线程直执行。
    static IN_INFERENCE_PUMP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline]
fn in_inference_pump() -> bool {
    IN_INFERENCE_PUMP.with(|f| f.get())
}

/// RAII 守卫：任何返回路径（含异常传播）都会复位标记。
struct PumpGuard;

impl PumpGuard {
    fn enter() -> Self {
        IN_INFERENCE_PUMP.with(|f| f.set(true));
        Self
    }
}

impl Drop for PumpGuard {
    fn drop(&mut self) {
        IN_INFERENCE_PUMP.with(|f| f.set(false));
    }
}

/// 长推理任务的统一可中断执行器（S8）。
///
/// - 短输入：`py.detach` 原路径，不碰执行器。
/// - 长输入：提交到进程级有界执行器，worker 只跑纯 Rust 计算；主线程以
///   「完成通知 + 20ms 超时」泵 Python 信号，等待期间释放 GIL。
/// - 取消：保存原始 `PyErr` → 置 `CancelToken` → 等 worker 收拢 → 返回原异常。
///   worker 不会被丢弃继续空转，返回前计算一定已经停止。
/// - 重入：信号处理器内的嵌套调用由 [`IN_INFERENCE_PUMP`] 拦下，改走原线程
///   直执行，从结构上避免「外层占住 worker、内层排队等同一批 worker」。
fn run_inference_interruptible<R, F>(
    py: Python<'_>,
    long_enough: bool,
    affinity: usize,
    work: F,
) -> PyResult<R>
where
    R: Send + 'static,
    F: FnOnce(&CancelToken) -> PyResult<R> + Send + 'static,
{
    crate::inference_runtime::check_process().map_err(PyRuntimeError::new_err)?;
    // 每次调用新建令牌：取消只对本次调用有效，绝不跨调用泄漏状态。
    let token = Arc::new(CancelToken::new());

    // 短任务，或「信号处理器内的重入调用」：原线程直执行，不入执行器。
    // 重入调用无法再泵信号（外层正在泵），属于既定的降级语义。
    if !long_enough || in_inference_pump() {
        let token = token.clone();
        return py.detach(move || work(&token));
    }

    // Receiver 不是 Sync，包一层 Mutex 才能进入 `py.detach` 的闭包；
    // 每 20ms 一次加锁的成本相对编码工作可忽略。
    let (tx, rx) = std::sync::mpsc::channel::<PyResult<R>>();
    let rx = Arc::new(Mutex::new(rx));
    // 长任务提交到进程级有界执行器：worker 常驻，因此其线程局部
    // BPE_SCRATCH / CHUNK_MEMO 可跨调用复用（不再每次从零开始）。
    let worker_token = token.clone();
    let job: crate::bindings::inference_executor::Job = Box::new(move || {
        // worker 只执行纯 Rust 计算与取消位检查，不接触任何 Python API。
        let _ = tx.send(work(&worker_token));
    });
    let task = py
        .detach(|| crate::bindings::inference_executor::submit_cancellable(affinity, job))
        .map_err(PyRuntimeError::new_err)?;

    #[cfg(feature = "bench-attribution")]
    if DLPACK_SIGNAL_QUEUED.with(|v| v.replace(false)) {
        assert!(
            task.is_queued(),
            "injection requires a confirmed queued task"
        );
        unsafe {
            pyo3::ffi::PyErr_SetInterrupt();
        }
    }

    // 从这里到返回，本线程处于“泵循环内”：handler 重入的推理调用改走直执行。
    let _pump = PumpGuard::enter();

    // 主线程：完成通知 + 超时；超时拍上泵一次信号。任务完成即唤醒，
    // 不会再出现「已完成却仍睡满 20ms」的等待。
    let mut pending: Option<PyErr> = None;
    loop {
        // 关键：等待必须在释放 GIL 的状态下进行，否则 worker 之外的任何线程
        // （包括 Python 信号处理器）都无法推进；返回后本线程重新持有 GIL。
        let recv = py.detach(|| {
            let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
            guard.recv_timeout(Duration::from_millis(20))
        });
        match recv {
            Ok(result) => {
                // 原始 Python 异常优先于 worker 的取消错误：用户看到的是
                // KeyboardInterrupt/自定义异常，而不是内部 Cancelled。
                if let Some(err) = pending {
                    return Err(err);
                }
                return result;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if pending.is_none() {
                    // 此刻持有 GIL，可直接检查信号（无需 attach）。
                    if let Err(e) = py.check_signals() {
                        // 置位后 worker 会在下一个检查点退出；这里继续等待收拢，
                        // 不提前返回 —— 返回前必须保证本次计算已经停止。
                        token.cancel(CancelReason::Signal);
                        if py.detach(|| task.cancel_queued()) {
                            return Err(e);
                        }
                        pending = Some(e);
                    }
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                if let Some(err) = pending {
                    return Err(err);
                }
                return Err(PyRuntimeError::new_err(
                    "推理任务异常退出（worker panic 或执行器已关闭）",
                ));
            }
        }
    }
}

// ---------- 绑定成本归因的对照入口（仅 bench-attribution 构建） ----------
//
// 这些入口不进入稳定 API：`bench-attribution` 会出现在 EXPERIMENTAL_FEATURES，
// 安装态冒烟与发布门禁据此拒绝包含它们的产物。用途只有两个：
//   1. 同一条调度/取消路径上“只返回长度”，用来剥离 Python 列表物化成本；
//   2. 把已编码的 ID 缓存下来，单独测量物化本身。
#[cfg(feature = "bench-attribution")]
#[pyclass]
pub struct BenchCachedIds {
    ids: Vec<i32>,
}

/// 拥有连续 `i32` 的只读编码结果。
///
/// 用于避免把大批量 ID 物化成 Python `list[int]`：支持 `len()`、整数索引、
/// `to_list()` 与 buffer protocol（`memoryview` / `numpy.frombuffer` 可零拷贝消费）。
///
/// 内存契约：
/// - `ids` 在对象存活期间地址固定，不 push/resize/替换；
/// - buffer view 通过 `Py_buffer.obj` 持有本对象强引用，因此 `shape`/`strides`
///   的地址在 view 生命周期内始终有效；
/// - 拒绝可写请求，不提供可变别名；
/// - 仅支持一维、原生字节序的 `int32`，不是跨机器序列化格式。
#[pyclass]
pub struct TokenBuffer {
    ids: Box<[i32]>,
    shape: [isize; 1],
    strides: [isize; 1],
}

impl TokenBuffer {
    fn from_vec(ids: Vec<i32>) -> Self {
        let n = ids.len() as isize;
        Self {
            ids: ids.into_boxed_slice(),
            shape: [n],
            strides: [std::mem::size_of::<i32>() as isize],
        }
    }
}

#[pymethods]
impl TokenBuffer {
    fn __len__(&self) -> usize {
        self.ids.len()
    }

    fn __getitem__(&self, idx: isize) -> PyResult<i32> {
        let n = self.ids.len() as isize;
        let i = if idx < 0 { idx + n } else { idx };
        if i < 0 || i >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "TokenBuffer 索引越界",
            ));
        }
        Ok(self.ids[i as usize])
    }

    /// 显式物化成 Python 列表。
    ///
    /// **中断边界（既定限制）**：这是一次不可分割的批量转换，转换期间不响应
    /// 信号。实测 1218 万 token 约 0.44s；分块“建子列表 + extend”只增加约 13%
    /// 开销，但跨线程 SIGINT 在 C 调用内部仍会延迟到转换返回后才生效，因此
    /// 分块并不能提供可信的提前中止，反而放大成本——故保持单次转换。
    ///
    /// 信号本身不会丢失：转换结束后会立即生效。编码阶段仍是可取消的，本限制
    /// 仅作用于用户显式调用 `to_list()` 时。
    fn to_list(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let list = PyList::new(py, &self.ids)?;
        Ok(list.into_any().unbind())
    }

    /// 只读导出：一维、4 字节有符号整型、stride 4。
    ///
    /// 安全不变量见类型注释；这里只写不读，且不暴露任何可变路径。
    unsafe fn __getbuffer__(
        slf: PyRef<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::os::raw::c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(pyo3::exceptions::PyBufferError::new_err("Py_buffer 为空"));
        }
        if flags & pyo3::ffi::PyBUF_WRITABLE != 0 {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "TokenBuffer 是只读的，不能请求可写 buffer",
            ));
        }

        let n = slf.ids.len();
        let data = slf.ids.as_ptr() as *mut std::ffi::c_void;
        let shape = slf.shape.as_ptr() as *mut isize;
        let strides = slf.strides.as_ptr() as *mut isize;
        // 先取强引用再填字段：Py_buffer.obj 由 CPython 在 releasebuffer 时 DECREF。
        let obj =
            unsafe { pyo3::Bound::<PyAny>::from_borrowed_ptr(slf.py(), slf.as_ptr()).unbind() };

        unsafe {
            std::ptr::write_bytes(view, 0, 1);
            (*view).buf = data;
            (*view).obj = obj.into_ptr();
            (*view).len = (n * std::mem::size_of::<i32>()) as isize;
            (*view).readonly = 1;
            (*view).itemsize = std::mem::size_of::<i32>() as isize;
            if flags & pyo3::ffi::PyBUF_FORMAT != 0 {
                (*view).format = c"i".as_ptr() as *mut std::os::raw::c_char;
            }
            (*view).ndim = 1;
            if flags & pyo3::ffi::PyBUF_ND == pyo3::ffi::PyBUF_ND {
                (*view).shape = shape;
            }
            if flags & pyo3::ffi::PyBUF_STRIDES == pyo3::ffi::PyBUF_STRIDES {
                (*view).strides = strides;
            }
            (*view).suboffsets = std::ptr::null_mut();
            (*view).internal = std::ptr::null_mut();
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut pyo3::ffi::Py_buffer) {}
}

// ---------- 原生 DLPack（CPU，所有权转移） ----------
//
// 只用于 `encode_*_dlpack` 这类一次性交接入口：不保留只读视图，直接在编码结果
// 上建立 `DLManagedTensor`，由 capsule 的 deleter 负责释放。因此消费者拿到的
// Tensor 可写、且与原对象不再共享，不存在“只读 buffer 被改成可写别名”的问题。

const DLPACK_DEVICE_CPU: i32 = 1;
const DLPACK_CODE_INT: u8 = 0;

#[repr(C)]
struct DlDevice {
    device_type: i32,
    device_id: i32,
}

#[repr(C)]
struct DlDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct DlTensor {
    data: *mut std::os::raw::c_void,
    device: DlDevice,
    ndim: i32,
    dtype: DlDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct DlManagedTensor {
    dl_tensor: DlTensor,
    manager_ctx: *mut std::os::raw::c_void,
    deleter: Option<unsafe extern "C" fn(*mut DlManagedTensor)>,
}

/// `managed` 必须是首字段：capsule 指针与 deleter 都依赖这一布局。
/// 必须显式 `repr(C)`，否则 Rust 可重排字段，deleter 会读到错误的函数指针。
#[repr(C)]
struct DlpackOwner {
    managed: DlManagedTensor,
    ids: Vec<i32>,
    shape: Box<[i64]>,
    strides: Box<[i64]>,
    versioned: DlManagedTensorVersioned,
    released: Arc<std::sync::atomic::AtomicUsize>,
}

impl Drop for DlpackOwner {
    fn drop(&mut self) {
        self.released
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

#[repr(C)]
struct DlVersion {
    major: u32,
    minor: u32,
}

#[repr(C)]
struct DlManagedTensorVersioned {
    version: DlVersion,
    manager_ctx: *mut std::os::raw::c_void,
    deleter: Option<unsafe extern "C" fn(*mut DlManagedTensorVersioned)>,
    flags: u64,
    dl_tensor: DlTensor,
}

unsafe extern "C" fn dlpack_versioned_deleter(ptr: *mut DlManagedTensorVersioned) {
    if !ptr.is_null() {
        let owner = unsafe { (*ptr).manager_ctx as *mut DlpackOwner };
        if !owner.is_null() {
            drop(unsafe { Box::from_raw(owner) });
        }
    }
}

#[cfg(feature = "bench-attribution")]
thread_local! {
    static DLPACK_FAIL_CAPSULE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static DLPACK_SIGNAL_PUBLICATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static DLPACK_SIGNAL_QUEUED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(feature = "bench-attribution")]
#[pyfunction]
fn _bench_dlpack_fault(fail_capsule: bool, signal_publication: bool) {
    DLPACK_FAIL_CAPSULE.with(|v| v.set(fail_capsule));
    DLPACK_SIGNAL_PUBLICATION.with(|v| v.set(signal_publication));
}

#[cfg(feature = "bench-attribution")]
#[pyfunction]
fn _bench_dlpack_layout() -> Vec<(&'static str, usize)> {
    use std::mem::{offset_of, size_of};
    vec![
        ("DLDevice", size_of::<DlDevice>()),
        ("DLDataType", size_of::<DlDataType>()),
        ("DLTensor", size_of::<DlTensor>()),
        ("DLManagedTensor", size_of::<DlManagedTensor>()),
        (
            "DLManagedTensorVersioned",
            size_of::<DlManagedTensorVersioned>(),
        ),
        ("DLTensor.data", offset_of!(DlTensor, data)),
        ("DLTensor.device", offset_of!(DlTensor, device)),
        ("DLTensor.ndim", offset_of!(DlTensor, ndim)),
        ("DLTensor.dtype", offset_of!(DlTensor, dtype)),
        ("DLTensor.shape", offset_of!(DlTensor, shape)),
        ("DLTensor.strides", offset_of!(DlTensor, strides)),
        ("DLTensor.byte_offset", offset_of!(DlTensor, byte_offset)),
        (
            "DLManagedTensorVersioned.manager_ctx",
            offset_of!(DlManagedTensorVersioned, manager_ctx),
        ),
        (
            "DLManagedTensorVersioned.deleter",
            offset_of!(DlManagedTensorVersioned, deleter),
        ),
        (
            "DLManagedTensorVersioned.flags",
            offset_of!(DlManagedTensorVersioned, flags),
        ),
        (
            "DLManagedTensorVersioned.dl_tensor",
            offset_of!(DlManagedTensorVersioned, dl_tensor),
        ),
    ]
}

#[cfg(feature = "bench-attribution")]
#[pyfunction]
fn _bench_dlpack_hold_workers(py: Python<'_>, hold: bool) -> PyResult<()> {
    static GATE: std::sync::OnceLock<Arc<(Mutex<bool>, std::sync::Condvar)>> =
        std::sync::OnceLock::new();
    let gate = GATE.get_or_init(|| Arc::new((Mutex::new(false), std::sync::Condvar::new())));
    if !hold {
        *gate.0.lock().unwrap() = false;
        gate.1.notify_all();
        DLPACK_SIGNAL_QUEUED.with(|v| v.set(false));
        return Ok(());
    }
    *gate.0.lock().unwrap() = true;
    let (tx, rx) = std::sync::mpsc::channel();
    let n = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .clamp(1, 4);
    for _ in 0..n {
        let gate = gate.clone();
        let tx = tx.clone();
        crate::bindings::inference_executor::submit(
            0,
            Box::new(move || {
                tx.send(()).unwrap();
                let mut held = gate.0.lock().unwrap();
                while *held {
                    held = gate.1.wait(held).unwrap();
                }
            }),
        )
        .map_err(PyRuntimeError::new_err)?;
    }
    py.detach(move || -> PyResult<()> {
        for _ in 0..n {
            rx.recv_timeout(Duration::from_secs(5))
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        }
        Ok(())
    })?;
    DLPACK_SIGNAL_QUEUED.with(|v| v.set(true));
    Ok(())
}

#[pyclass(module = "bbpe_tokenizer.bbpe_rs")]
pub struct DLPackTokens {
    ids: Mutex<Option<Vec<i32>>>,
    len: usize,
    released: Arc<std::sync::atomic::AtomicUsize>,
}

impl DLPackTokens {
    fn new(py: Python<'_>, ids: Vec<i32>) -> PyResult<Self> {
        #[cfg(feature = "bench-attribution")]
        if DLPACK_SIGNAL_PUBLICATION.with(|v| v.replace(false)) {
            unsafe {
                pyo3::ffi::PyErr_SetInterrupt();
            }
        }
        py.check_signals()?;
        Ok(Self {
            len: ids.len(),
            ids: Mutex::new(Some(ids)),
            released: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        })
    }
}

#[pymethods]
impl DLPackTokens {
    fn __len__(&self) -> usize {
        self.len
    }
    fn __dlpack_device__(&self) -> (i32, i32) {
        (1, 0)
    }

    #[pyo3(signature = (stream=None, *, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__(
        &self,
        py: Python<'_>,
        stream: Option<Py<PyAny>>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        if stream.is_some() {
            return Err(PyValueError::new_err("CPU export requires stream=None"));
        }
        if dl_device.is_some_and(|d| d != (1, 0)) {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "only CPU (1, 0) is supported",
            ));
        }
        if copy == Some(true) {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "copy=True is unsupported; clone the consumed tensor",
            ));
        }
        let mut guard = self
            .ids
            .lock()
            .map_err(|_| PyRuntimeError::new_err("DLPack state poisoned"))?;
        if guard.is_none() {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "DLPackTokens already consumed",
            ));
        }
        ids_into_dlpack_capsule(
            py,
            &mut guard,
            max_version.is_some_and(|v| v >= (1, 0)),
            self.released.clone(),
        )
    }

    fn _release_count(&self) -> usize {
        self.released.load(std::sync::atomic::Ordering::SeqCst)
    }
}

unsafe extern "C" fn dlpack_deleter(ptr: *mut DlManagedTensor) {
    if ptr.is_null() {
        return;
    }
    let owner = unsafe { (*ptr).manager_ctx as *mut DlpackOwner };
    if !owner.is_null() {
        // 语义：恢复 owner 的全部字段（含 ids），避免提前释放数据。
        drop(unsafe { Box::from_raw(owner) });
    }
}

/// capsule 未被消费就销毁时，按 DLPack 协议自己补一次 deleter。
///
/// 消费者成功接管后会先把 capsule 重命名为 `used_dltensor`；此时不能再释放，
/// 否则与原 Tensor 形成双重释放。
unsafe extern "C" fn dlpack_capsule_destructor(capsule: *mut pyo3::ffi::PyObject) {
    if capsule.is_null() {
        return;
    }
    let name = unsafe { pyo3::ffi::PyCapsule_GetName(capsule) };
    if name.is_null() {
        return;
    }
    let bytes = unsafe { CStr::from_ptr(name) }.to_bytes();
    if bytes != b"dltensor" && bytes != b"dltensor_versioned" {
        return;
    }
    let ptr = unsafe { pyo3::ffi::PyCapsule_GetPointer(capsule, name) };
    if ptr.is_null() {
        return;
    }
    if bytes == b"dltensor_versioned" {
        unsafe { dlpack_versioned_deleter(ptr.cast()) };
    } else {
        unsafe { dlpack_deleter(ptr.cast()) };
    }
}

fn ids_into_dlpack_capsule(
    py: Python<'_>,
    state: &mut Option<Vec<i32>>,
    versioned: bool,
    released: Arc<std::sync::atomic::AtomicUsize>,
) -> PyResult<Py<PyAny>> {
    let len = state.as_ref().unwrap().len() as i64;
    let mut owner = Box::new(DlpackOwner {
        managed: DlManagedTensor {
            dl_tensor: DlTensor {
                data: std::ptr::null_mut(),
                device: DlDevice {
                    device_type: DLPACK_DEVICE_CPU,
                    device_id: 0,
                },
                ndim: 1,
                dtype: DlDataType {
                    code: DLPACK_CODE_INT,
                    bits: 32,
                    lanes: 1,
                },
                shape: std::ptr::null_mut(),
                strides: std::ptr::null_mut(),
                byte_offset: 0,
            },
            manager_ctx: std::ptr::null_mut(),
            deleter: Some(dlpack_deleter),
        },
        ids: Vec::new(),
        released,
        shape: Box::new([len]),
        strides: Box::new([1]),
        versioned: DlManagedTensorVersioned {
            version: DlVersion { major: 1, minor: 0 },
            manager_ctx: std::ptr::null_mut(),
            deleter: Some(dlpack_versioned_deleter),
            flags: 0,
            dl_tensor: DlTensor {
                data: std::ptr::null_mut(),
                device: DlDevice {
                    device_type: 1,
                    device_id: 0,
                },
                ndim: 1,
                dtype: DlDataType {
                    code: 0,
                    bits: 32,
                    lanes: 1,
                },
                shape: std::ptr::null_mut(),
                strides: std::ptr::null_mut(),
                byte_offset: 0,
            },
        },
    });
    owner.ids = state.take().unwrap();
    // Box 落在堆上后地址固定，下面三个指针在整个交接期内有效。
    owner.managed.dl_tensor.data = if owner.ids.is_empty() {
        std::ptr::null_mut()
    } else {
        owner.ids.as_ptr() as *mut std::os::raw::c_void
    };
    owner.managed.dl_tensor.shape = owner.shape.as_mut_ptr();
    owner.managed.dl_tensor.strides = owner.strides.as_mut_ptr();
    owner.managed.manager_ctx = (&mut *owner) as *mut DlpackOwner as *mut std::os::raw::c_void;

    owner.versioned.manager_ctx = owner.managed.manager_ctx;
    owner.versioned.dl_tensor.data = owner.managed.dl_tensor.data;
    owner.versioned.dl_tensor.shape = owner.shape.as_mut_ptr();
    owner.versioned.dl_tensor.strides = owner.strides.as_mut_ptr();
    let raw = Box::into_raw(owner);
    unsafe {
        let (managed, name) = if versioned {
            (
                (&mut (*raw).versioned as *mut DlManagedTensorVersioned).cast(),
                c"dltensor_versioned".as_ptr(),
            )
        } else {
            (
                (&mut (*raw).managed as *mut DlManagedTensor).cast(),
                c"dltensor".as_ptr(),
            )
        };
        #[cfg(feature = "bench-attribution")]
        let fail = DLPACK_FAIL_CAPSULE.with(|v| v.replace(false));
        #[cfg(not(feature = "bench-attribution"))]
        let fail = false;
        let capsule = if fail {
            pyo3::exceptions::PyMemoryError::new_err("injected capsule allocation failure")
                .restore(py);
            std::ptr::null_mut()
        } else {
            pyo3::ffi::PyCapsule_New(managed, name, Some(dlpack_capsule_destructor))
        };
        if capsule.is_null() {
            let mut owner = Box::from_raw(raw);
            *state = Some(std::mem::take(&mut owner.ids));
            return Err(PyErr::fetch(py));
        }
        Ok(Bound::from_owned_ptr(py, capsule).unbind())
    }
}

#[cfg(feature = "bench-attribution")]
#[pymethods]
impl BenchCachedIds {
    fn __len__(&self) -> usize {
        self.ids.len()
    }

    /// 只做 `&[i32]` → `list[int]`，不重新编码、不复制 ID 缓冲。
    fn to_list(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let list = PyList::new(py, &self.ids)?;
        Ok(list.into_any().unbind())
    }
}

#[pymethods]
impl PyBBPETrainer {
    #[new]
    #[pyo3(signature = (trainer_config, runtime_config=None))]
    pub fn new(
        trainer_config: &PyTrainerConfig,
        runtime_config: Option<&PyRuntimeConfig>,
    ) -> PyResult<Self> {
        let tc = trainer_config.inner.clone();
        let rt = runtime_config.map(|c| c.inner.clone()).unwrap_or_default();

        // pre_tokenizer_pattern 已由 TrainerConfig 携带，BBPETrainer::new 内部会读取。
        let inner = BBPETrainer::new(tc.clone(), Some(rt.clone()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Mutex::new(Some(inner)),
            cleanup: Mutex::new(None),
            config: Mutex::new((tc, rt)),
            operation: Mutex::new(()),
        })
    }

    /// 训练（R6-1：释放 GIL + 全流程可中断 + 取消即丢弃训练态）。
    ///
    /// **采样预读 → OOM 预检 → 训练**整体在 worker 线程执行；主线程从
    /// spawn 起就进入 pump loop，每 20ms 用 `py.detach` 放开 GIL 睡一拍，
    /// 再 `check_signals()` 让 Python 信号处理器有机会运行。因此：
    ///   ① 其它 Python 线程能推进（m10 已闭环）；
    ///   ② Ctrl+C / token / timeout 在**采样预读阶段**同样生效，
    ///      `sample_lines_cancel` 每 4096 行检查令牌，底层真的停下；
    ///   ③ 取消不 join worker，异常立即返回，后续回压在无 GIL 下释放训练态。
    ///
    /// P3：`sample_rate` / `sample_seed` / `max_bytes` / `heldout_rate` /
    /// `heldout_seed` / `heldout_out` / `sample_out` 复用 CLI 的
    /// `sampling::sample_lines` 语义；`oom_precheck`（默认开启）按
    /// `9.2 × 训练语料字节数` 拦截必 OOM 的配置。可用内存读不到时显式
    /// 告警而非静默跳过。**预检失败绝不删除任何用户输入文件**（R4-1）。
    // PyO3 的 Python kwargs 必须扁平展开；拆成 Rust 结构体只会让 Python API
    // 变别扭。参数多来自「取消 + 采样 + 预检」三组各自独立的可选能力。
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (reader, cancel_token=None, timeout=None, sample_rate=None,
                        sample_seed=42, max_bytes=None, oom_precheck=None,
                        heldout_rate=0.0, heldout_seed=43, heldout_out=None,
                        sample_out=None))]
    fn train(
        &self,
        py: Python<'_>,
        reader: PyReaderInput,
        cancel_token: Option<&PyCancelToken>,
        timeout: Option<f64>,
        sample_rate: Option<f64>,
        sample_seed: u64,
        max_bytes: Option<u64>,
        oom_precheck: Option<bool>,
        heldout_rate: f64,
        heldout_seed: u64,
        heldout_out: Option<PyPath>,
        sample_out: Option<PyPath>,
    ) -> PyResult<Py<PyDict>> {
        let _operation = self.operation.try_lock().map_err(|_| {
            PyRuntimeError::new_err("训练正在进行，不能同时启动另一轮训练或 reset()")
        })?;
        let heldout_out = heldout_out.map(|p| p.0);
        let sample_out = sample_out.map(|p| p.0);
        // R08（2026-11-20 评审）：timeout 的**所有**失败形态必须在这里（还没有
        // 取走训练态、没有 spawn worker 之前）变成普通参数错误。
        // 原实现只校验"有限且 > 0"，`timeout=1e300` 能通过，随后在 worker 启动
        // 之后才 `Duration::from_secs_f64` panic —— panic 会丢弃 join handle，
        // 后台大训练态失去 `wait_cleanup()` 的回压追踪。`Instant` 的加法同样
        // 可能在超大值上溢出，故用 `checked_add`。
        let deadline: Option<Instant> = match timeout {
            None => None,
            Some(t) => {
                if !t.is_finite() || t <= 0.0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "timeout 必须是 > 0 的有限秒数",
                    ));
                }
                let dur = Duration::try_from_secs_f64(t).map_err(|_| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "timeout={t} 超出可表示范围（Duration 上限约 1.8e19 秒）"
                    ))
                })?;
                Some(Instant::now().checked_add(dur).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "timeout={t} 秒太大，超出平台 Instant 的可表示范围"
                    ))
                })?)
            }
        };
        if let Some(rate) = sample_rate {
            if !rate.is_finite() || !(0.0 < rate && rate <= 1.0) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "sample_rate 必须落在 (0, 1]",
                ));
            }
        }
        if !heldout_rate.is_finite() || !(0.0..1.0).contains(&heldout_rate) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "heldout_rate 必须落在 [0, 1)",
            ));
        }
        if heldout_rate > 0.0 && heldout_out.is_none() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "heldout_rate > 0 时必须提供 heldout_out（否则命中行会被静默丢弃）",
            ));
        }
        if heldout_rate == 0.0 && heldout_out.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "heldout_out 只有在 heldout_rate > 0 时才有效",
            ));
        }
        if max_bytes == Some(0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "max_bytes 必须大于 0；若不启用采样请省略 max_bytes",
            ));
        }
        if sample_rate.is_none()
            && heldout_rate == 0.0
            && (max_bytes.is_some() || sample_out.is_some())
        {
            return Err(PyValueError::new_err(
                "max_bytes/sample_out 只在采样时有效；请传 sample_rate=1.0 或正 heldout_rate",
            ));
        }
        // held-out 语料划分本身启用采样；未显式给训练率时，约定剩余行全部训练。
        let sample_rate = if sample_rate.is_none() && heldout_rate > 0.0 {
            Some(1.0)
        } else {
            sample_rate
        };
        if !is_main_thread(py) {
            warn_python(
                "BBPETrainer.train() 在非主线程调用：Ctrl+C 不会自动中断训练。\
                 请传入 CancellationToken 或设置 timeout=，\
                 或在主线程用 `with bbpe_tokenizer.interruptible() as tok` 包住后台训练。",
            );
        }

        // 回压：等上一次取消的后台释放结束，避免旧/新训练态同时占内存。
        self.join_cleanup(py);

        let reader_owned = match &reader {
            PyReaderInput::Text(r) => r.inner.clone(),
            PyReaderInput::Jsonl(r) => r.inner.clone(),
        };

        let src_path = reader_owned.filepath();
        let outputs: Vec<_> = [
            ("sample_out", sample_out.as_deref()),
            ("heldout_out", heldout_out.as_deref()),
        ]
        .into_iter()
        .filter_map(|(flag, path)| path.map(|path| (flag, path)))
        .collect();
        preflight_sample_outputs(src_path, &outputs)?;

        let mut trainer = {
            let mut guard = self.lock_inner();
            let current = guard.as_ref().ok_or_else(Self::no_state_error)?;
            // 构造与 set_pre_tokenizer 已验证配置和正则。训练完成态也是
            // 启动 worker 之前能确定的错误，不能先提交采样文件再拒绝。
            if current.is_trained() {
                return Err(PyRuntimeError::new_err(
                    "该 trainer 已训练完成，请先调用 reset() 或新建 trainer 再训练",
                ));
            }
            corpus_file_size(&reader_owned)?;
            guard.take().expect("训练状态已验证")
        };

        // 输入契约必须覆盖 Python 入口（规范 §2.4 / §6.6）。主线程保留一份
        // Arc，取消时无需 join worker 就能读到语料统计。
        let stats = Arc::new(CorpusStats::default());
        let stats_main = stats.clone();
        // 外部令牌与 worker 共享同一个 Arc；未传则内部新建。
        // 多个取消源（信号 / timeout / 外部 cancel）以先到者为准。
        let token = cancel_token
            .map(|t| t.inner.clone())
            .unwrap_or_else(|| Arc::new(CancelToken::new()));
        let worker_token = token.clone();
        let input_path = src_path.to_owned();
        // 取消时主线程不 join worker；若进程恰好立即退出，worker 可能来不及
        // drop 守卫。共享临时路径让主线程兜底删除（remove_file 幂等）。
        let temp_sample_path: Arc<Mutex<Option<PathBuf>>> = Arc::new(Mutex::new(None));
        let temp_sample_path_worker = temp_sample_path.clone();

        let handle: JoinHandle<TrainOutcome> = std::thread::spawn(move || {
            // 采样/预检/训练都在 worker 内；主线程 pump 从 spawn 起覆盖全程，
            // 所以采样预读阶段同样能被 Ctrl+C / token / timeout 中断。
            let mut sample_guard: Option<TempFileGuard> = None;
            let mut sampling_meta: Option<SamplingMeta> = None;
            let mut active_reader = reader_owned.clone();
            let mut precheck_skipped = false;
            let mut published_train_path = None;
            let mut pending_outputs: Vec<(TempFileGuard, PathBuf)> = Vec::new();
            let mut committed_outputs = Vec::new();

            let prep: Result<(), PyTrainError> = (|| {
                if let Some(rate) = sample_rate {
                    let src = reader_owned.filepath();
                    let file = File::open(src).map_err(|e| corpus_file_error(src, e))?;
                    let mut input = BufReader::with_capacity(1 << 20, file);

                    // 落盘策略：**先写同目录 .part 暂存文件，采样完整成功后才
                    // rename 提交**。取消 / IO 错误 / 预检失败都不会把用户已有的
                    // sample_out / heldout_out 截断成半截产物。
                    let train_target: Option<PathBuf> = sample_out.as_deref().map(PathBuf::from);
                    let destination = train_target
                        .clone()
                        .unwrap_or_else(|| temp_path("bbpe_py_sample", ".jsonl"));
                    let (train_file, train_staging) = create_sample_staging(&destination)?;
                    let mut train_guard = Some(TempFileGuard::new(train_staging.clone()));
                    if train_target.is_none() {
                        *temp_sample_path_worker
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Some(train_staging.clone());
                    }
                    // held-out 只在真正启用时才落盘，避免 rate=0 时留下空文件。
                    let held_target: Option<PathBuf> = if heldout_rate > 0.0 {
                        heldout_out.as_deref().map(PathBuf::from)
                    } else {
                        None
                    };
                    let held_file = held_target
                        .as_deref()
                        .map(create_sample_staging)
                        .transpose()?;
                    let mut held_guard = held_file
                        .as_ref()
                        .map(|(_, p)| TempFileGuard::new(p.clone()));

                    let mut out = BufWriter::with_capacity(1 << 20, train_file);
                    let mut held_w = held_file.map(|(f, _)| BufWriter::with_capacity(1 << 20, f));
                    let s = sample_lines_with_context(
                        &mut input,
                        &mut out,
                        held_w.as_mut(),
                        SampleParams {
                            rate,
                            seed: sample_seed,
                            heldout_rate,
                            heldout_seed,
                            max_bytes: max_bytes.unwrap_or(u64::MAX),
                        },
                        Some(worker_token.as_ref()),
                    )
                    .map_err(|(operation, error)| {
                        if operation == SampleOperation::Cancel {
                            PyTrainError::Core(BbpeError::Cancelled {
                                merges_done: 0,
                                reason: worker_token.reason(),
                                stage: "sample",
                            })
                        } else {
                            sample_io_error(
                                operation,
                                error,
                                src,
                                &destination,
                                held_target.as_deref(),
                            )
                            .into()
                        }
                    })?;
                    // 采样核心已 flush；提交前还需同步暂存文件。
                    out.get_ref()
                        .sync_all()
                        .map_err(|e| sample_output_error("同步暂存文件", &destination, e))?;
                    drop(out);
                    if let Some((w, path)) = held_w.as_ref().zip(held_target.as_deref()) {
                        w.get_ref()
                            .sync_all()
                            .map_err(|e| sample_output_error("同步暂存文件", path, e))?;
                    }
                    drop(held_w);

                    // 提交后训练必须读**目标路径**：暂存路径在 rename 后已不存在。
                    let train_reader_path = train_target
                        .clone()
                        .unwrap_or_else(|| train_staging.clone());
                    if let Some(target) = train_target {
                        pending_outputs.push((train_guard.take().unwrap(), target));
                    } else {
                        sample_guard = train_guard.take();
                    }
                    if let Some(target) = held_target {
                        pending_outputs.push((held_guard.take().unwrap(), target));
                    }

                    // OOM 预检按暂存样本测量；通过后才提交用户输出。
                    active_reader =
                        reader_owned.with_filepath(train_staging.to_string_lossy().into_owned());
                    published_train_path = Some(train_reader_path);
                    sampling_meta = Some(SamplingMeta {
                        rate,
                        seed: sample_seed,
                        heldout_rate,
                        heldout_seed,
                    });
                    tracing::info!(
                        "Python 采样: 总 {} 行 ⟹ 训练 {} 行 / held-out {} 行（{}，seed={}）",
                        s.total_lines,
                        s.train_lines,
                        s.held_lines,
                        human_bytes(s.train_bytes),
                        sample_seed
                    );
                }

                if oom_precheck.unwrap_or(true) {
                    let bytes = active_reader.file_size();
                    let avail = available_ram_bytes();
                    if avail.is_none() {
                        precheck_skipped = true;
                    }
                    if exceeds_memory_budget(bytes, avail) {
                        let a = avail.unwrap_or(0);
                        let suggest = ((a as f64 * 0.8 / PEAK_MEM_FACTOR)
                            / reader_owned.file_size().max(1) as f64)
                            .clamp(0.01, 1.0);
                        return Err(PyTrainError::Core(BbpeError::MemoryBudgetExceeded(
                            format!(
                                "语料装不进内存：训练语料 {} × {PEAK_MEM_FACTOR} ≈ {}，可用内存约 {}。\n\
                             原始输入文件**未做任何改动**；建议传 sample_rate={:.3} 重新训练，\
                             或显式 oom_precheck=False 自行承担 OOM 风险。",
                                human_bytes(bytes),
                                human_bytes((bytes as f64 * PEAK_MEM_FACTOR) as u64),
                                human_bytes(a),
                                suggest,
                            ),
                        )));
                    }
                }
                // 预检通过后才发布显式输出；预检或训练启动前的任何错误均不会
                // 截断用户旧文件。采样成功但训练之后失败时，已提交产物保留。
                for (idx, (guard, target)) in pending_outputs.iter().enumerate() {
                    let staging = guard.path().expect("待提交输出的暂存守卫必须持有路径");
                    if let Err(e) = std::fs::rename(staging, target) {
                        return Err(sample_output_error(
                            "提交采样输出",
                            target,
                            format_args!(
                                "{e}；已提交 {idx}/{} 个文件，部分提交状态请成对重跑",
                                pending_outputs.len()
                            ),
                        )
                        .into());
                    }
                    committed_outputs.push(target.clone());
                }
                if let Some(path) = published_train_path.take() {
                    active_reader = reader_owned.with_filepath(path.to_string_lossy().into_owned());
                }
                pending_outputs.clear();
                Ok(())
            })();

            let result = match prep {
                Err(e) => Err(e),
                Ok(()) => trainer
                    .train_with_cancel(
                        &active_reader,
                        Some(stats.clone()),
                        Some(worker_token.as_ref()),
                    )
                    .map_err(|e| match e {
                        BbpeError::IoError(_) => {
                            PyTrainError::Binding(corpus_file_error(active_reader.filepath(), e))
                        }
                        _ => PyTrainError::Core(e),
                    }),
            };
            // 守卫是 worker 局部变量：worker 结束（含取消路径）即清理临时
            // 样本，不需要主线程 join，也不依赖 wait_cleanup()。
            drop(sample_guard);
            (
                result,
                trainer,
                stats,
                sampling_meta,
                precheck_skipped,
                committed_outputs,
                Instant::now(),
            )
        });

        let started = Instant::now();
        // deadline 已在参数校验阶段算好（含溢出检查），此处只使用
        let mut signal_err: Option<PyErr> = None;
        loop {
            py.detach(|| std::thread::sleep(Duration::from_millis(20)));
            // try_attach 兼顾解释器正在 finalization 的情形：attach 不上就
            // 兜底取消，避免主线程卡在已无法处理信号的解释器里。
            match Python::try_attach(|py| py.check_signals()) {
                Some(Ok(())) => {}
                Some(Err(e)) => {
                    if signal_err.is_none() {
                        signal_err = Some(e);
                    }
                    token.cancel(CancelReason::Signal);
                }
                None => token.cancel(CancelReason::Signal),
            }
            if let Some(d) = deadline {
                if !handle.is_finished() && Instant::now() >= d {
                    token.cancel(CancelReason::Timeout);
                }
            }
            if handle.is_finished() || token.is_cancelled() {
                break;
            }
        }

        if !handle.is_finished() {
            // 取消路径：主线程立即返回；worker 继续收拢，返回态保留在句柄中。
            // wait_cleanup() 在无 GIL 下 join 并释放返回的训练态。
            *self.lock_cleanup() = Some(handle);
            // 兜底清理临时样本：进程可能在 worker drop 守卫之前就退出。
            if let Some(p) = temp_sample_path
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                let _ = std::fs::remove_file(p);
            }
            return Err(build_cancel_error(
                py,
                signal_err,
                &token,
                &stats_main,
                started,
            ));
        }

        let (result, trained, stats_back, sampling_meta, precheck_skipped, committed, finished) =
            handle
                .join()
                .map_err(|_| PyRuntimeError::new_err("训练线程发生 panic，训练已中止"))?;

        if deadline.is_some_and(|d| finished >= d) {
            token.cancel(CancelReason::Timeout);
        }
        if token.is_cancelled() {
            py.detach(move || drop(trained));
            return Err(build_cancel_error(
                py,
                signal_err,
                &token,
                &stats_main,
                started,
            ));
        }

        if precheck_skipped {
            warn_python(
                "OOM 预检已跳过：无法读取可用内存（MemAvailable / MemTotal / cgroup 均不可用）；\
                 请自行评估内存风险",
            );
        }

        match result {
            Ok(()) => {
                // 采样输出已在采样完成时提交（见 prep 内）；这里只处理训练成功后的状态。
                let mut trained = trained;
                // Python 绑定属核心（v2 剖面，规范 §9.1），标记 profile（G1）
                trained.state.meta_mut().profile = Some("v2".to_string());
                // P3：采样出身信息据实写入，不能让采样产物伪装成全量训练
                if let Some(s) = sampling_meta {
                    trained.state.meta_mut().sampling = Some(s);
                }
                *self.lock_inner() = Some(trained);

                // 静默行为必须可见（G4）。m8：统一走 warn_python
                // （warnings.warn → stderr），不再依赖 builtins.print。
                let (_total_lines, _total_bytes, skipped, replaced) = stats_main.snapshot();
                if skipped > 0 || replaced > 0 {
                    let msg = format!(
                        "bbpe_tokenizer.BBPETrainer.train: skipped_lines={skipped}, \
                         replacement_chars={replaced}（已写入模型 meta.corpus；读取行为不变，\
                         语义见规范 §6.2/§6.3）"
                    );
                    warn_python(&msg);
                }
                // 训练统计回传给调用方（此前 worker 交回的 stats 被直接丢弃）：
                // skipped_lines / io_errors 是"语料被改动/截断"的唯一信号，
                // 只发 warning 不够 —— 机器调用方需要能断言。
                build_stats_dict(py, &stats_back)
            }
            Err(e) => {
                if matches!(e, PyTrainError::Core(BbpeError::Cancelled { .. })) {
                    // 取消即丢弃：状态槽保持 None，物理上无半截模型可保存。
                    py.detach(move || drop(trained));
                    return Err(build_cancel_error(
                        py,
                        signal_err,
                        &token,
                        &stats_main,
                        started,
                    ));
                }
                // 普通错误沿用 P0 行为：状态仍在，A1 守卫会挡二次训练。
                *self.lock_inner() = Some(trained);
                if !committed.is_empty() {
                    let detail = match &e {
                        PyTrainError::Core(error) => error.to_string(),
                        PyTrainError::Binding(error) => error.value(py).to_string(),
                    };
                    return Err(PyRuntimeError::new_err(format!(
                        "{detail}；已提交的采样输出仍保留：{committed:?}"
                    )));
                }
                match e {
                    PyTrainError::Binding(error) => Err(error),
                    PyTrainError::Core(BbpeError::IoError(error)) => {
                        Err(corpus_file_error(&input_path, error))
                    }
                    PyTrainError::Core(error) => Err(PyRuntimeError::new_err(error.to_string())),
                }
            }
        }
    }

    #[pyo3(signature = (filepath, no_meta=false))]
    fn save(&self, filepath: PyPath, no_meta: bool) -> PyResult<()> {
        let guard = self.lock_inner();
        let trainer = guard.as_ref().ok_or_else(Self::no_state_error)?;
        trainer
            .save_with_options(&filepath.0, SaveOptions { no_meta })
            .map_err(|e| model_save_error(&filepath.0, e))
    }

    /// 替换实际使用的预分词器（R4-23：同步 state / trainer_config /
    /// runtime_config 三处记录，避免"契约记录 ≠ 实际切分行为"）。
    ///
    /// 典型用法：`RuntimeConfig` 只暴露 `max_chunk_bytes`，而想连 pattern 一起
    /// 换、或在训练前先验证 pattern，用本方法 + `PreTokenizer`。
    ///
    /// 注意：对**已训练**的实例调用只影响后续的 `reset()` 重建，不会改写已产出
    /// 的 merges；要按新 pattern 重训请先 `reset()`。取消后状态已丢弃时返回
    /// `RuntimeError`（没有可修改的实例）。
    pub fn set_pre_tokenizer(&self, pre_tokenizer: &PyPreTokenizer) -> PyResult<()> {
        let mut guard = self.lock_inner();
        let trainer = guard.as_mut().ok_or_else(Self::no_state_error)?;
        trainer.set_pre_tokenizer(pre_tokenizer.inner.clone());
        *self.config.lock().unwrap_or_else(|e| e.into_inner()) = (
            trainer.trainer_config.clone(),
            trainer.runtime_config.clone(),
        );
        Ok(())
    }

    /// 等待上一次取消的后台内存释放完成。从未取消时是 no-op；
    /// `train()` / `reset()` 会隐式调用它做回压，也可显式调用。
    pub fn wait_cleanup(&self, py: Python<'_>) {
        self.join_cleanup(py);
    }

    /// 回到"未训练"状态，使其可再次训练（见 [`train`] 的幂等性说明）。
    ///
    /// B4：`BbpeError::AlreadyTrained` 的处置文案写的是"新建一个 trainer；或
    /// 显式调用 `reset()`"，而 Python 恰恰是 A1 最自然的触发路径（Notebook 里
    /// 换个语料重训）。取消后训练态已丢弃，本方法依构造时的 config 重建。
    pub fn reset(&self, py: Python<'_>) -> PyResult<()> {
        let _operation = self
            .operation
            .try_lock()
            .map_err(|_| PyRuntimeError::new_err("训练正在进行，不能调用 reset()"))?;
        self.join_cleanup(py);
        let mut guard = self.lock_inner();
        let (trainer_config, runtime_config) = self
            .config
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let fresh = BBPETrainer::new(trainer_config, Some(runtime_config))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        *guard = Some(fresh);
        Ok(())
    }

    /// 当前是否已训练过（`merges` 非空）。供调用方在复用 trainer 前自查，
    /// 避免先撞上 [`BbpeError::AlreadyTrained`] 再想办法。
    pub fn is_trained(&self) -> bool {
        self.lock_inner().as_ref().is_some_and(|t| t.is_trained())
    }
}

#[pyclass(name = "BBPETokenizer", module = "bbpe_tokenizer.bbpe_rs")]
pub struct PyBBPETokenizer {
    // R6-1：长编码/解码要交给 worker 线程，Arc 让「共享模型」零拷贝；
    // 其余方法经 Deref 使用，行为不变。
    inner: Arc<BBPETokenizer>,
}

/// `None` 是自动选池，不与显式串行混用。
#[derive(Clone, Copy)]
enum IdSchedule {
    Serial,
    Parallel(Option<usize>),
}

impl PyBBPETokenizer {
    /// 实例地址先哈希，避免对齐低位令全部模型落到同一亲和槽。
    #[inline]
    fn affinity(&self) -> usize {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (Arc::as_ptr(&self.inner) as usize).hash(&mut hasher);
        hasher.finish() as usize
    }

    /// 普通 ID 编码的唯一实现：list / buffer / DLPack 共用调度、取消与长任务判定。
    ///
    /// worker 只产出 `Vec<i32>`；只有在任务成功收拢后，才由持有解释器访问权的
    /// 线程把所有权交给 [`TokenBuffer`]。取消或失败不会返回部分 buffer。
    fn encode_ids_impl(
        &self,
        py: Python<'_>,
        text: &str,
        schedule: IdSchedule,
    ) -> PyResult<Vec<i32>> {
        // §21 短路径：不进执行器的任务本来就没有任何一方能置位取消令牌
        // （令牌只存在于 `run_inference_interruptible` 的长任务泵循环里），因此
        // 短输入可以同步执行、直接借用 `&str`，省掉文本复制、模型 `Arc` 克隆与
        // 令牌分配。进程归属检查与释放 GIL 的语义保持不变。
        if !crate::bench_variant::s21_py_short_path_legacy()
            && text.len() < INFERENCE_INTERRUPT_BYTES
        {
            crate::inference_runtime::check_process().map_err(PyRuntimeError::new_err)?;
            let inner = &self.inner;
            return py.detach(|| {
                match schedule {
                    IdSchedule::Serial => inner.encode_ordinary_checked_cancel(text, None),
                    IdSchedule::Parallel(num_threads) => {
                        inner.encode_ordinary_parallel_checked_cancel(text, num_threads, None)
                    }
                }
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
            });
        }
        let owned_text = text.to_string();
        let inner = self.inner.clone();
        run_inference_interruptible(
            py,
            text.len() >= INFERENCE_INTERRUPT_BYTES,
            self.affinity(),
            move |cancel| {
                match schedule {
                    IdSchedule::Serial => {
                        inner.encode_ordinary_checked_cancel(&owned_text, Some(cancel))
                    }
                    IdSchedule::Parallel(num_threads) => inner
                        .encode_ordinary_parallel_checked_cancel(
                            &owned_text,
                            num_threads,
                            Some(cancel),
                        ),
                }
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
            },
        )
    }
}

#[pymethods]
impl PyBBPETokenizer {
    #[new]
    #[pyo3(signature = (filepath, allow_legacy=false, validate=true))]
    fn new(filepath: PyPath, allow_legacy: bool, validate: bool) -> PyResult<Self> {
        let filepath = filepath.0;
        // 迁移三件套之 Python 侧（规范 §7.5）：allow_legacy=true 时可加载 v0 旧模型
        // （缺 pre_tokenizer_pattern 时回退 DEFAULT_PATTERN 并打印警告）
        //
        // `validate` 对齐 Rust `LoadOptions`：默认 true（V1–V5 校验），仅诊断
        // 破损模型时才需要关掉 —— 关掉后 `cut`/`save` 仍会拒绝自相矛盾的 state。
        let inner = BBPETokenizer::load_with_options(
            &filepath,
            LoadOptions {
                allow_legacy,
                validate,
            },
        )
        .map_err(|e| {
            ModelLoadError::new_err(format!(
                "加载模型 {filepath:?} 失败：{e}。请检查文件路径、读权限和模型格式。"
            ))
        })?;

        // m8：回退警告必须 Python 侧可见。Rust 侧只发 `tracing::warn`，而 Python
        // 默认没有安装 tracing subscriber（除非显式调用 init_rust_logger），
        // 用户会在"用错 pattern 分词"的情况下毫无察觉 —— 这正是契约要消灭的 Q2。
        // 这里用 `warnings.warn` 兜底，保证任何情况下都会出现在 stderr。
        if inner.state().legacy_pattern_fallback {
            let msg = format!(
                "bbpe_tokenizer.BBPETokenizer: 模型 {filepath} 缺少 pre_tokenizer_pattern\
                 （v0 旧格式），已回退 DEFAULT_PATTERN。若该模型训练时使用了自定义 pattern，\
                 编码结果将是错的 —— 请用 `bbpe inspect --migrate <in> <out> --pattern <regex>` 迁移。"
            );
            warn_python(&msg);
        }
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    // R4-4 / R4-16：`encode` 改用**严格**路径（预分词失败 ⟹ Python 异常，
    // 而不是返回不完整编码），并在 Rust 计算期间释放 GIL。
    //
    // 此前签名不返回 Result，自定义 pattern 未覆盖全部文本时调用方会收到
    // 部分 token（`decode(encode(text)) != text`），只有 stderr 告警 ——
    // 与"错误映射为 Python 异常"的声明不符。
    /// 严格编码，返回 Encoding；默认不解析 special token。
    ///
    /// `Encoding.offsets` 是原文 UTF-8 半开字节区间。`tokens` 仅供展示，
    /// 字节 token 可能显示为替换字符；用 `decode(encoding.ids)` 还原原文。
    #[pyo3(signature = (text, allowed_special=None))]
    pub fn encode(
        &self,
        py: Python<'_>,
        text: &str,
        allowed_special: Option<Vec<String>>,
    ) -> PyResult<PyEncoding> {
        let owned_special = allowed_special.unwrap_or_default();
        if !crate::bench_variant::s21_py_short_path_legacy()
            && text.len() < INFERENCE_INTERRUPT_BYTES
        {
            // §21 短路径：借用文本与模型，但保持进程检查及名单解析的 GIL 语义。
            crate::inference_runtime::check_process().map_err(PyRuntimeError::new_err)?;
            let inner = &self.inner;
            let rust_encoding = py.detach(move || {
                let (set, allow_all) = resolve_allowed_special(Some(&owned_special));
                inner
                    .encode_checked_cancel(text, &set, allow_all, None)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
            })?;
            return Ok(rust_encoding.into());
        }
        let owned_text = text.to_string();
        let inner = self.inner.clone();
        let rust_encoding = run_inference_interruptible(
            py,
            text.len() >= INFERENCE_INTERRUPT_BYTES,
            self.affinity(),
            move |cancel| {
                // A3：与 encode_parallel 共用同一判定逻辑，不重复实现
                let (set, allow_all) = resolve_allowed_special(Some(&owned_special));
                inner
                    .encode_checked_cancel(&owned_text, &set, allow_all, Some(cancel))
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
            },
        )?;
        Ok(rust_encoding.into())
    }

    /// 极速编码路径：不解析特殊字符，不追踪 offsets，直接返回 ID 数组
    ///
    /// R4-4 收口：与 `encode` 同口径走**严格**路径 —— 预分词失败抛
    /// `RuntimeError`，而不是返回空/不完整结果且仅 stderr 告警（机器调用方
    /// 此前无法感知）。Rust 侧非严格快速路径 `encode_ordinary` 的“失败返回
    /// 不完整结果”语义仅限显式选用它的 Rust 调用方。
    #[pyo3(signature = (text))]
    pub fn encode_ordinary(&self, py: Python<'_>, text: &str) -> PyResult<Vec<i32>> {
        self.encode_ids_impl(py, text, IdSchedule::Serial)
    }

    /// P3 新增：多线程全功能并行编码 (专门用于超长文本)
    #[pyo3(signature = (text, allowed_special=None, num_threads=None))]
    pub fn encode_parallel(
        &self,
        py: Python<'_>,
        text: &str,
        allowed_special: Option<Vec<String>>,
        num_threads: Option<usize>,
    ) -> PyResult<PyEncoding> {
        let owned_text = text.to_string();
        let owned_special = allowed_special.unwrap_or_default();
        let inner = self.inner.clone();
        let rust_encoding = run_inference_interruptible(
            py,
            text.len() >= INFERENCE_INTERRUPT_BYTES,
            self.affinity(),
            move |cancel| {
                // A3：与 encode 共用判定，避免 m7 那类分叉回归
                let (set, allow_all) = resolve_allowed_special(Some(&owned_special));
                inner
                    .encode_parallel_checked_cancel(
                        &owned_text,
                        &set,
                        allow_all,
                        num_threads,
                        Some(cancel),
                    )
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
            },
        )?;
        Ok(rust_encoding.into())
    }

    /// 严格的裸 ID 并行编码；list、buffer、DLPack 使用同一调度。
    ///
    /// 长文本使用进程级有界线程池，最多缓存 3 种容量。`None` 或 `0`
    /// 自动选择（可复用当前池），正数是显式线程数（含 1），超预算抛 RuntimeError。
    /// 短文本可能走串行。预分词失败不返回部分结果。
    #[pyo3(signature = (text, num_threads=None))]
    pub fn encode_ordinary_parallel(
        &self,
        py: Python<'_>,
        text: &str,
        num_threads: Option<usize>,
    ) -> PyResult<Vec<i32>> {
        self.encode_ids_impl(py, text, IdSchedule::Parallel(num_threads))
    }

    /// 归因专用：与 `encode_ordinary[_parallel]` 走完全相同的调度与取消路径，
    /// 但只返回长度，跳过 `Vec<i32>` → `list[int]` 的物化。
    #[cfg(feature = "bench-attribution")]
    #[pyo3(signature = (text, num_threads=None))]
    pub fn _bench_encode_count(
        &self,
        py: Python<'_>,
        text: &str,
        num_threads: Option<usize>,
    ) -> PyResult<usize> {
        let owned_text = text.to_string();
        let inner = self.inner.clone();
        run_inference_interruptible(
            py,
            text.len() >= INFERENCE_INTERRUPT_BYTES,
            self.affinity(),
            move |cancel| {
                let ids = match num_threads {
                    Some(n) if n > 1 => inner.encode_ordinary_parallel_checked_cancel(
                        &owned_text,
                        Some(n),
                        Some(cancel),
                    ),
                    _ => inner.encode_ordinary_checked_cancel(&owned_text, Some(cancel)),
                }
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                Ok(ids.len())
            },
        )
    }

    /// 极速编码，返回只读连续缓冲区而不是 `list[int]`。
    ///
    /// 与 [`Self::encode_ordinary`] 走同一条严格、可取消的路径，区别只在结果表示：
    /// 大批量结果不再物化成 Python 整数对象，可用 `memoryview(result)` 或
    /// `numpy.frombuffer(result, dtype=numpy.int32)` 零拷贝消费。
    ///
    /// 索引只支持整数（含负索引），不支持切片；需要 Python 列表时调用 `to_list()`。
    #[pyo3(signature = (text))]
    pub fn encode_ordinary_buffer(&self, py: Python<'_>, text: &str) -> PyResult<TokenBuffer> {
        self.encode_ids_impl(py, text, IdSchedule::Serial)
            .map(TokenBuffer::from_vec)
    }

    /// [`Self::encode_ordinary_parallel`] 的缓冲区版本。
    #[pyo3(signature = (text, num_threads=None))]
    pub fn encode_ordinary_parallel_buffer(
        &self,
        py: Python<'_>,
        text: &str,
        num_threads: Option<usize>,
    ) -> PyResult<TokenBuffer> {
        self.encode_ids_impl(py, text, IdSchedule::Parallel(num_threads))
            .map(TokenBuffer::from_vec)
    }

    /// 原生 DLPack：把编码结果的所有权直接交给消费者，不经过 NumPy。
    ///
    /// 返回单次消费的 DLPack 协议对象；接管后 Tensor 可写且无 producer 别名。
    #[pyo3(signature = (text))]
    pub fn encode_ordinary_dlpack(&self, py: Python<'_>, text: &str) -> PyResult<DLPackTokens> {
        let ids = self.encode_ids_impl(py, text, IdSchedule::Serial)?;
        DLPackTokens::new(py, ids)
    }

    /// [`Self::encode_ordinary_parallel`] 的 DLPack 版本。
    #[pyo3(signature = (text, num_threads=None))]
    pub fn encode_ordinary_parallel_dlpack(
        &self,
        py: Python<'_>,
        text: &str,
        num_threads: Option<usize>,
    ) -> PyResult<DLPackTokens> {
        let ids = self.encode_ids_impl(py, text, IdSchedule::Parallel(num_threads))?;
        DLPackTokens::new(py, ids)
    }

    /// 归因专用：编码一次并把 ID 缓冲缓存下来，供随后重复测量纯物化成本。
    #[cfg(feature = "bench-attribution")]
    #[pyo3(signature = (text, num_threads=None))]
    pub fn _bench_cache_ids(
        &self,
        py: Python<'_>,
        text: &str,
        num_threads: Option<usize>,
    ) -> PyResult<BenchCachedIds> {
        let owned_text = text.to_string();
        let inner = self.inner.clone();
        let ids = run_inference_interruptible(
            py,
            text.len() >= INFERENCE_INTERRUPT_BYTES,
            self.affinity(),
            move |cancel| {
                match num_threads {
                    Some(n) if n > 1 => inner.encode_ordinary_parallel_checked_cancel(
                        &owned_text,
                        Some(n),
                        Some(cancel),
                    ),
                    _ => inner.encode_ordinary_checked_cancel(&owned_text, Some(cancel)),
                }
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
            },
        )?;
        Ok(BenchCachedIds { ids })
    }

    /// 归因专用：只返回 ids 与字节偏移，不生成 token 字符串（§21 的
    /// "调用方只要 ids/offsets" 场景）。输出与 `encode(text)` 的对应字段一致。
    #[cfg(feature = "bench-attribution")]
    #[pyo3(signature = (text))]
    pub fn _bench_encode_offsets(
        &self,
        py: Python<'_>,
        text: &str,
    ) -> PyResult<(Vec<i32>, Vec<(usize, usize)>)> {
        let inner = &self.inner;
        py.detach(|| {
            inner
                .encode_ordinary_with_offsets(text, None)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        })
    }

    /// 归因专用：批量编码拼成一个连续 id 缓冲 + 偏移数组（§21 的
    /// "flat buffer + offsets" 场景）。调度与错误语义同 `encode_ordinary_batch`。
    #[cfg(feature = "bench-attribution")]
    pub fn _bench_encode_batch_buffer(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
    ) -> PyResult<(TokenBuffer, Vec<usize>)> {
        let total: usize = texts.iter().map(|t| t.len()).sum();
        let inner = self.inner.clone();
        run_inference_interruptible(
            py,
            total >= INFERENCE_INTERRUPT_BYTES,
            self.affinity(),
            move |cancel| {
                use rayon::prelude::*;
                let results: Vec<_> = crate::pool_cache::with_default_pool(|| {
                    texts
                        .par_iter()
                        .map(|t| inner.encode_ordinary_checked_cancel(t, Some(cancel)))
                        .collect()
                })
                .map_err(PyRuntimeError::new_err)?;
                let mut offsets = Vec::with_capacity(results.len() + 1);
                let mut flat: Vec<i32> = Vec::with_capacity(total / 3);
                for (index, result) in results.into_iter().enumerate() {
                    offsets.push(flat.len());
                    flat.extend(
                        result
                            .map_err(|e| PyRuntimeError::new_err(format!("texts[{index}]: {e}")))?,
                    );
                }
                offsets.push(flat.len());
                Ok((TokenBuffer::from_vec(flat), offsets))
            },
        )
    }

    pub fn decode(&self, py: Python<'_>, ids: Vec<i32>) -> PyResult<String> {
        let inner = self.inner.clone();
        run_inference_interruptible(
            py,
            ids.len() >= INFERENCE_INTERRUPT_IDS,
            self.affinity(),
            move |cancel| {
                inner
                    .decode_cancel(&ids, Some(cancel))
                    .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
            },
        )
    }

    /// 获取某个 Token ID 的 (provides, hangs) 属性
    pub fn get_utf8_token_props(&self, token_id: i32) -> PyResult<(usize, usize)> {
        if token_id < 0 {
            return Ok((0, 0));
        }
        let idx = token_id as usize;

        // 极限 O(1) 数组查询，取代了昂贵的 HashMap
        if idx < self.inner.fsm_props_array.len() {
            let props = self.inner.fsm_props_array[idx];
            Ok((props.provides, props.hangs))
        } else {
            // 对于越界或其他未知的 token，默认为最安全的普通文本属性
            Ok((0, 0))
        }
    }

    /// 获取在当前 pending_bytes 状态下，词表中所有【合法】的 Token IDs 列表
    pub fn get_valid_continuations(&self, pending_bytes: usize) -> PyResult<Vec<i32>> {
        match pending_bytes {
            0 => Ok(self.inner.valid_for_pending_0.clone()),
            1 => Ok(self.inner.valid_for_pending_1.clone()),
            2 => Ok(self.inner.valid_for_pending_2.clone()),
            3 => Ok(self.inner.valid_for_pending_3.clone()),
            // 理论上不可能超过 3，如果出现异常，返回空数组阻断生成
            _ => Ok(vec![]),
        }
    }

    /// 【极速探测】该 token id 是否为特殊控制 token（O(1) 查表）。
    ///
    /// 此前只有 Rust 侧可达：Python 想判断"这个 id 要不要计 loss"只能自己
    /// 再从模型里读一遍 special_tokens 做集合，两处口径迟早分叉。
    pub fn is_special_id(&self, token_id: i32) -> bool {
        self.inner.is_special_id(token_id)
    }

    /// 【截断防线】在该 token 之后截断是否安全（不会把多字节字符切成半个）。
    ///
    /// 长序列 Packing / `max_length` 截断前逐个检查该 id 的 `hangs` 属性：
    /// 返回 `False` 表示此处截断会产生乱码，应继续往后找安全位置。
    pub fn is_safe_to_truncate_after(&self, token_id: i32) -> bool {
        self.inner.is_safe_to_truncate_after(token_id)
    }

    /// 批量极速编码：返回与 `texts` 等长的 id 数组列表（Rayon 并行）。
    ///
    /// 与逐条 `encode_ordinary` 相比少了每条的 Python↔Rust 往返；语义同
    /// `encode_ordinary`（严格：任一条失败即抛 `RuntimeError`，不返回部分结果）。
    /// 预分词错误标明首个失败样本的零基下标及样本内 UTF-8 字节位置。
    pub fn encode_ordinary_batch(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
    ) -> PyResult<Vec<Vec<i32>>> {
        let total: usize = texts.iter().map(|t| t.len()).sum();
        let inner = self.inner.clone();
        run_inference_interruptible(
            py,
            total >= INFERENCE_INTERRUPT_BYTES,
            self.affinity(),
            move |cancel| {
                use rayon::prelude::*;
                if texts.is_empty() {
                    return Ok(Vec::new());
                }
                let results: Vec<_> = crate::pool_cache::with_default_pool(|| {
                    texts
                        .par_iter()
                        .map(|t| inner.encode_ordinary_checked_cancel(t, Some(cancel)))
                        .collect()
                })
                .map_err(PyRuntimeError::new_err)?;
                // Rayon 的 Result 收拢不保证按下标选错；用有序 Vec 收拢，
                // 再在调用方看到任何结果之前定位第一个失败样本。
                results
                    .into_iter()
                    .enumerate()
                    .map(|(index, result)| {
                        result.map_err(|e| PyRuntimeError::new_err(format!("texts[{index}]: {e}")))
                    })
                    .collect()
            },
        )
    }

    /// 返回按 merges 数 `k` 截断的**新**分词器（等价于 CLI `bbpe cut`，零重训）。
    ///
    /// `k` 是 merges 条数，超过当前规模会自动钳制。CLI 的旧选项 `--vocab`
    /// 按普通项（256 + k）计算。特殊 token 保留原 ID；实际项数见 `vocab_size`，
    /// 可按原始 ID 索引所需行数见 `id_span`。
    pub fn cut_to_merges(&self, k: usize) -> PyResult<Self> {
        let inner = self
            .inner
            .cut_to_merges(k)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// 返回改写预分词 pattern 的**新**分词器（`self` 不变）。
    ///
    /// 用途：v0 旧模型迁移 / 修正训练时选错的 pattern（`inspect --migrate
    /// --pattern` 的 Python 等价物）。pattern 是否**全文覆盖**需自行用
    /// `PreTokenizer.pre_tokenize_checked` 验证 —— 编码路径会在遇到未覆盖
    /// 文本时抛错，而不是静默丢字符。
    pub fn rewrite_pattern(&self, pattern: &str) -> PyResult<Self> {
        let inner = self
            .inner
            .with_pattern(pattern)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// 模型自洽性校验（V1–V7），不通过时抛 `ValueError`。
    ///
    /// 等价于 CLI `bbpe inspect --validate-only`。
    pub fn validate(&self) -> PyResult<()> {
        self.inner
            .state()
            .validate()
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    // ---------- 模型读取面（此前 Python 完全不可见） ----------

    /// 实际词表项数；有稀疏 ID 时，embedding 行数请用 `id_span`。
    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    /// 普通词表项数，不计特殊 token。
    #[getter]
    fn ordinary_vocab_size(&self) -> usize {
        self.inner.ordinary_vocab_size()
    }

    #[getter]
    fn special_token_count(&self) -> usize {
        self.inner.special_token_count()
    }

    #[getter]
    fn actual_merges(&self) -> usize {
        self.inner.actual_merges()
    }

    /// 原始训练目标，缺少训练元数据时为 None。
    #[getter]
    fn target_vocab_size(&self) -> Option<usize> {
        self.inner.target_vocab_size()
    }

    /// 原始 ID 可直接索引所需的最少行数（最大 ID + 1）。
    #[getter]
    fn id_span(&self) -> usize {
        self.inner.id_span()
    }

    /// I4 诊断：裸 ID 路径 chunk memo 的累计统计（读取后清零）。
    /// 仅进程设置 `BBPE_DIAG=1` 时才有非零值；诊断接口，不属于稳定 API。
    #[getter]
    fn memo_stats(&self) -> (u64, u64, u64, u64, u64, i64) {
        let m = crate::tokenizer::take_memo_stats();
        (
            m.hits,
            m.misses,
            m.inserts,
            m.drops_full,
            m.owner_resets,
            m.approx_bytes,
        )
    }

    /// 本模型文件里**实际生效**的预分词正则（不是训练配置的推测值）。
    #[getter]
    fn pattern(&self) -> String {
        self.inner.state().pre_tokenizer_pattern.clone()
    }

    /// 文件声明的 `format`（v0 旧格式 ⟹ `None`）。
    #[getter]
    fn format(&self) -> Option<String> {
        self.inner.state().format.clone()
    }

    /// 文件声明的 `format_version`（v0 旧格式 ⟹ `None`）。
    #[getter]
    fn format_version(&self) -> Option<u32> {
        self.inner.state().format_version
    }

    /// `meta` 块（corpus / sampling / train / eval）转 dict；文件无 meta 时返回 `None`。
    ///
    /// 此前 Python 只能靠 CLI `inspect` 看这些信息 —— 而"训练用了多少行、
    /// 跳过多少、从哪个规模截断的"恰恰是复现与审计最需要盯的字段。
    fn meta<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let Some(meta) = self.inner.state().meta.as_ref() else {
            return Ok(None);
        };
        let value =
            serde_json::to_value(meta).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Some(json_to_py(py, &value)?))
    }

    #[pyo3(signature = (filepath, no_meta=false))]
    fn save(&self, filepath: PyPath, no_meta: bool) -> PyResult<()> {
        self.inner
            .save_with_options(&filepath.0, SaveOptions { no_meta })
            .map_err(|e| model_save_error(&filepath.0, e))
    }

    /// 与另一个**已加载**模型对照合并序列（等价 CLI `bbpe compare`，但不读盘）。
    ///
    /// 返回结构化报告：`first_divergence`（0-based，`None` = 前 `compared` 项
    /// 逐位完全一致）、`positional`、`at`（各分段的三项指标）。比较在
    /// **字节空间**进行 —— id 空间不可比（`new_id = 256 + i` 会因次序分叉而整体
    /// 错位，产出 ~6% 的假差异），口径说明见 `crate::compare`。
    ///
    /// 典型用途：验证 `cut_to_merges(k)` 是纯截断 ——
    /// `tk.compare(tk.cut_to_merges(k))["first_divergence"]` 必为 `None`。
    #[pyo3(signature = (other, *, at=None))]
    pub fn compare(
        &self,
        py: Python<'_>,
        other: PyRef<'_, Self>,
        at: Option<Vec<usize>>,
    ) -> PyResult<Py<PyDict>> {
        let at = at.unwrap_or_else(|| DEFAULT_AT.to_vec());
        let report = compare_states(self.inner.state(), other.inner.state(), &at);
        report_to_py(py, &report)
    }
}

/// A3 / m7：把 Python 侧的 `allowed_special` 解析**收敛到唯一一处**。
///
/// 背景：m7 修掉了 `encode` 里过窄的判定（`vec.len() == 1 && vec[0] == "all"`
/// 只在"恰好一个元素且为 all"时生效，`["<pad>", "all"]` 会静默退化成字面量
/// 集合 —— 用户以为放行了全部 special，实际一个都没放行，且无任何提示），
/// **但漏改了同文件的 `encode_parallel`**。于是同一输入在两个 API 下给出
/// 不同的 ids，防注入语义在并行路径被静默降级。
///
/// 根因是同一段逻辑被复制了两份。改为抽出本函数供两处共用，从结构上杜绝
/// 再次分叉 —— 这与 `tokenizer.rs` 把三份 BPE 合并循环收成 `bpe_merge_core`
/// （m2）是同一种修法：**消除复制，而非就地修补**。
///
/// 返回 `(允许集合, 是否放行全部)`。
fn resolve_allowed_special(vec: Option<&Vec<String>>) -> (HashSet<&str>, bool) {
    let mut allow_all = false;
    let mut allowed_set = HashSet::new();

    if let Some(vec) = vec {
        // m7：任一项为 "all" 即放行全部（与直觉一致），而非要求"恰好一个元素"。
        if vec.iter().any(|s| s == "all") {
            allow_all = true;
        } else {
            for s in vec {
                allowed_set.insert(s.as_str());
            }
        }
    }
    (allowed_set, allow_all)
}

/// m8：向 Python 侧发出告警（`warnings.warn` → stderr）。
///
/// 为什么需要它：Rust 侧的重要提示走 `tracing::warn!`，而 Python 进程默认
/// **没有**安装 tracing subscriber（需显式 `init_rust_logger()`），于是这些
/// 提示全部消失。绑定层的关键告警必须有不依赖 subscriber 的通道。
/// `warnings` 模块缺失时退化到 `builtins.print`，保证绝不静默。
fn warn_python(msg: &str) {
    Python::attach(|py| {
        let warned = py
            .import("warnings")
            .and_then(|m| m.getattr("warn"))
            .and_then(|w| w.call1((msg,)))
            .is_ok();
        if !warned {
            let _ = py
                .import("builtins")
                .and_then(|m| m.getattr("print"))
                .and_then(|p| p.call1((msg,)));
        }
    })
}

/// 训练/采样统计 → Python dict。
///
/// `skipped_lines`、`io_errors` 是"语料被静默改动/截断"的唯一信号，
/// 必须可被机器断言，而不是只出现在 warning 文本里。
fn build_stats_dict(py: Python<'_>, stats: &CorpusStats) -> PyResult<Py<PyDict>> {
    let (total_lines, total_bytes, skipped_lines, replacement_chars) = stats.snapshot();
    let d = PyDict::new(py);
    d.set_item("total_lines", total_lines)?;
    d.set_item("total_bytes", total_bytes)?;
    d.set_item("skipped_lines", skipped_lines)?;
    d.set_item("replacement_chars", replacement_chars)?;
    d.set_item("io_errors", stats.io_errors())?;
    Ok(d.unbind())
}

/// `serde_json::Value` → Python 对象（dict / list / str / int / float / bool / None）。
///
/// 只用于把 `meta` 这类纯记录块交给 Python，故不做自定义类型映射。
fn json_to_py<'py>(py: Python<'py>, v: &serde_json::Value) -> PyResult<Bound<'py, PyAny>> {
    use serde_json::Value;
    Ok(match v {
        Value::Null => py.None().into_bound(py),
        Value::Bool(b) => b.into_pyobject(py)?.to_owned().into_any(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.into_pyobject(py)?.into_any()
            } else if let Some(u) = n.as_u64() {
                u.into_pyobject(py)?.into_any()
            } else {
                n.as_f64().unwrap_or(f64::NAN).into_pyobject(py)?.into_any()
            }
        }
        Value::String(s) => s.as_str().into_pyobject(py)?.into_any(),
        Value::Array(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(json_to_py(py, item)?)?;
            }
            list.into_any()
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, val) in map {
                dict.set_item(k, json_to_py(py, val)?)?;
            }
            dict.into_any()
        }
    })
}

/// `CompareReport` → Python dict（走 serde，避免逐字段手抄导致漏字段）。
fn report_to_py(py: Python<'_>, report: &CompareReport) -> PyResult<Py<PyDict>> {
    let value = serde_json::to_value(report).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let obj = json_to_py(py, &value)?;
    let dict = obj
        .cast_into::<PyDict>()
        .map_err(|_| PyRuntimeError::new_err("对照报告序列化失败（内部错误）"))?;
    Ok(dict.unbind())
}

/// 对照两个模型文件的合并序列（等价 CLI `bbpe compare`）。
///
/// 回答"采样率 / 语料规模是否足够"：返回 `first_divergence`（0-based，
/// `None` = 前 `compared` 项逐位完全一致）与各分段的三项指标，可直接用于
/// `assert` / 画图 / 入库 —— CLI 只能打印文本表格。
///
/// 只加载 `BpeState`（不建 FSM/Aho-Corasick 缓存），比构造两个
/// `BBPETokenizer` 更省内存。
#[pyfunction]
#[pyo3(
    name = "compare_models",
    signature = (path_a, path_b, *, at=None, allow_legacy=false)
)]
fn py_compare_models(
    py: Python<'_>,
    path_a: PyPath,
    path_b: PyPath,
    at: Option<Vec<usize>>,
    allow_legacy: bool,
) -> PyResult<Py<PyDict>> {
    let at = at.unwrap_or_else(|| DEFAULT_AT.to_vec());
    let opts = LoadOptions {
        allow_legacy,
        validate: true,
    };
    let path_a = path_a.0;
    let path_b = path_b.0;
    let a = path_a.clone();
    let b = path_b.clone();
    let report = py
        .detach(move || -> Result<CompareReport, BbpeError> {
            let sa = BpeState::load_with_options(&a, opts.clone())?;
            let sb = BpeState::load_with_options(&b, opts)?;
            Ok(compare_states(&sa, &sb, &at))
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let dict = report_to_py(py, &report)?;
    let bound = dict.bind(py);
    bound.set_item("a_path", path_a)?;
    bound.set_item("b_path", path_b)?;
    Ok(dict)
}

/// 单独采一次样（等价于 CLI `bbpe sample`）。
///
/// 何时需要它：要把同一份样本训多个模型，或做"rate₁ ⊆ rate₂"的嵌套对照。
/// 日常训练不必用 —— `BBPETrainer.train(sample_rate=...)` 已内建采样。
///
/// 输出先写同目录独占暂存，完整写入并同步后逐文件原子替换。准备/采样失败不改
/// 已有输出；多输出不是联合事务，提交中途失败会报告已提交路径并清理其余暂存。
///
/// 前置校验与 CLI 一致：检查输入/输出别名和采样率区间，正的
/// `heldout_rate` 与 `heldout_out` 必须成对。无效组合不会修改已有输出。
#[pyfunction]
#[pyo3(
    name = "sample_lines",
    signature = (input_path, train_out, *, rate, seed=42, max_bytes=None,
                 heldout_rate=0.0, heldout_seed=43, heldout_out=None)
)]
// 与 `BBPETrainer::train` 同理：Python kwargs 必须扁平展开，拆结构体只会让
// 调用方别扭。9 个参数 = 路径 3 + 采样 5 + 纯 Python 侧 `py`。
#[allow(clippy::too_many_arguments)]
fn py_sample_lines(
    py: Python<'_>,
    input_path: PyPath,
    train_out: PyPath,
    rate: f64,
    seed: u64,
    max_bytes: Option<u64>,
    heldout_rate: f64,
    heldout_seed: u64,
    heldout_out: Option<PyPath>,
) -> PyResult<Py<PyDict>> {
    let owned_input = input_path.0;
    let owned_train = train_out.0;
    let owned_held = heldout_out.map(|p| p.0);
    let input_path = owned_input.as_str();
    let train_out = owned_train.as_str();
    let heldout_out = owned_held.as_deref();
    if !rate.is_finite() || !(0.0..=1.0).contains(&rate) {
        return Err(PyValueError::new_err("rate 必须在 [0, 1]"));
    }
    if !heldout_rate.is_finite() || !(0.0..=1.0).contains(&heldout_rate) {
        return Err(PyValueError::new_err("heldout_rate 必须在 [0, 1]"));
    }
    if heldout_rate > 0.0 && heldout_out.is_none() {
        return Err(PyValueError::new_err(
            "heldout_rate > 0 时必须提供 heldout_out（否则命中行会被静默丢弃）",
        ));
    }
    if heldout_rate == 0.0 && heldout_out.is_some() {
        return Err(PyValueError::new_err(
            "heldout_out 只有在 heldout_rate > 0 时才有效",
        ));
    }
    let mut outputs = vec![("train_out", train_out)];
    outputs.extend(heldout_out.map(|path| ("heldout_out", path)));
    preflight_sample_outputs(input_path, &outputs)?;

    // 采样是纯 IO + CPU，全程放开 GIL（大语料下 Python 线程不该被卡住）。
    let stats = py.detach(move || -> PyResult<_> {
        let fin = File::open(&owned_input).map_err(|e| corpus_file_error(&owned_input, e))?;
        let mut reader = BufReader::with_capacity(1 << 20, fin);
        let train = std::path::Path::new(&owned_train);
        ensure_parent(&owned_train).map_err(|e| sample_output_error("创建输出父目录", train, e))?;
        let (train_file, train_stage) = create_sample_staging(train)?;
        let mut staged = vec![(train, train_stage.clone())];
        let mut guards = vec![TempFileGuard::new(train_stage)];
        let mut train_w = BufWriter::with_capacity(1 << 20, train_file);
        let held = owned_held.as_deref().map(std::path::Path::new);
        let mut held_w = match owned_held.as_deref().zip(held) {
            Some((p, path)) => {
                ensure_parent(p).map_err(|e| sample_output_error("创建输出父目录", path, e))?;
                let (file, staging) = create_sample_staging(path)?;
                guards.push(TempFileGuard::new(staging.clone()));
                staged.push((path, staging));
                Some(BufWriter::with_capacity(1 << 20, file))
            }
            None => None,
        };
        let s = sample_lines_with_context(
            &mut reader,
            &mut train_w,
            held_w.as_mut(),
            SampleParams {
                rate,
                seed,
                heldout_rate,
                heldout_seed,
                max_bytes: max_bytes.unwrap_or(u64::MAX),
            },
            None,
        )
        .map_err(|(op, e)| sample_io_error(op, e, &owned_input, train, held))?;
        train_w
            .get_ref()
            .sync_all()
            .map_err(|e| sample_output_error("同步暂存文件", train, e))?;
        if let Some((w, path)) = held_w.as_ref().zip(held) {
            w.get_ref()
                .sync_all()
                .map_err(|e| sample_output_error("同步暂存文件", path, e))?;
        }
        drop(train_w);
        drop(held_w);
        for (idx, (target, staging)) in staged.iter().enumerate() {
            if let Err(error) = std::fs::rename(staging, target) {
                let committed: Vec<_> = staged[..idx]
                    .iter()
                    .map(|(path, _)| path.display().to_string())
                    .collect();
                return Err(sample_output_error(
                    "提交采样输出",
                    target,
                    format_args!("{error}；已提交文件 {committed:?}；其余暂存文件将清理"),
                ));
            }
        }
        Ok(s)
    })?;

    let d = PyDict::new(py);
    d.set_item("total_lines", stats.total_lines)?;
    d.set_item("total_bytes", stats.total_bytes)?;
    d.set_item("train_lines", stats.train_lines)?;
    d.set_item("train_bytes", stats.train_bytes)?;
    d.set_item("held_lines", stats.held_lines)?;
    d.set_item("held_bytes", stats.held_bytes)?;
    Ok(d.unbind())
}

/// 暴露一个初始化 Rust tracing 日志的函数，在 Python 中调用后才能在控制台看到 Rust 的日志
#[pyfunction]
fn init_rust_logger() {
    let _ = tracing_subscriber::fmt()
        .with_target(false)
        .with_level(true)
        .try_init(); // 使用 try_init 避免重复调用时 panic
}

/// S8 §6.7：best-effort 关闭推理执行器（worker 是常驻线程）。
///
/// 返回值表示关闭前是否确实存在执行器；不保证 worker 立即退出，
/// 它们会在空闲超时点检查标志。进程退出不依赖本函数。
#[pyfunction]
fn shutdown_inference_executor() -> bool {
    crate::bindings::inference_executor::shutdown()
}

#[pymodule]
fn bbpe_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    /// 归因专用：进程级分配计数快照 `(次数, 字节)`。
    #[cfg(feature = "bench-attribution")]
    m.add_function(pyo3::wrap_pyfunction!(_bench_alloc_counts, m)?)?;
    #[cfg(feature = "bench-attribution")]
    m.add_function(pyo3::wrap_pyfunction!(_bench_alloc_reset, m)?)?;
    m.add_class::<PyPatternFlavor>()?;
    m.add_class::<PyTrainerConfig>()?;
    m.add_class::<PyRuntimeConfig>()?;
    m.add_class::<PyBBPETrainer>()?;
    m.add_class::<PyBBPETokenizer>()?;
    // Encoding 是 encode() 的真实返回类型；必须注册到扩展模块，
    // 否则 PyO3 能构造对象但 `from bbpe_tokenizer.bbpe_rs import Encoding`
    // 会失败，类型存根也无法对应运行时。
    m.add_class::<PyEncoding>()?;
    m.add_class::<PyTextFileReader>()?; // 注册新增的类
    m.add_class::<PyJsonlFileReader>()?; // 注册新增的类
    m.add_class::<PyLineIter>()?;
    // 预分词器：pattern 预览 / 覆盖校验（此前只有 Rust 可达）
    m.add_class::<PyPreTokenizer>()?;
    // R6-1 P2：取消令牌与程序化取消异常
    m.add_class::<PyCancelToken>()?;
    m.add("TrainingCancelled", m.py().get_type::<TrainingCancelled>())?;
    m.add("CorpusFileError", m.py().get_type::<CorpusFileError>())?;
    m.add("ModelLoadError", m.py().get_type::<ModelLoadError>())?;
    m.add("ModelSaveError", m.py().get_type::<ModelSaveError>())?;
    m.add_function(wrap_pyfunction!(init_rust_logger, m)?)?;
    // 单独采样（等价 CLI `bbpe sample`）
    m.add_function(wrap_pyfunction!(py_sample_lines, m)?)?;
    // 合并序列对照（等价 CLI `bbpe compare`）
    m.add_function(wrap_pyfunction!(py_compare_models, m)?)?;
    // S8 §6.7：常驻 worker 的 best-effort 关闭；登记 atexit 只做“提示退出”，
    // 不作为正确性前提（进程退出本身即可回收）。
    m.add_function(wrap_pyfunction!(shutdown_inference_executor, m)?)?;
    // 只读连续缓冲区：正式 API，可与 memoryview / NumPy 零拷贝对接。
    m.add_class::<TokenBuffer>()?;
    m.add_class::<DLPackTokens>()?;
    #[cfg(feature = "bench-attribution")]
    m.add_class::<BenchCachedIds>()?;
    #[cfg(feature = "bench-attribution")]
    m.add_function(wrap_pyfunction!(_bench_dlpack_fault, m)?)?;
    #[cfg(feature = "bench-attribution")]
    m.add_function(wrap_pyfunction!(_bench_dlpack_layout, m)?)?;
    #[cfg(feature = "bench-attribution")]
    m.add_function(wrap_pyfunction!(_bench_dlpack_hold_workers, m)?)?;
    // 发布门禁读取该属性：发布产物必须为空列表（见 lib::experimental_features）。
    m.add("EXPERIMENTAL_FEATURES", crate::experimental_features())?;
    if let Ok(atexit) = m.py().import("atexit") {
        if let Ok(func) = m.getattr("shutdown_inference_executor") {
            let _ = atexit.call_method1("register", (func,));
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::resolve_allowed_special;

    /// A3：`encode` 与 `encode_parallel` 必须共用同一套 `allowed_special` 语义。
    ///
    /// 回归背景：m7 修掉了 `encode` 里过窄的判定，却**漏改** `encode_parallel`，
    /// 于是 `["<pad>", "all"]` 在串行路径放行全部 special、在并行路径一个都
    /// 不放行 —— 同一输入两个 API 给出不同 ids，防注入语义被静默降级。
    /// 本测试把判定收敛到 `resolve_allowed_special` 后，用穷举钉住语义。
    #[test]
    fn a3_all_anywhere_allows_every_special() {
        let cases: Vec<Vec<&str>> = vec![
            vec!["all"],
            vec!["all", "all"],
            vec!["<pad>", "all"],
            vec!["all", "<pad>"],
            vec!["<pad>", "<eos>", "all"],
        ];
        for c in cases {
            let v: Vec<String> = c.iter().map(|s| s.to_string()).collect();
            let (set, allow_all) = resolve_allowed_special(Some(&v));
            assert!(allow_all, "{c:?} 含 all 时必须放行全部");
            assert!(
                set.is_empty(),
                "{c:?} 走 allow_all 分支时不应同时产生字面量集合（否则语义含混）"
            );
        }
    }

    #[test]
    fn a3_without_all_uses_literal_set() {
        let v: Vec<String> = vec!["<|im_start|>".into(), "<|im_end|>".into()];
        let (set, allow_all) = resolve_allowed_special(Some(&v));
        assert!(!allow_all);
        assert_eq!(set.len(), 2);
        assert!(set.contains("<|im_start|>"));
        assert!(set.contains("<|im_end|>"));
    }

    #[test]
    fn a3_empty_and_none_allow_no_special() {
        let empty: Vec<String> = vec![];
        let (set, allow_all) = resolve_allowed_special(Some(&empty));
        assert!(!allow_all && set.is_empty(), "空列表不应放行任何 special");

        let (set2, allow_all2) = resolve_allowed_special(None);
        assert!(!allow_all2 && set2.is_empty(), "None 应等价于空列表");
    }

    /// 字面量 `"all"` 只有在**整项就是** "all" 时才触发全放行；
    /// 形如 `"allowed"` / `"ALL"` 的特殊 token 名不应被误判。
    #[test]
    fn a3_only_exact_all_token_matches() {
        for name in ["allowed", "ALL", "All", "all_special", "alll"] {
            let v = vec![name.to_string()];
            let (set, allow_all) = resolve_allowed_special(Some(&v));
            assert!(!allow_all, "{name:?} 不应被当作 all");
            assert!(set.contains(name), "{name:?} 应作为字面量 special 放行");
        }
    }
}

/// 归因专用：自进程启动以来（或上次 `_bench_alloc_reset` 后）的分配次数与字节。
#[cfg(feature = "bench-attribution")]
#[pyfunction]
pub fn _bench_alloc_counts() -> (u64, u64) {
    crate::bench_alloc::counts()
}

/// 归因专用：把分配计数清零。
#[cfg(feature = "bench-attribution")]
#[pyfunction]
pub fn _bench_alloc_reset() {
    crate::bench_alloc::reset();
}
