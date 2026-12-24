// /home/hoare/projects/bbpe_rs/src/tokenizer.rs
use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, ErrorKind, Write};
use std::sync::{Arc, Mutex};
use tracing::info; // 新增

use crate::cancel::{CancelReason, CancelToken};
use crate::error::{BatchEncodeError, BbpeError};
use crate::pre_tokenizer::{PreTokenizer, check_nonempty_pattern};

/// 推理取消检查器：热路径只做一次原子读，`None` 表示不可取消（既有语义不变）。
///
/// 设计约束：
/// - 纯 Rust 类型，不含 Python 对象，可安全传入 Rayon worker；
/// - `None` 时编译器可把分支优化掉，普通 Rust 调用零额外成本；
/// - 只有“检查点”读取标志，取消位由主线程（信号泵）或调用方设置。
pub type CancelCheck<'a> = Option<&'a CancelToken>;

/// BPE 合并循环内的取消检查间隔（合并次数）。单次检查是一次 acquire 读，
/// 这个量级让检查成本落在 1e-4 量级，同时保证长 chunk 可被及时打断。
const CANCEL_CHECK_MERGES: usize = 1024;

/// P0-3：BPE 初始化 / 输出扫描的取消检查间隔（按处理的字节数计）。
/// 这两段每次迭代只做一次哈希查表或一次 push，比合并循环更轻；取与
/// `CANCEL_CHECK_MERGES` 同量级，保证超长无候选 chunk 也能被及时打断。
const CANCEL_CHECK_SCAN: usize = 4096;

#[cfg(test)]
thread_local! {
    static CANCEL_TEST_HOOK: RefCell<Option<Box<dyn FnMut()>>> = RefCell::new(None);
}

#[inline(always)]
pub(crate) fn cancelled(cancel: CancelCheck<'_>) -> bool {
    #[cfg(test)]
    CANCEL_TEST_HOOK.with(|hook| {
        if let Some(hook) = hook.borrow_mut().as_mut() {
            hook();
        }
    });
    // 基准 A/B：全部推理检查点共用此编译期门控。
    if cfg!(feature = "experiment-no-cancel-checks") {
        return false;
    }
    match cancel {
        Some(token) => token.is_cancelled(),
        None => false,
    }
}

/// 取消后返回的错误：保持可机器识别，且不把部分结果当正常产出。
fn cancel_error(cancel: CancelCheck<'_>) -> BbpeError {
    BbpeError::InferenceCancelled(cancel.map(|t| t.reason()).unwrap_or(CancelReason::User))
}

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

enum ChunkJob<'a> {
    Special {
        id: i32,
        token_str: &'a str,
        offset: (usize, usize),
    },
    Normal {
        bytes: &'a [u8],
        offset: usize,
    },
}

// ---------- 新增：状态机属性 ----------
#[derive(Clone, Copy)]
pub struct FSMProperties {
    pub provides: usize, // 该 Token 开头提供了多少个延续字节 (10xxxxxx)
    pub hangs: usize,    // 该 Token 结尾悬空了多少个字节未补齐
}

// 辅助函数：判断该 Token 是否符合当前的 pending 状态
#[inline(always)]
fn is_valid_for_pending(provides: usize, len: usize, pending: usize) -> bool {
    if pending == 0 {
        return provides == 0; // 状态健康时，绝不接受无头延续字节
    }
    if provides > 0 && provides <= pending {
        if provides == pending {
            return true; // 完美满足了前序悬空，后续无论是 ASCII 还是新 Starter 都合法
        } else {
            return provides == len; // 如果没满足完，那这个 Token 必须纯粹由延续字节组成！
        }
    }
    false
}

/// UTF-8 前导字节 → 还需多少个延续字节（R4-17）。
///
/// **保证边界（第五轮收敛）**：本函数只校验*前导字节区间*
/// （C2..=DF / E0..=EF / F0..=F4），**不是**序列级完整 UTF-8 校验器：
/// surrogate（`ED A0 80`）与超范围标量（`F4 90 80 80`）在计数层面仍会被
/// “当作完整字符消费”。继续生成时，FSM 只约束候选 token 续接当前悬空前导；
/// 调用方若在任意位置外部停止，末尾仍可能留下未完成字符，因此不保证最终输出是
/// 完整 UTF-8，也不杜绝一切非法序列（后者取决于词表内容，以 decode 为准）。
/// 所有声明处（Python docstring / 使用说明）均按此口径措辞；类名
/// `UTF8StrictLogitsProcessor` 为历史名称，保留以兼容 API。
///
/// 返回 0 表示**不是**合法前导字节。原实现把 `192..=223` 与 `240..=247`
/// 整段当作合法前导，放行了 C0/C1（overlong 编码）与 F5–F7（超出 U+10FFFF，
/// RFC 3629 明令保留）—— 于是 `C0 80` 这类非法序列会被 FSM 当作"合法
/// 2 字节字符"放行。
#[inline(always)]
fn utf8_lead_hangs(b: u8) -> usize {
    match b {
        0xC2..=0xDF => 1, // 2 字节字符（排除 overlong 的 C0/C1）
        0xE0..=0xEF => 2, // 3 字节字符
        0xF0..=0xF4 => 3, // 4 字节字符（排除超范围的 F5–F7）
        _ => 0,           // ASCII / 延续字节 / 非法字节：不开启悬空
    }
}

/// 由 token 字节计算 FSM 属性（provides / hangs）。**唯一实现** ——
/// `BBPETokenizer::load_with_options` 与本文件的单测共用，杜绝两份逻辑漂移
/// （R4-17 的字节区间修正曾因测试里另抄一份而只修了一半）。
#[inline(always)]
fn fsm_props_of(bytes: &[u8]) -> FSMProperties {
    let len = bytes.len();
    // provides = 开头连续延续字节（10xxxxxx）个数
    let mut provides = 0;
    while provides < len && (128..=191).contains(&bytes[provides]) {
        provides += 1;
    }
    // hangs = 结尾悬空（未补齐）的字符还需多少延续字节
    let mut hangs = 0;
    for &b in &bytes[provides..] {
        if hangs > 0 {
            if (128..=191).contains(&b) {
                hangs -= 1; // 满足一个
            } else {
                hangs = utf8_lead_hangs(b); // 坏死重置，按当前字节重新判定
            }
        } else {
            hangs = utf8_lead_hangs(b);
        }
    }
    FSMProperties { provides, hangs }
}

/// R4-5：模型 id 跨度预算。`BBPETokenizer` 按 `max_id + 1` 分配两份稠密数组
/// （`fsm_props_array` 16 B + `vocab_strings` 24 B ≈ 40 B/条），合法模型的
/// id 跨度与词表规模相称（256 + merges + specials）。含 `"2147483647": [0]`
/// 这类**结构合法但稀疏**的模型会在加载期尝试 GB 级分配（不可信模型目录的
/// OOM DoS），且 `max_id + 1` 在 `i32::MAX` 时溢出（debug panic / release 回绕）。
/// 这里用 i64 预算统一拒绝，加载路径（validate=false 亦生效）提前失败。
pub(crate) const MAX_MODEL_ID_SPAN: i64 = 1 << 24; // 16,777,216 条 ⟹ 稠密数组 ~670 MB 上限

/// 拒绝"稀疏大 id"模型（R4-5）。`BpeState::load_with_options` 与
/// `BBPETokenizer::load_with_options`（程序内构造的 state）共用。
pub(crate) fn reject_sparse_ids(vocab: &HashMap<i32, Vec<u8>>) -> Result<(), BbpeError> {
    let max_id = vocab.keys().copied().max().unwrap_or(0) as i64;
    if max_id + 1 > MAX_MODEL_ID_SPAN {
        return Err(BbpeError::InvalidModelFormat(format!(
            "vocab 最大 id {max_id} 超过加载预算（最大 {}）：该值会触发约 {} MB 的稠密数组分配，\
             疑似稀疏大 id 的损坏或恶意模型（合法模型的 id 跨度与词表规模相称）",
            MAX_MODEL_ID_SPAN - 1,
            MAX_MODEL_ID_SPAN * 40 / 1_000_000
        )));
    }
    Ok(())
}

// 你的原有结构体不变
/// 解析模型 JSON 中的 id 字符串。**拒绝负数**（M1）。
///
/// 负数在 `as usize` 转换后会变成 `usize::MAX` 量级的巨值，进而在
/// `BBPETokenizer` 的 O(1) 预计算数组处造成越界 panic。契约要求这类损坏
/// 必须在解析期被拒绝，而不是让 panic 发生时才暴露。
fn parse_nonneg_id(s: &str) -> Option<i32> {
    match s.parse::<i32>().ok() {
        Some(v) if v >= 0 => Some(v),
        _ => None,
    }
}

#[derive(Eq, PartialEq)]
struct MergeItem {
    rank: i32,
    pos: usize,
    id0: i32,
    id1: i32,
}

impl Ord for MergeItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.pos.cmp(&self.pos))
    }
}

impl PartialOrd for MergeItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// ---------- 编码热路径优化（2026-11-05）----------
//
// 实测定位：10MB 中文里 encode 有 92% 时间在 BPE 合并，成本可拟合为
//   `0.174 µs/字节 + 0.214 µs/chunk`；chunk 平均只有 8.9 字节 ⟹ 每个 chunk 的
// 固定开销不可忽略。原实现每个 chunk 都要新建 5 个结构（ids / prev / next /
// deleted / BinaryHeap），且每个相邻 pair 都要对 `HashMap<(i32,i32),i32>` 做一次
// SipHash 查找。下面两处改动分别消除这两项：
//   1. 线程局部工作区复用（不再 per-chunk 分配）
//   2. 打包成 u64 的 FxHashMap 索引（一次哈希替代元组哈希 + SipHash）

/// 把 (p0, p1) 打包成 u64：高 32 位 p0、低 32 位 p1。id 恒为非负，直接转 u32。
#[inline(always)]
fn pack_pair_key(p0: i32, p1: i32) -> u64 {
    ((p0 as u32 as u64) << 32) | (p1 as u32 as u64)
}

/// 每线程复用的 BPE 工作区。`clear()` 保留容量，热路径上零分配。
#[derive(Default)]
struct BpeScratch {
    ids: Vec<i32>,
    prev: Vec<isize>,
    next: Vec<isize>,
    deleted: Vec<bool>,
    heap: BinaryHeap<MergeItem>,
    /// 仅 A/B 变体 `BBPE_VARIANT_I3A_OFFSETS=A` 使用（旧逐字节偏移数组）。
    /// B 路径从不触碰它，保持为空 Vec。
    legacy_offsets: Vec<(usize, usize)>,
}

thread_local! {
    static BPE_SCRATCH: RefCell<BpeScratch> = RefCell::new(BpeScratch::default());
}

// ---------- chunk 级 memo（2026-11-05）----------
//
// 实测 chunk 重复度：10MB 中文里 1,117,445 个 chunk 只有 248,242 个唯一值
// （理想命中率上限 77.8%，top10 个 chunk 占 33.7%）⟹ 短 chunk 的合并结果
// 高度可复用。纯汉字长段（510B chunk）命中率为 0，故只缓存短 chunk。
//
// 只在**裸 ID 路径**（`track == None`）生效：带 offsets 的调用需要逐 token 的
// 字节区间，无法直接复用缓存。缓存按 tokenizer 实例隔离（`owner`），避免
// 同一线程先后使用两个模型时串味。
const MEMO_MAX_CHUNK: usize = 32; // 只缓存 ≤32 字节的 chunk
const MEMO_CAP: usize = 200_000; // A 变体：每线程最多缓存条目数（约 30~40 MB 上限）

// ---------- I4(B)：字节预算 + 分代淘汰（§15.6 判据：表满后丢弃 4.33M 次）----------
// 大语料实测：固定 200K 条/线程在语料前段就填满，之后 4.33M 次新 chunk 全部被丢弃，
// 缓存无法适应分布漂移。B 策略：
//   * 预算按**字节**计（key + value×4 + 每条约 64 B 哈希表开销），不按条目数；
//   * 分代：新条目进 young；在 young 被再次命中则晋升到 old；young 超过其预算
//     整代清空（未被再次命中的新条目直接淘汰）；old 超过预算整代清空（热条目会在
//     下一次 young 命中时重新晋升）。每条记录零额外 bookkeeping，命中只做一次 move；
//   * 线程数关联：每线程预算 = min(MEMO_BUDGET_PER_THREAD_MAX, 总预算 / 线程数)，
//     防止 RSS 随 Rayon 线程数线性失控。
// 热路径无共享原子；诊断计数仍只在 BBPE_DIAG=1 时累加。
const MEMO_BUDGET_PER_THREAD_MAX: usize = 4 << 20; // 4 MiB
const MEMO_BUDGET_TOTAL: usize = 32 << 20; // 32 MiB（所有线程合计上限）
const MEMO_ENTRY_OVERHEAD: usize = 64;

#[inline]
fn memo_entry_bytes(k: &[u8], v: &[i32]) -> usize {
    k.len() + v.len() * 4 + MEMO_ENTRY_OVERHEAD
}

/// I4-C young 条目值：(缓存的 ID 序列, 命中计数)
type MemoHitCount = (Box<[i32]>, u8);

#[derive(Default)]
struct ChunkMemo {
    owner: u64,
    map: FxHashMap<Box<[u8]>, Box<[i32]>>,
    // ---- I4(B) 分代状态 ----
    young: FxHashMap<Box<[u8]>, Box<[i32]>>,
    /// I4-C：young 条目带命中计数；第二次命中才晋升，第一次只 +1
    young_c: FxHashMap<Box<[u8]>, MemoHitCount>,
    old: FxHashMap<Box<[u8]>, Box<[i32]>>,
    young_bytes: usize,
    old_bytes: usize,
    /// 本线程字节预算（首次使用时按线程数计算并缓存）
    budget: usize,
    /// I4-C 随机淘汰的线程本地状态
    rng: u64,
}

impl ChunkMemo {
    #[inline]
    fn budget(&mut self) -> usize {
        if self.budget == 0 {
            let threads = rayon::current_num_threads().max(1);
            self.budget = MEMO_BUDGET_PER_THREAD_MAX
                .min(MEMO_BUDGET_TOTAL / threads)
                .max(256 << 10);
        }
        self.budget
    }
}

// ---------- I4 诊断：memo 命中/字节统计（§14.5）----------
// 仅 `BBPE_DIAG=1` 时累加；跨线程求和用原子量（Rayon worker 无法枚举）。
// `memo_bytes` 是 key+value 的近似驻留字节（不含哈希表开销）。
static MEMO_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMO_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMO_INSERTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMO_DROPS_FULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMO_OWNER_RESETS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMO_BYTES: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

/// I4 诊断快照（累计值，读取后清零）。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MemoStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub drops_full: u64,
    pub owner_resets: u64,
    /// key+value 近似驻留字节（可为所有线程之和）
    pub approx_bytes: i64,
}

/// 读取并清零 memo 诊断统计（`BBPE_DIAG=1` 时才有非零值）。
pub fn take_memo_stats() -> MemoStats {
    use std::sync::atomic::Ordering::Relaxed;
    MemoStats {
        hits: MEMO_HITS.swap(0, Relaxed),
        misses: MEMO_MISSES.swap(0, Relaxed),
        inserts: MEMO_INSERTS.swap(0, Relaxed),
        drops_full: MEMO_DROPS_FULL.swap(0, Relaxed),
        owner_resets: MEMO_OWNER_RESETS.swap(0, Relaxed),
        approx_bytes: MEMO_BYTES.swap(0, Relaxed),
    }
}

#[inline(always)]
fn memo_diag_enabled() -> bool {
    crate::trainer::diag_enabled()
}

thread_local! {
    static CHUNK_MEMO: RefCell<ChunkMemo> = RefCell::new(ChunkMemo::default());
}

#[derive(Debug, Clone)]
pub struct Encoding {
    pub ids: Vec<i32>,
    pub tokens: Vec<String>,
    pub offsets: Vec<(usize, usize)>,
}

// A8：`TokenType` / `SftEncoding` 已随 `encode_with_types` 一并删除
// （零调用者，且其"按 token 类型掩码"语义与 Python 侧实际使用的
//   "按对话轮次角色掩码"不同 —— 后者才是 SFT 的正确语义）。
// 详见 `BBPETokenizer::encode_ordinary_batch` 上方的说明。

// =========================================================
// 模型契约 v1（Model Contract v1，见 docs/v2输入输出标准规范技术方案.md §7）
// =========================================================

/// 模型格式标识。`ExtendedTokenizerModel::format` 的固定值（MUST）。
pub const MODEL_FORMAT: &str = "bbpe-rs-model";

/// 当前模型契约版本（MUST）。加载器 **MUST** 拒绝更高的 `format_version`。
pub const FORMAT_VERSION: u32 = 1;

/// 编译期注入的 git commit（由 `build.rs` 提供；取不到时为 `unknown`）。
pub fn git_commit() -> &'static str {
    option_env!("GIT_COMMIT").unwrap_or("unknown")
}

/// 语料侧统计（§7.1 `meta.corpus`，配合 §6.6 计数上报）
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CorpusMeta {
    /// reader 类型：`text` / `jsonl:text` / `jsonl:conversations` / `jsonl:dynamic`
    pub reader: String,
    /// 物理行数（含空行与坏行）
    pub total_lines: u64,
    /// 读入的原始字节数（剥离行尾前）
    pub total_bytes: u64,
    /// 被静默跳过的行数（逐 reader 语义见规范 §6.3）
    pub skipped_lines: u64,
    /// 非法 UTF-8 被替换为 U+FFFD 的次数（§6.2）
    pub replacement_chars: u64,
    /// R4-7：读取中途 IO 错误次数。`> 0` 表示语料被**截断**（其后内容未读），
    /// 与"正常读到 EOF"有本质区别。旧模型无此字段 ⟹ 反序列化时取 0。
    #[serde(default)]
    pub io_errors: u64,
}

/// 采样参数（§7.1 `meta.sampling`）。仅采样训练（v7 剖面）写出；全量训练时缺省。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingMeta {
    pub rate: f64,
    pub seed: u64,
    pub heldout_rate: f64,
    pub heldout_seed: u64,
}

/// 训练参数与结果（§7.1 `meta.train`）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainMeta {
    /// 原始训练目标（含 special token），不是实际词表条目数。
    pub vocab_size: usize,
    pub min_frequency: u32,
    /// 当前模型实际保留的合并规则数（截断后会更新）。
    pub actual_merges: usize,
    /// 原始训练停止的原因；截断不会重新训练，也不会改变此字段。
    ///
    /// - `vocab_size_reached`：已完成目标所需的合并轮次。
    /// - `min_frequency_terminated`：最佳候选 pair 的频次低于 `min_frequency`。
    /// - `no_more_pairs`：没有剩余的可合并 pair。
    pub end_reason: String,
    pub max_chunk_bytes: usize,
    /// m6：首次实际移除合并时记录原始训练目标 `vocab_size`。
    /// 请求未移除合并时保留原值；`None` 表示未记录截断来源。
    ///
    /// 存在意义：截断后 `vocab_size` 仍是**训练时**的目标值（事实，不应改写），
    /// 但只看 `vocab_size` 会让人误以为模型有那么大。有了 `truncated_from`
    /// 就能一眼看出"这是从 X 截断到 Y 的"，且 `actual_merges` 才是真实规模。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncated_from: Option<usize>,
}

/// 评估结果（§7.1 `meta.eval`，MAY）
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvalMeta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub held_out_bytes: Option<u64>,
    // M3：同 DTO 主字段，改用 BTreeMap 保证 meta 块亦可逐字节比对
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fertility_at_k: Option<BTreeMap<String, f64>>,
}

/// 模型元信息（§7.1）。**纯记录**：加载器 MUST 忽略未知字段（ADR-4），
/// 缺失任何子块均不影响加载。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelMeta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bbpe_rs_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub git_commit: Option<String>,
    /// 产出该模型的产品剖面：`v2` | `v7`（§9）。**仅为元信息**，不代表格式差异（ADR-1）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corpus: Option<CorpusMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling: Option<SamplingMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train: Option<TrainMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval: Option<EvalMeta>,
}

// 1. 统一的数据传输对象 (DTO)，同时支持序列化与反序列化
#[derive(Serialize, Deserialize)]
pub struct ExtendedTokenizerModel {
    /// MUST（v1 起）。缺失 ⟹ v0 旧格式（迁移模式，见规范 §7.5）
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// MUST（v1 起）。缺失 ⟹ v0；**未知且 > 1** ⟹ `UnsupportedFormatVersion`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format_version: Option<u32>,
    // M3：序列化容器由 HashMap 改为 BTreeMap —— std HashMap 的迭代序受 RandomState
    // 进程级随机种子影响，会导致"同配置重训"产出的模型文件字节序不同，
    // 使 `SaveOptions::no_meta` 承诺的逐字节比对失效。BTreeMap 按键字典序输出，
    // 跨进程/跨运行稳定。反方向（加载）同样受益：读入顺序确定。
    pub vocab: BTreeMap<String, Vec<u8>>,
    pub merges: BTreeMap<String, i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub added_tokens: Option<BTreeMap<String, i32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pre_tokenizer_pattern: Option<String>,
    /// 单 chunk 字节上限；旧模型缺失时兼容默认值 512。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_chunk_bytes: Option<usize>,
    /// MAY。纯记录块，未知字段 MUST 被忽略
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<ModelMeta>,
}

/// 保存选项（§7.6）
#[derive(Debug, Clone, Default)]
pub struct SaveOptions {
    /// 完全省略 `meta` 块：使"同配置重训"的模型文件可逐字节比对（配合确定性测试 T-7）
    pub no_meta: bool,
}

/// 加载选项（§7.4 兼容矩阵）
#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// 豁免 v0 模型的 `pre_tokenizer_pattern` 缺失（回退 DEFAULT_PATTERN 并打印警告）。
    /// **仅豁免 Q2**，V1–V7 自洽性校验照常执行（规范 §7.4）。
    pub allow_legacy: bool,
    /// 加载时执行 V1–V7 自洽性校验。默认 `true`。
    pub validate: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            allow_legacy: false,
            validate: true,
        }
    }
}

// 2. 统一的数据载体 (Single Source of Truth)
#[derive(Clone)]
pub struct BpeState {
    pub vocab: HashMap<i32, Vec<u8>>,
    pub merges: HashMap<(i32, i32), i32>,
    /// `merges` 的打包快速索引（`pack_pair_key` 生成的 u64 → new_id），仅供编码热路径。
    /// 与 `merges` 必须同步：在 [`BpeState::load`] / [`BpeState::truncate_to_k`] 以及
    /// trainer 构造 state 之后调用 [`BpeState::rebuild_merges_fast`]。
    pub(crate) merges_fast: FxHashMap<u64, i32>,
    pub special_tokens: HashMap<String, i32>,
    pub pre_tokenizer_pattern: String,
    /// 单 chunk 字节上限；旧模型缺失时使用默认值。
    pub max_chunk_bytes: usize,
    /// 模型元信息（MAY）。保存时写出，加载时原样带回；不参与任何算法逻辑。
    pub meta: Option<ModelMeta>,
    /// 该文件实际的 `format_version`（加载时记录；`None` = 新建或 v0 旧格式）。
    /// 保存时一律写 [`FORMAT_VERSION`]，与本字段无关。
    pub format_version: Option<u32>,
    /// A4：该文件实际声明的 `format`（加载时记录；`None` = v0 旧格式未声明）。
    ///
    /// 此前**只**记录 `format_version`，导致 `inspect` 拿不到真实值，只能把
    /// 常量 [`MODEL_FORMAT`] 打印出来 —— 于是无论文件里有没有 `format`，输出
    /// 都是 `bbpe-rs-model`。契约诊断工具在契约字段上误报，比不诊断更糟。
    pub format: Option<String>,
    /// m8：加载时是否发生过 `pre_tokenizer_pattern` 缺失回退（Q2 静默 fallback）。
    ///
    /// 纯运行时标记，不参与序列化（`BpeState` 本身不实现 Serialize）。
    /// 存在意义：回退时 Rust 侧只发 `tracing::warn`，而 Python 默认未装
    /// subscriber ⟹ 用户完全看不到"正在用错误的 pattern 分词"。绑定层据此
    /// 发出 Python 可见的告警。
    pub legacy_pattern_fallback: bool,
}

/// 在目标文件的**同一目录**下，以 `create_new(true)` 独占创建本次调用专用的
/// 暂存文件（R01：并发隔离 + 不跟随预置符号链接）。
///
/// 返回 `(已打开的独占文件, 暂存路径)`。命名里带 `pid + 进程内自增序号 + 纳秒`
/// 三重分量：同进程多线程靠序号区分，跨进程靠 pid，跨 pid 复用靠纳秒。
/// 极端情况下仍可能撞名（同 pid + 同序号不可能，故仅需防御上一次崩溃残留），
/// 因此 `AlreadyExists` 时重试若干次而不是直接失败。
pub(crate) fn create_staging_file(filepath: &str) -> Result<(File, std::path::PathBuf), BbpeError> {
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    let target = std::path::Path::new(filepath);
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => std::path::PathBuf::from("."),
    };
    for _ in 0..16 {
        let seq = SEQ.fetch_add(1, AtomicOrdering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let cand = parent.join(format!(
            ".bbpe.part.{}.{}.{}",
            std::process::id(),
            seq,
            nanos
        ));
        match OpenOptions::new().write(true).create_new(true).open(&cand) {
            Ok(f) => return Ok((f, cand)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Err(BbpeError::IoError(std::io::Error::new(
        ErrorKind::AlreadyExists,
        format!("无法为 {filepath} 创建独占暂存文件（连续 16 次撞名）"),
    )))
}

impl BpeState {
    /// 实际词表条目数，包含 special token，不包含未分配的 ID。
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// 普通词表规模（256 个基础字节 + 实际合并数），即 `cut` / `sweep` 的 `--vocab` 口径。
    pub fn ordinary_vocab_size(&self) -> usize {
        256 + self.actual_merges()
    }

    /// 已注册的 special token 数。
    pub fn special_token_count(&self) -> usize {
        self.special_tokens.len()
    }

    /// 当前模型实际保留的合并规则数，直接从规则表读取，不依赖元数据。
    pub fn actual_merges(&self) -> usize {
        self.merges.len()
    }

    /// 按原 token ID 索引所需的最小行数（最大非负 ID + 1，无非负 ID 时为 0）。
    ///
    /// special token 的原 ID 在早停和截断后保持不变，因此跨度可能大于条目数。
    pub fn id_span(&self) -> usize {
        self.vocab
            .keys()
            .copied()
            .max()
            .and_then(|id| usize::try_from(id).ok())
            .map_or(0, |id| id + 1)
    }

    /// 原始训练目标（含 special token）；缺少 `meta.train` 时返回 `None`。
    /// 此值可能大于实际条目数，且截断不会改变它。
    pub fn target_vocab_size(&self) -> Option<usize> {
        Some(self.meta.as_ref()?.train.as_ref()?.vocab_size)
    }

    /// 重建编码热路径用的打包索引。任何改动过 `merges` 的操作都必须调用一次。
    pub(crate) fn rebuild_merges_fast(&mut self) {
        let mut fast = FxHashMap::default();
        fast.reserve(self.merges.len());
        for (&(p0, p1), &new_id) in &self.merges {
            fast.insert(pack_pair_key(p0, p1), new_id);
        }
        self.merges_fast = fast;
    }

    /// 热路径查表：一次 u64 哈希（FxHash）替代 `(i32,i32)` 元组的 SipHash。
    #[inline(always)]
    fn merge_lookup(&self, p0: i32, p1: i32) -> Option<i32> {
        self.merges_fast.get(&pack_pair_key(p0, p1)).copied()
    }

    pub fn load(filepath: &str) -> Result<Self, BbpeError> {
        Self::load_with_options(filepath, LoadOptions::default())
    }

    /// 按加载选项读取模型（§7.4 兼容矩阵）。
    ///
    /// - `format_version` 缺失 ⟹ v0 旧格式；**未知且 > [`FORMAT_VERSION`]** ⟹ `UnsupportedFormatVersion`
    /// - `pre_tokenizer_pattern` 缺失 ⟹ 默认报错 `MissingPreTokenizerPattern`；
    ///   `allow_legacy = true` 时回退 DEFAULT_PATTERN 并打印警告（**仅豁免此条**）
    /// - `validate = true` 时执行 V1–V7 自洽性校验
    pub fn load_with_options(filepath: &str, opts: LoadOptions) -> Result<Self, BbpeError> {
        let file = File::open(filepath)?;
        let reader = BufReader::new(file);
        let model: ExtendedTokenizerModel = serde_json::from_reader(reader)?;

        // ---- format / format_version（§7.2）----
        // v1 起两者 MUST 同时存在：半新半旧的组合（只有其一）更可能是损坏或
        // 手工编辑的文件，直接报 `InvalidModelFormat` 而非按 v0 宽容处理
        match (&model.format, model.format_version) {
            (Some(f), Some(v)) => {
                if f != MODEL_FORMAT {
                    return Err(BbpeError::InvalidModelFormat(format!(
                        "未知 format: {f:?}（期望 {MODEL_FORMAT:?}）"
                    )));
                }
                if v > FORMAT_VERSION {
                    return Err(BbpeError::UnsupportedFormatVersion(v, FORMAT_VERSION));
                }
            }
            (Some(f), None) => {
                return Err(BbpeError::InvalidModelFormat(format!(
                    "模型含 format={f:?} 但缺 format_version（v1 起两者必须同时存在）"
                )));
            }
            (None, Some(v)) => {
                return Err(BbpeError::InvalidModelFormat(format!(
                    "模型含 format_version={v} 但缺 format（v1 起两者必须同时存在）"
                )));
            }
            (None, None) => info!("加载 v0 旧格式模型（无 format/format_version）: {filepath}"),
        }
        let meta = model.meta;

        let mut merges = HashMap::new();
        for (k, v) in model.merges {
            // 坏数据必须报错而非静默吞掉（unwrap_or(0) 会把损坏模型伪装成合法空表，
            // 污染 train_vocab 的推论 7 判据等一切回读逻辑）
            let parts: Vec<&str> = k.split(',').collect();
            if parts.len() != 2 {
                return Err(BbpeError::InvalidModelFormat(format!(
                    "merges key 应为 \"p0,p1\": {k:?}"
                )));
            }
            let p0 = parse_nonneg_id(parts[0]).ok_or_else(|| {
                BbpeError::InvalidModelFormat(format!("merges key 的 p0 不是非负整数: {k:?}"))
            })?;
            let p1 = parse_nonneg_id(parts[1]).ok_or_else(|| {
                BbpeError::InvalidModelFormat(format!("merges key 的 p1 不是非负整数: {k:?}"))
            })?;
            merges.insert((p0, p1), v);
        }

        let mut vocab = HashMap::new();
        for (k, v) in model.vocab {
            // M1：负 id 必须在此处拒绝。`id as usize` 对负数得到 usize::MAX 量级的巨值，
            // 会在 BBPETokenizer 的 O(1) 数组构建处越界 panic。加载时可关闭
            // 自洽性校验，因此解析本身也必须拒绝负 ID。
            let id = parse_nonneg_id(&k).ok_or_else(|| {
                BbpeError::InvalidModelFormat(format!("vocab key 不是非负整数 id: {k:?}"))
            })?;
            vocab.insert(id, v);
        }

        // M3：DTO 用 BTreeMap 保证序列化键序确定；BpeState 内部仍用 HashMap（查找更快）
        let special_tokens: HashMap<String, i32> =
            model.added_tokens.unwrap_or_default().into_iter().collect();
        // C1（2026-10-12 评审）：空 special token（""）无任何语义（零字节、解码为空），
        // 且 AhoCorasick 的空 pattern 在每个字节位都匹配（含 UTF-8 字符内部的延续
        // 字节位置）⟹ encode/encode_parallel 的 `&text[start..end]` 在非字符边界
        // 切片直接 panic。除了 V6 校验，还须在解析期拒绝（validate=false 时同样生效）。
        for (text, &id) in &special_tokens {
            if text.is_empty() {
                return Err(BbpeError::InvalidModelFormat(format!(
                    "added_tokens 含空字符串 special token（id {id}）：空 pattern 会在每个字节位匹配，\
                     encode 必崩；空 token 无保留价值，请删除该条目"
                )));
            }
        }
        for (text, &id) in &special_tokens {
            vocab.insert(id, text.as_bytes().to_vec());
        }

        // R4-5：稀疏大 id 提前拒绝（在分配任何稠密数组之前）
        reject_sparse_ids(&vocab)?;

        // ---- pre_tokenizer_pattern：缺失是静默错误源（Q2），v1 起默认报错 ----
        // m8：同时置位 `legacy_pattern_fallback`，让调用方（尤其 Python 绑定，
        // 默认无 tracing subscriber）能把"正在用错误 pattern"这件事暴露给用户。
        let mut legacy_pattern_fallback = false;
        let pre_tokenizer_pattern = match model.pre_tokenizer_pattern {
            Some(p) => p,
            None if opts.allow_legacy => {
                legacy_pattern_fallback = true;
                tracing::warn!(
                    "模型 {filepath} 缺少 pre_tokenizer_pattern（v0 旧格式），已回退 DEFAULT_PATTERN。\
                     若该模型训练时使用了自定义 pattern，加载结果将是错的 —— 请用 \
                     `inspect_model --migrate <in> <out> --pattern <regex>` 迁移。"
                );
                crate::pre_tokenizer::DEFAULT_PATTERN.to_string()
            }
            None => return Err(BbpeError::MissingPreTokenizerPattern),
        };

        let mut state = Self {
            vocab,
            merges,
            // 下面立刻 rebuild，先占位避免半初始化状态被误用
            merges_fast: FxHashMap::default(),
            special_tokens,
            pre_tokenizer_pattern,
            max_chunk_bytes: model
                .max_chunk_bytes
                .or_else(|| {
                    meta.as_ref()
                        .and_then(|m| m.train.as_ref().map(|t| t.max_chunk_bytes))
                })
                .unwrap_or(crate::pre_tokenizer::DEFAULT_MAX_CHUNK_BYTES),
            meta,
            format: model.format,
            format_version: model.format_version,
            // m8：记录本次加载是否走了 DEFAULT_PATTERN 回退，供绑定层告警
            legacy_pattern_fallback,
        };
        state.rebuild_merges_fast();
        // 默认开启自洽性校验；allow_legacy 仅豁免 pattern 缺失，不豁免 V1–V7。
        if opts.validate {
            state.validate()?;
        }
        Ok(state)
    }

    /// 按 BPE 贪心前缀性质截断：保留前 k 次合并（`new_id < 256 + k`）。
    ///
    /// 依据（方案 §19.1，实测确证 100,000/100,000 逐位一致）：
    ///   1. `new_id = 256 + i` 把合并次序编码进 id ⟹ 按 id 截断即得前 k 次合并的词表；
    ///   2. 第 i 次 merge 的输入 token 只可能是基础字节或前 i-1 次合并的产物，
    ///      即 key `(a,b)` 必满足 `a,b < new_id < limit` ⟹ retain 后词表自洽闭合。
    ///
    /// 返回实际保留的 merges 数 `k' = min(k, self.merges.len())`（超出 K_max 自动钳制）。
    ///
    /// special_tokens 位于词表尾部（id ≥ base_vocab_size），截断会把它们从 vocab 中
    /// 删除；本方法会**重新注入**（与 `BpeState::load` 的行为一致），保证截断后的
    /// state 自身仍满足 V5 —— `validate()` 对 `truncate_to_k` 的产物保持幂等。
    ///
    /// 实际移除合并时，若有 `meta.train`，同步更新 `actual_merges`，并在
    /// `truncated_from` 缺失时记录原始训练目标。若未移除合并，模型和元数据均不变。
    /// 不会创建缺失的元数据，也不会改变格式版本或 special token ID。
    pub fn truncate_to_k(&mut self, k: usize) -> usize {
        let k = k.min(self.merges.len());
        // 请求未实际移除任何 merge 时保持真正 no-op：不仅词表和索引，meta
        // 也不得被改写（尤其不能把一次超范围请求伪装成 cut 产物）。
        if k == self.merges.len() {
            return k;
        }
        let limit = (256 + k) as i32;
        self.vocab.retain(|&id, _| id < limit);
        self.merges.retain(|_, &mut nid| nid < limit);
        // merges 变了 ⟹ 打包索引必须同步，否则热路径仍按旧词表合并
        self.rebuild_merges_fast();
        for (text, &id) in &self.special_tokens {
            if id >= limit {
                self.vocab.insert(id, text.as_bytes().to_vec());
            }
        }
        let actual_merges = self.actual_merges();
        if let Some(train) = self.meta.as_mut().and_then(|meta| meta.train.as_mut()) {
            train.actual_merges = actual_merges;
            train.truncated_from.get_or_insert(train.vocab_size);
        }
        k
    }

    /// 模型自洽性校验 **V1–V7**。任一条不满足时返回 [`BbpeError::ModelValidation`]。
    ///
    /// 各条均**可从模型自身推导**，不依赖训练时参数（`base_vocab_size` 等在截断后不可恢复，故不采用）：
    /// - V1 vocab 含 0–255 全部基础字节，**且不含负 id**
    /// - V2 每条 merge 的 `(p0, p1)` 与 `new_id` 均在 vocab 中（词表闭合）
    /// - V3 merges 的 `new_id` 集合恰为连续区间 `{256, …, 256+m−1}`（保证"按 id 截断 = 前 k 次合并"）
    /// - V4 `pre_tokenizer_pattern` 非空且可编译
    /// - V5 `added_tokens` id 互不重复、均大于最大 `new_id`（尾部性质），且字节与 vocab 中同 id 条目一致
    /// - V6 `added_tokens` 文本非空（空 special token 会使 encode panic，C1）
    /// - V7 每条 merge 的产物字节 == `vocab[p0] + vocab[p1]`（R4-6，否则 round-trip 被破坏）
    pub fn validate(&self) -> Result<(), BbpeError> {
        // ---- V1：基础字节完整性 + 非负 id（M1）----
        let mut missing: Vec<i32> = (0..256).filter(|id| !self.vocab.contains_key(id)).collect();
        if !missing.is_empty() {
            missing.truncate(8);
            return Err(BbpeError::ModelValidation(format!(
                "V1 违反：vocab 缺少基础字节 {missing:?}（字节级 BPE 必须含 0-255 全部字节）"
            )));
        }
        // R02（2026-11-20 评审）：只校验"ID 存在"不够 —— 编码把原始字节直接当
        // 基础 id（`vocab[97]` 未必被读取），解码却取模型里的字节。二者不一致时，
        // 一份"格式合法、0-255 齐全"的损坏模型能通过严格加载，但编码 `a` 得到
        // id 97、解码 97 却输出 `b` ⟹ round-trip 静默被破坏。
        // 故基础 id 0–255 的字节必须**严格等于**只含该字节的单字节数组。
        for id in 0..256i32 {
            if let Some(bytes) = self.vocab.get(&id) {
                if bytes.as_slice() != [id as u8] {
                    return Err(BbpeError::ModelValidation(format!(
                        "V1 违反：基础字节 {id} 在 vocab 中的字节为 {bytes:?}，必须恰好是 [{id}]\
                         （编码直接把原始字节当作基础 id，解码却取模型中的字节 ⟹ 不一致会破坏 round-trip）"
                    )));
                }
            }
        }
        // M1：负 id 在 `id as usize` 后会变成巨值下标导致 panic。加载路径已在解析期
        // 拒绝，此处是第二道防线 —— 覆盖程序内构造/修改后的 state（如手工 insert）。
        if let Some(&neg) = self.vocab.keys().find(|&&id| id < 0) {
            return Err(BbpeError::ModelValidation(format!(
                "V1 违反：vocab 含负 id {neg}（id 必须 ≥ 0，否则 `id as usize` 会越界 panic）"
            )));
        }
        if let Some((&(p0, p1), _)) = self.merges.iter().find(|((a, b), _)| *a < 0 || *b < 0) {
            return Err(BbpeError::ModelValidation(format!(
                "V1 违反：merge 的 key ({p0},{p1}) 含负 id（id 必须 ≥ 0）"
            )));
        }

        // ---- V2：词表闭合性与按训练顺序的前向闭包 ----
        let special_ids: HashSet<i32> = self.special_tokens.values().copied().collect();
        for (&(p0, p1), &new_id) in &self.merges {
            if p0 >= new_id
                || p1 >= new_id
                || special_ids.contains(&p0)
                || special_ids.contains(&p1)
            {
                return Err(BbpeError::ModelValidation(format!(
                    "V2 违反：merge ({p0},{p1})->{new_id} 输入必须先于输出且不能引用 special"
                )));
            }
            for id in [p0, p1, new_id] {
                if !self.vocab.contains_key(&id) {
                    return Err(BbpeError::ModelValidation(format!(
                        "V2 违反：merge ({p0},{p1})->{new_id} 引用的 id {id} 不在 vocab 中（词表不闭合）"
                    )));
                }
            }
        }

        // ---- V3：new_id 连续性（同时覆盖"重复 new_id"：重复必导致某位不等于期望值）----
        let mut new_ids: Vec<i32> = self.merges.values().copied().collect();
        new_ids.sort_unstable();
        for (i, &nid) in new_ids.iter().enumerate() {
            let expected = 256 + i as i32;
            if nid != expected {
                return Err(BbpeError::ModelValidation(format!(
                    "V3 违反：merges 的 new_id 集合不是连续区间 {{256, …, {}}}（第 {} 个为 {nid}，期望 {expected}）",
                    256 + new_ids.len() as i32 - 1,
                    i
                )));
            }
        }

        // ---- V4：pattern 可编译且非空 ----
        PreTokenizer::new(&self.pre_tokenizer_pattern).map_err(|e| match e {
            BbpeError::InvalidRuntimeConfig(message) => BbpeError::ModelValidation(format!(
                "V4 违反：{message}；空正则无法覆盖非空文本。请用 `bbpe inspect --migrate IN OUT --pattern REGEX` 指定训练时使用的非空正则。"
            )),
            _ => BbpeError::ModelValidation(format!("V4 违反：pre_tokenizer_pattern 无法编译: {e}")),
        })?;

        // ---- V7：merge 产物字节 == 两个输入 token 字节之和（R4-6）----
        // V1/V2 只检查 id 存在与引用闭合，**不检查字节**。于是 `merges` 含
        // `"97,98": 256` 而 `vocab["256"]` 错写为 `[120]` 时，validate 全部
        // 通过，但 `"ab"` 编码为 256 后解码成 `"x"`（round-trip 被破坏且
        // inspect --validate-only 看不出任何问题）。训练器按
        // `vocab[new_id] == vocab[p0] + vocab[p1]` 构造（trainer.rs），
        // 故合法模型必须满足该恒等；截断（truncate_to_k）只做保留，同样满足。
        for (&(p0, p1), &new_id) in &self.merges {
            let mut expect: Vec<u8> = Vec::new();
            for id in [p0, p1] {
                // V2 已保证存在；此处再兜底一次，避免直接索引 panic
                match self.vocab.get(&id) {
                    Some(b) => expect.extend_from_slice(b),
                    None => continue,
                }
            }
            match self.vocab.get(&new_id) {
                Some(actual) if *actual == expect => {}
                _ => {
                    return Err(BbpeError::ModelValidation(format!(
                        "V7 违反：merge ({p0},{p1})->{new_id} 的产物字节与输入 token 字节之和不一致（\
                         期望 {:?}，实际 {:?}）—— 编码/解码 round-trip 会被破坏",
                        expect,
                        self.vocab.get(&new_id)
                    )));
                }
            }
        }

        // ---- V5：special tokens 与 vocab / merges 三方一致（Q7 落地）----
        let max_new_id = new_ids.last().copied().unwrap_or(255);
        let mut seen: HashMap<i32, &String> = HashMap::with_capacity(self.special_tokens.len());
        for (text, &id) in &self.special_tokens {
            if id <= max_new_id {
                return Err(BbpeError::ModelValidation(format!(
                    "V5 违反：special token {text:?} 的 id {id} 不大于最大 merge new_id {max_new_id}（应在尾部）"
                )));
            }
            if let Some(prev) = seen.insert(id, text) {
                return Err(BbpeError::ModelValidation(format!(
                    "V5 违反：special token {prev:?} 与 {text:?} 的 id 均为 {id}（id 必须互不重复）"
                )));
            }
            match self.vocab.get(&id) {
                Some(bytes) if bytes == text.as_bytes() => {}
                Some(bytes) => {
                    return Err(BbpeError::ModelValidation(format!(
                        "V5 违反：special token {text:?} 的 id {id} 在 vocab 中的字节为 {bytes:?}，与其文本字节不一致"
                    )));
                }
                None => {
                    return Err(BbpeError::ModelValidation(format!(
                        "V5 违反：special token {text:?} 的 id {id} 不在 vocab 中"
                    )));
                }
            }
        }

        // ---- V6：special token 文本非空（C1，2026-10-12 评审）----
        // 加载路径已在解析期拒绝空串；此处覆盖程序内构造/修改后的 state
        // （如手工 insert），使"契约放行、运行即崩"的形态在 validate 层闭合。
        if let Some((text, _)) = self.special_tokens.iter().find(|(t, _)| t.is_empty()) {
            return Err(BbpeError::ModelValidation(format!(
                "V6 违反：special token 为空字符串（id {}）—— 空 pattern 在每个字节位匹配，\
                 encode / encode_parallel 的 `&text[start..end]` 会在非字符边界 panic",
                self.special_tokens[text]
            )));
        }

        Ok(())
    }

    pub fn save(&self, filepath: &str) -> Result<(), BbpeError> {
        self.save_with_options(filepath, SaveOptions::default())
    }

    /// 按保存选项写出模型（§7.6）。
    ///
    /// 一律写出 `format = "bbpe-rs-model"` 与 `format_version = 1`（ADR-2）；
    /// `no_meta = true` 时省略整个 `meta` 块，使同配置重训的模型可逐字节比对。
    pub fn save_with_options(&self, filepath: &str, opts: SaveOptions) -> Result<(), BbpeError> {
        self.save_with_commit_check(filepath, opts, || Ok(()))
    }

    pub(crate) fn save_cancel(
        &self,
        filepath: &str,
        cancel: CancelCheck<'_>,
    ) -> Result<(), BbpeError> {
        self.save_with_commit_check(filepath, SaveOptions::default(), || {
            if let Some(token) = cancel.filter(|token| token.is_cancelled()) {
                return Err(BbpeError::SaveCancelled(token.reason()));
            }
            Ok(())
        })
    }

    fn save_with_commit_check(
        &self,
        filepath: &str,
        opts: SaveOptions,
        mut check: impl FnMut() -> Result<(), BbpeError>,
    ) -> Result<(), BbpeError> {
        check()?;
        check_nonempty_pattern(&self.pre_tokenizer_pattern)
            .map_err(|e| BbpeError::ModelValidation(format!("V4 违反：{e}，拒绝保存")))?;
        // M3：容器用 BTreeMap —— 写出顺序按 key 字典序固定，跨进程/跨运行稳定。
        // 这是 `SaveOptions::no_meta`（"同配置重训可逐字节比对"）得以成立的前提。
        let mut str_vocab = BTreeMap::new();
        for (&id, bytes) in &self.vocab {
            str_vocab.insert(id.to_string(), bytes.clone());
        }

        let mut str_merges = BTreeMap::new();
        for (&(p0, p1), &new_id) in &self.merges {
            str_merges.insert(format!("{},{}", p0, p1), new_id);
        }

        let data = ExtendedTokenizerModel {
            format: Some(MODEL_FORMAT.to_string()),
            format_version: Some(FORMAT_VERSION),
            vocab: str_vocab,
            merges: str_merges,
            added_tokens: if self.special_tokens.is_empty() {
                None
            } else {
                Some(
                    self.special_tokens
                        .iter()
                        .map(|(k, &v)| (k.clone(), v))
                        .collect(),
                )
            },
            pre_tokenizer_pattern: Some(self.pre_tokenizer_pattern.clone()),
            max_chunk_bytes: Some(self.max_chunk_bytes),
            meta: if opts.no_meta {
                None
            } else {
                Some(fill_volatile_meta(self.meta.clone().unwrap_or_default()))
            },
        };

        // R4-9：原子保存。原实现直接 `File::create` **截断**旧模型后流式写出：
        // 序列化中途失败会留下被截断的旧模型（原模型已毁、新模型不完整），
        // 且 `BufWriter` drop 时的 flush 错误**无法上报** ⟹ `save()` 可能对
        // 一个没写完的模型返回 `Ok(())`。改为：同目录临时文件 → flush →
        // sync_all → rename（POSIX rename 原子替换），任何一步失败都保留旧模型。
        //
        // R01（2026-11-20 评审）：暂存文件名必须是**每次调用独占**的。
        // 原实现用 `{filepath}.tmp-{pid}`：同进程两个线程向同一目标保存时共用
        // 同一个暂存路径，`File::create` 会截断对方正在写的 inode，rename 之后
        // 另一个 writer 仍在改已发布的文件 ⟹ 混合/不完整 JSON；清理路径还可能
        // 删掉对方的暂存文件。现在改为同目录下 `.{name}.part.{pid}.{seq}.{nanos}`
        // 并以 `create_new(true)` 独占创建：既保证并发隔离，也避免跟随攻击者
        // 预置的同名符号链接（`File::create` 会跟随符号链接并截断目标）。
        let (mut file, tmp) = create_staging_file(filepath)?;
        let write_result = (|| -> Result<(), BbpeError> {
            {
                let mut writer = BufWriter::new(&mut file);
                serde_json::to_writer_pretty(&mut writer, &data)?;
                // flush 必须显式：drop 的 flush 错误会被静默吞掉
                writer.flush()?;
                // 把内核缓冲区落盘，避免"进程退出即丢数据"（掉电 / 容器迁移场景）
                writer.get_ref().sync_all()?;
            }
            drop(file);
            check()?;
            Ok(())
        })();
        if let Err(e) = write_result {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        if let Err(e) = std::fs::rename(&tmp, filepath) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        Ok(())
    }

    /// 取（或创建）`meta` 的可变引用，供调用方记录出身信息（G1 可追溯）。
    pub fn meta_mut(&mut self) -> &mut ModelMeta {
        self.meta.get_or_insert_with(ModelMeta::default)
    }
}

/// 补齐易变字段（`created_at` / `bbpe_rs_version` / `git_commit`），已存在则不覆盖。
fn fill_volatile_meta(mut meta: ModelMeta) -> ModelMeta {
    if meta.created_at.is_none() {
        meta.created_at = Some(rfc3339_now_utc());
    }
    if meta.bbpe_rs_version.is_none() {
        meta.bbpe_rs_version = Some(env!("CARGO_PKG_VERSION").to_string());
    }
    if meta.git_commit.is_none() {
        meta.git_commit = Some(git_commit().to_string());
    }
    meta
}

/// 当前 UTC 时间的 RFC3339 表示（秒精度）。为免引入 chrono 依赖，手写 civil-from-days。
fn rfc3339_now_utc() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (y, m, d) = civil_from_days((secs / 86_400) as i64);
    let sod = secs % 86_400;
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y,
        m,
        d,
        sod / 3600,
        (sod % 3600) / 60,
        sod % 60
    )
}

/// Howard Hinnant 的 civil_from_days：days since 1970-01-01 → (year, month, day)
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `bpe_merge_core` 的 `track` 参数类型：`(token 字符串表, 偏移表)`。
/// 抽出别名以避免 `clippy::type_complexity`，并让签名自解释。
type Track<'a> = (&'a mut Vec<String>, &'a mut Vec<(usize, usize)>);

pub struct BBPETokenizer {
    pre_tokenizer: PreTokenizer,
    state: BpeState,

    /// 覆盖**全部** special token 的匹配器（`allow_all_special` / `allowed_special={"all"}` 时用）。
    special_matcher: Arc<AhoCorasick>,

    /// R06（2026-11-20 评审）：按**当前允许集合**构建的匹配器，单槽缓存。
    ///
    /// 原实现只建一个"全部 special"的匹配器，先做 leftmost-longest 再过滤白名单：
    /// 禁用的长 special 会抢占匹配区间，使同一位置上前缀更短、但**被允许**的
    /// special 永远匹配不到（`ab` 允许、`abc` 禁用时，输入 `abc` 编不出 `ab`）。
    /// 现在只让允许集合参与 leftmost-longest 选择；缓存键是排序后的集合，
    /// 典型场景（同一请求内反复编码同一白名单）只构建一次。
    allowed_matcher: Mutex<Option<(Vec<String>, Arc<AhoCorasick>)>>,

    // ---------- P1: O(1) 高速寻址预计算缓存表 ----------
    // C3（2026-10-12 评审）：`vocab_bytes` 字段已删除 —— 全仓 grep 确认除构造代码外
    // 零读取者，对 32k–128k 词表是一份全量内存拷贝的纯浪费（与 A8"零调用者即删"同口径）。
    pub vocab_strings: Vec<String>,
    pub fsm_props_array: Vec<FSMProperties>, // 替代原来的 HashMap

    // ---------- 新增：FSM 预计算缓存表 ----------
    pub valid_for_pending_0: Vec<i32>,
    pub valid_for_pending_1: Vec<i32>,
    pub valid_for_pending_2: Vec<i32>,
    pub valid_for_pending_3: Vec<i32>,

    // ---------- 新增：O(1) 特殊字符 ID 查询集 ----------
    pub special_token_ids: HashSet<i32>,

    /// 本实例的唯一标识，用于隔离线程局部 chunk 缓存（防止同线程多模型串味）。
    memo_owner: u64,
}

static NEXT_TOKENIZER_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[inline]
fn next_tokenizer_id() -> u64 {
    NEXT_TOKENIZER_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

// m1：原先是 `unsafe impl Send for BBPETokenizer {}` + `unsafe impl Sync`。
// 该类型的所有字段（PreTokenizer / AhoCorasick / Vec / HashMap / HashSet）本就
// 自动满足 Send + Sync，unsafe impl 纯属冗余；更糟的是它会**掩盖**未来新增的
// 非 Sync 字段（如 Rc / RefCell），把一个编译期错误悄悄变成数据竞争 UB。
// 改用编译期静态断言表达同一意图：既不引入 unsafe，又在字段退化时立即编译失败。
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<BBPETokenizer>();
};
// 对外部暴露时，推荐的最佳实践是包装进 Arc
pub type ArcTokenizer = std::sync::Arc<BBPETokenizer>;

impl BBPETokenizer {
    /// 只读模型状态。修改请克隆后使用 [`Self::replace_state`]。
    pub fn state(&self) -> &BpeState {
        &self.state
    }

    /// 实际词表条目数，包含 special token，不包含未分配的 ID。
    /// 若按原 ID 分配 embedding 行数，请使用 [`Self::id_span`]。
    pub fn vocab_size(&self) -> usize {
        self.state.vocab_size()
    }

    /// 普通词表规模（256 个基础字节 + 实际合并数），不计 special token。
    pub fn ordinary_vocab_size(&self) -> usize {
        self.state.ordinary_vocab_size()
    }

    /// 已注册的 special token 数。
    pub fn special_token_count(&self) -> usize {
        self.state.special_token_count()
    }

    /// 当前模型实际保留的合并规则数。
    pub fn actual_merges(&self) -> usize {
        self.state.actual_merges()
    }

    /// 按原 token ID 索引所需的最小行数（最大 ID + 1，无 ID 时为 0）。
    /// 早停和截断后 special token 的 ID 不变，跨度可能大于 [`Self::vocab_size`]。
    pub fn id_span(&self) -> usize {
        self.state.id_span()
    }

    /// 原始训练目标（含 special token）；缺少 `meta.train` 时为 `None`。
    pub fn target_vocab_size(&self) -> Option<usize> {
        self.state.target_vocab_size()
    }

    /// 校验并完整重建派生缓存，失败时保留当前模型不变。
    pub fn replace_state(&mut self, state: BpeState) -> Result<(), BbpeError> {
        state.validate()?;
        let replacement = Self::from_state(state)?;
        *self = replacement;
        Ok(())
    }

    /// 从磁盘加载模型（严格模式：缺 `pre_tokenizer_pattern` 报错，并执行 V1–V7 校验）。
    /// 需要加载 v0 旧模型时用 [`Self::load_with_options`]。
    pub fn load(filepath: &str) -> Result<Self, BbpeError> {
        Self::load_with_options(filepath, LoadOptions::default())
    }

    /// 按加载选项加载模型（模型契约 v1 §7.4）。见 [`BpeState::load_with_options`]。
    pub fn load_with_options(filepath: &str, opts: LoadOptions) -> Result<Self, BbpeError> {
        Self::from_state(BpeState::load_with_options(filepath, opts)?)
    }

    /// 由**内存中的 state** 构建可用分词器（重建 Aho-Corasick 匹配器、FSM 属性表、
    /// 四张合法接续表与预分词器）。
    ///
    /// 为什么单独抽出来：除"从磁盘加载"外，"模型编辑后重建"（[`Self::cut_to_merges`]、
    /// [`Self::with_pattern`]，以及绑定层的同名能力）也需要同一套缓存重建流程。
    /// 若各写一份，两边的 FSM/接续表算法迟早漂移 —— 而这类缓存一旦不同步，
    /// 表现是"编码结果随机不对"，极难定位。
    ///
    /// 入参 state 的自洽性由调用方保证；本方法不会代替 [`BpeState::validate`] 执行
    /// V1–V7 全量校验。需要替换已有分词器状态并验证，请用 [`Self::replace_state`]。
    pub fn from_state(mut state: BpeState) -> Result<Self, BbpeError> {
        // R03（2026-11-20 评审）：`merges_fast` 是 `merges` 的派生索引，编码热路径
        // **只**查它。训练器在内存里累积 `merges` 时不会维护该索引（它由 load /
        // truncate_to_k 负责重建），于是
        // `BBPETokenizer::from_state(trainer.state.clone())` 会静默忽略刚训好的
        // merges，而"保存再加载"却正常 —— 同一份合法 state 两条路径结果不一致。
        // 派生索引的重建收敛到本方法：任何"由 state 构造分词器"的路径都不会漏。
        state.rebuild_merges_fast();

        for (text, &id) in &state.special_tokens {
            if text.is_empty() {
                return Err(BbpeError::InvalidModelFormat(
                    "special token 文本不能为空".to_string(),
                ));
            }
            if id < 0 || !state.vocab.contains_key(&id) {
                return Err(BbpeError::InvalidModelFormat(format!(
                    "special token {text:?} 的 id {id} 不在 vocab 中或为负数"
                )));
            }
            if state.vocab.get(&id).map(Vec::as_slice) != Some(text.as_bytes()) {
                return Err(BbpeError::InvalidModelFormat(format!(
                    "special token {text:?} 的 id {id} 与 vocab 字节不一致"
                )));
            }
        }

        let patterns: Vec<&String> = state.special_tokens.keys().collect();
        let special_matcher = Arc::new(
            AhoCorasickBuilder::new()
                .match_kind(MatchKind::LeftmostLongest)
                .build(&patterns)
                .map_err(|e| BbpeError::AhoCorasickError(e.to_string()))?,
        );

        // M1 兜底：validate=false 时负 id 不会被 validate() 拦下，而下面的
        // `id as usize` 会把 -1 变成 usize::MAX 量级下标 ⟹ 直接 panic。
        // 此处显式拒绝，保证任何加载路径都不会 panic。
        if let Some(&neg) = state.vocab.keys().find(|&&id| id < 0) {
            return Err(BbpeError::InvalidModelFormat(format!(
                "vocab 含负 id {neg}（id 必须 ≥ 0）"
            )));
        }
        if let Some((text, &id)) = state.special_tokens.iter().find(|(_, id)| **id < 0) {
            return Err(BbpeError::InvalidModelFormat(format!(
                "special token {text:?} 的 id {id} 为负（id 必须 ≥ 0）"
            )));
        }

        // R4-5：稀疏大 id 预算（覆盖程序内构造/修改后的 state：load 路径已在
        // BpeState::load_with_options 拒绝过一次，这里是第二道防线）
        reject_sparse_ids(&state.vocab)?;

        // 【新增】：探测最大的 ID，以分配安全大小的数组 (空间换时间)
        // 上一步已保证所有 id ≥ 0 且跨度在预算内 ⟹ `max_id + 1` 不会溢出。
        let max_id = state.vocab.keys().copied().max().unwrap_or(0);
        let array_size = (max_id + 1) as usize;

        let mut fsm_props_array = vec![
            FSMProperties {
                provides: 0,
                hangs: 0
            };
            array_size
        ];
        let mut vocab_strings = vec![String::new(); array_size];

        // info!("成功加载分词器，词表大小: {}, 特殊字符数量: {}", vocab.len(), special_tokens.len());
        let mut v0 = Vec::new();
        let mut v1 = Vec::new();
        let mut v2 = Vec::new();
        let mut v3 = Vec::new();

        // 1. 遍历基础词表，计算 UTF-8 状态
        for (&id, bytes) in &state.vocab {
            let idx = id as usize;

            // 【预计算并存入 O(1) 数组】
            vocab_strings[idx] = String::from_utf8_lossy(bytes).into_owned();

            let len = bytes.len();
            if len == 0 {
                v0.push(id);
                continue;
            }

            // R4-17：FSM 计算收敛到 `fsm_props_of` 唯一实现（前导字节区间
            // 已排除 C0/C1 overlong 与 F5–F7 超范围，保证"合法"即严格 UTF-8）
            let FSMProperties { provides, hangs } = fsm_props_of(bytes);

            // 【写入新数组】
            fsm_props_array[idx] = FSMProperties { provides, hangs };

            // 预分配到高速查询数组中
            if is_valid_for_pending(provides, len, 0) {
                v0.push(id);
            }
            if is_valid_for_pending(provides, len, 1) {
                v1.push(id);
            }
            if is_valid_for_pending(provides, len, 2) {
                v2.push(id);
            }
            if is_valid_for_pending(provides, len, 3) {
                v3.push(id);
            }
        }

        // 2. 将所有的 Special Tokens 强制加入状态为 0 的合法数组
        // 因为特殊字符 (如 <|im_start|>) 是标准的 ASCII/UTF-8 字符串，既不悬空，也不提供补齐
        for &id in state.special_tokens.values() {
            fsm_props_array[id as usize] = FSMProperties {
                provides: 0,
                hangs: 0,
            };
            v0.push(id);
        }

        // 整理内存，供以后极速借用
        v0.shrink_to_fit();
        v1.shrink_to_fit();
        v2.shrink_to_fit();
        v3.shrink_to_fit();

        info!(
            "FSM 状态机预计算完成。V0:{}, V1:{}, V2:{}, V3:{}",
            v0.len(),
            v1.len(),
            v2.len(),
            v3.len()
        );

        let pre_tokenizer = PreTokenizer::with_max_chunk_bytes(
            &state.pre_tokenizer_pattern,
            state.max_chunk_bytes,
        )?;

        // 【新增】：提取特殊字符的 ID 到 HashSet
        let mut special_token_ids = HashSet::with_capacity(state.special_tokens.len());
        for &id in state.special_tokens.values() {
            special_token_ids.insert(id);
        }

        Ok(Self {
            pre_tokenizer,
            state,
            special_matcher,
            vocab_strings,   // 注入
            fsm_props_array, // 注入
            valid_for_pending_0: v0,
            valid_for_pending_1: v1,
            valid_for_pending_2: v2,
            valid_for_pending_3: v3,
            special_token_ids,
            allowed_matcher: Mutex::new(None),
            memo_owner: next_tokenizer_id(),
        })
    }

    /// 返回"按 merges 数 `k` 截断"的**新**分词器，`self` 不变（等价于 CLI `cut`）。
    ///
    /// 合并数钳制及元数据更新见 [`BpeState::truncate_to_k`]。
    ///
    /// 之所以返回新实例而非原地修改：模型缓存表（FSM / 接续表 / Aho-Corasick）
    /// 必须与 vocab 同步重建，而 `&mut self` 在共享（`Arc`）场景下不可用。
    pub fn cut_to_merges(&self, k: usize) -> Result<Self, BbpeError> {
        let mut state = self.state.clone();
        state.truncate_to_k(k);
        Self::from_state(state)
    }

    /// 返回"改写预分词 pattern"的**新**分词器，`self` 不变。
    ///
    /// 用途：v0 旧模型迁移（`inspect --migrate --pattern`）与"训练时 pattern
    /// 选错、想在不重训的情况下修正切分口径"的场景。pattern 必须非空且可编译；
    /// 对实际文本的覆盖由编码/训练路径上的 `*_checked` 在运行时检查。
    pub fn with_pattern(&self, pattern: &str) -> Result<Self, BbpeError> {
        check_nonempty_pattern(pattern)?;
        let mut state = self.state.clone();
        state.pre_tokenizer_pattern = pattern.to_string();
        Self::from_state(state)
    }

    pub fn save(&self, filepath: &str) -> Result<(), BbpeError> {
        self.state.save(filepath)
    }

    /// 按保存选项写出模型，见 [`BpeState::save_with_options`]。
    pub fn save_with_options(&self, filepath: &str, opts: SaveOptions) -> Result<(), BbpeError> {
        self.state.save_with_options(filepath, opts)
    }

    /// 选出本次编码应使用的 special 匹配器（R06）。
    ///
    /// 返回 `None` 表示"本次不放行任何 special"—— 此时文本整体按普通片段编码，
    /// 等价于"匹配后再整体切碎"，但省掉一次全量匹配。
    ///
    /// 语义要点：leftmost-longest **只在允许集合内**做选择。原实现先在全量
    /// special 上做 leftmost-longest、再过滤白名单，导致禁用的长 token 抢占区间，
    /// 允许的短 token 永远匹配不到。
    fn matcher_for(
        &self,
        allowed_special: &HashSet<&str>,
        is_all_allowed: bool,
    ) -> Result<Option<Arc<AhoCorasick>>, BbpeError> {
        if crate::bench_variant::i1_matcher_legacy() {
            // A（旧逻辑）：无早退，总是遍历模型侧全部 key。
            if is_all_allowed {
                return Ok(Some(self.special_matcher.clone()));
            }
            let mut effective: Vec<String> = self
                .state
                .special_tokens
                .keys()
                .filter(|k| allowed_special.contains(k.as_str()))
                .cloned()
                .collect();
            if effective.is_empty() {
                return Ok(None);
            }
            effective.sort_unstable();
            return self.build_or_cached_matcher(effective);
        }
        // I1：模型没有任何 special 时，无论白名单如何都不可能匹配 —— 直接返回
        // None，省掉 Arc 克隆与后续整段 AhoCorasick 扫描。
        if self.state.special_tokens.is_empty() {
            return Ok(None);
        }
        if is_all_allowed {
            return Ok(Some(self.special_matcher.clone()));
        }
        // I1：空白名单早退。此前即使 `allowed_special` 为空，也会遍历全部 special
        // 的 key 做 `contains`（必然全 false）再 collect 成空 Vec；现在 O(1) 退出。
        if allowed_special.is_empty() {
            return Ok(None);
        }
        // 未知名称（模型里没有的 special）本来就不可能匹配，直接丢弃。
        // I1：遍历**较小**的集合求交集；遍历模型侧时不克隆 key，只在确有命中后
        // 才复制字符串。大多数模型 special 个数远小于调用方白名单里的未知名称数，
        // 反之亦然 —— 两侧都取最小。
        let mut effective: Vec<String> = if self.state.special_tokens.len() <= allowed_special.len()
        {
            self.state
                .special_tokens
                .keys()
                .filter(|k| allowed_special.contains(k.as_str()))
                .cloned()
                .collect()
        } else {
            allowed_special
                .iter()
                .filter(|k| self.state.special_tokens.contains_key(**k))
                .map(|k| (*k).to_string())
                .collect()
        };
        if effective.is_empty() {
            return Ok(None);
        }
        effective.sort_unstable();
        self.build_or_cached_matcher(effective)
    }

    /// 查缓存或构建白名单 matcher（新旧 `matcher_for` 共用，确保 A/B 只差交集逻辑）。
    fn build_or_cached_matcher(
        &self,
        effective: Vec<String>,
    ) -> Result<Option<Arc<AhoCorasick>>, BbpeError> {
        {
            let cache = self
                .allowed_matcher
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some((key, matcher)) = cache.as_ref() {
                if *key == effective {
                    return Ok(Some(matcher.clone()));
                }
            }
        }

        let patterns: Vec<&str> = effective.iter().map(String::as_str).collect();
        let matcher = Arc::new(
            AhoCorasickBuilder::new()
                .match_kind(MatchKind::LeftmostLongest)
                .build(&patterns)
                .map_err(|e| BbpeError::AhoCorasickError(e.to_string()))?,
        );
        let mut cache = self
            .allowed_matcher
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *cache = Some((effective, matcher.clone()));
        Ok(Some(matcher))
    }

    // ---------- 新增：带防注入与偏移量追踪的安全外壳 ----------
    //
    // R4-4：`encode` 的历史签名不返回 `Result`，预分词失败（自定义 pattern
    // 未覆盖全部文本）只能 `eprintln!` 后返回**不完整**编码 —— Python 绑定
    // 于是拿到部分 token，`decode(encode(text)) != text`，stderr 告警不能
    // 替代机器可处理错误。现在切分逻辑收敛到 `encode_with_mode` 一份：
    //   - `strict = false`（本方法）：保持历史行为，大声报警 + 尽力返回；
    //   - `strict = true`（[`Self::encode_checked`]）：返回 `Err`，
    //     供训练/评估/绑定层把"整行未被完整切分"变成显式失败。
    /// 兼容用的尽力编码；出错时可能返回不完整结果。
    /// 新代码请用 [`Self::encode_checked`] 检测失败。
    pub fn encode(
        &self,
        text: &str,
        allowed_special: &HashSet<&str>,
        allow_all_special: bool,
    ) -> Encoding {
        // strict = false ⟹ 内部不会返回 Err（错误已就地报警）
        self.encode_with_mode(text, allowed_special, allow_all_special, false, None)
            .unwrap_or_else(|_| Encoding {
                ids: Vec::new(),
                tokens: Vec::new(),
                offsets: Vec::new(),
            })
    }

    /// `encode` 的**严格版**：预分词失败（正则运行期错误 / 未覆盖间隙）时
    /// 返回 [`BbpeError::PreTokenize`]，而不是返回不完整编码。
    ///
    /// 语义：`Err` 时**没有**可信的部分结果可依赖（已回调的 chunk 虽有效，
    /// 但"本次切分不完整"，调用方应丢弃本轮结果）。需要完整语料语义的调用方
    /// （训练、质量评估、Python 绑定）必须用本方法。
    pub fn encode_checked(
        &self,
        text: &str,
        allowed_special: &HashSet<&str>,
        allow_all_special: bool,
    ) -> Result<Encoding, BbpeError> {
        self.encode_with_mode(text, allowed_special, allow_all_special, true, None)
    }

    /// [`Self::encode_checked`] 的可取消版本（取消返回
    /// [`BbpeError::InferenceCancelled`]，不返回部分结果）。
    pub fn encode_checked_cancel(
        &self,
        text: &str,
        allowed_special: &HashSet<&str>,
        allow_all_special: bool,
        cancel: CancelCheck<'_>,
    ) -> Result<Encoding, BbpeError> {
        self.encode_with_mode(text, allowed_special, allow_all_special, true, cancel)
    }

    /// encode 的唯一实现（`strict` 决定预分词错误的处理方式，见 [`Self::encode`]）。
    fn encode_with_mode(
        &self,
        text: &str,
        allowed_special: &HashSet<&str>,
        allow_all_special: bool,
        strict: bool,
        cancel: CancelCheck<'_>,
    ) -> Result<Encoding, BbpeError> {
        crate::inference_runtime::check_process().map_err(BbpeError::CapacityExceeded)?;
        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }
        let mut final_ids = Vec::new();
        let mut final_tokens = Vec::new();
        let mut final_offsets = Vec::new();

        let mut last_end = 0;
        // C4：tiktoken 式约定 —— `allowed_special` 中任一项为 "all" 即放行全部
        // （与 Python 绑定 `resolve_allowed_special` 对齐）。不实现的后果是静默
        // 语义分歧：从 Python 迁接到 Rust 的用户沿用 `{"all"}` 写法会得到一个
        // 空放行集合（所有 special 被切碎）且无任何报错。
        let is_all_allowed = allow_all_special || allowed_special.contains("all");

        // 1. O(N) 极速扫描文本中的所有可能是特殊字符的部分
        // R06：匹配器**只**包含当前允许的 special（`None` = 一个都不放行），
        // 因此 leftmost-longest 不会再被禁用的长 token 抢占匹配区间。
        let matcher = self.matcher_for(allowed_special, is_all_allowed)?;
        if let Some(matcher) = matcher.as_ref() {
            for mat in matcher.find_iter(text) {
                // 特殊字符扫描同样可能很长（大量 special 命中），这里也给取消点。
                if cancelled(cancel) {
                    return Err(cancel_error(cancel));
                }
                let start = mat.start();
                let end = mat.end();
                // C1 双保险：空 pattern 匹配（start == end）直接跳过。正常加载路径
                // 已在解析期 + V6 双重拒绝空 special token，此处防御未来其他空
                // pattern 来源，保证 encode 永不因非字符边界切片而 panic。
                if start == end {
                    continue;
                }
                let match_str = &text[start..end];

                // 2. 将特殊字符左侧的“普通文本”送入你的核心 BPE 引擎
                if start > last_end {
                    self.encode_normal_chunk_mode(
                        &text[last_end..start],
                        last_end,
                        &mut final_ids,
                        &mut final_tokens,
                        &mut final_offsets,
                        strict,
                        cancel,
                    )?;
                }

                // 3. 【核心防线】如果这个特殊字符在白名单里，直接整体切词！
                if is_all_allowed || allowed_special.contains(match_str) {
                    let special_id = self.state.special_tokens[match_str];
                    final_ids.push(special_id);
                    final_tokens.push(match_str.to_string());
                    final_offsets.push((start, end));
                } else {
                    // 防御性兜底：匹配器已按白名单构建，正常不会走到这里。
                    // 若将来匹配器与白名单脱节，仍然把该片段当普通文本切碎，
                    // 绝不把未放行的 special 直接注入最终序列（防注入底线）。
                    self.encode_normal_chunk_mode(
                        match_str,
                        start,
                        &mut final_ids,
                        &mut final_tokens,
                        &mut final_offsets,
                        strict,
                        cancel,
                    )?;
                }
                last_end = end;
            }
        }

        // 4. 处理末尾剩余的普通文本
        if last_end < text.len() {
            self.encode_normal_chunk_mode(
                &text[last_end..],
                last_end,
                &mut final_ids,
                &mut final_tokens,
                &mut final_offsets,
                strict,
                cancel,
            )?;
        }

        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }
        Ok(Encoding {
            ids: final_ids,
            tokens: final_tokens,
            offsets: final_offsets,
        })
    }

    /// R4-4：并行路径的任务收集（严格模式记录首个预分词错误，非严格模式大声报警）。
    #[inline(always)]
    fn collect_jobs<'a>(
        &self,
        seg: &'a str,
        base: usize,
        jobs: &mut Vec<ChunkJob<'a>>,
        pretokenize_err: &mut Option<BbpeError>,
        strict: bool,
        cancel: CancelCheck<'_>,
    ) {
        let result =
            self.pre_tokenizer
                .tokenize_with_checked_cancel(seg, cancel, |bytes, local_offset| {
                    jobs.push(ChunkJob::Normal {
                        bytes,
                        offset: base + local_offset,
                    });
                });
        if let Err(e) = result {
            if strict {
                if pretokenize_err.is_none() {
                    *pretokenize_err = Some(e);
                }
            } else {
                crate::pre_tokenizer::report_pretokenize_error(&e);
            }
        }
    }

    // 【参考 Tiktoken 规范】：对于完全不关心 offsets 且拒绝一切特殊字符的快速调用方
    // 提供一个明确表明意图的 encode_ordinary 方法，直接返回 Vec<i32>
    //
    // R4-4 收口（既定语义，勿再“修复”）：本方法是**非严格**快速路径 ——
    // 预分词失败（自定义 pattern 未覆盖全部文本）时大声报警（stderr +
    // tracing::error）后返回**不完整**结果（已切出的 chunk 有效，缺失部分
    // 静默丢弃），签名不返回 Result 是历史 API 约束。需要机器可感知错误的
    // 调用方（Python 绑定、训练/评估）一律用 [`Self::encode_ordinary_checked`]。
    /// 兼容用的尽力编码（仅普通文本 ID）；出错时报警并可能返回部分结果。
    /// 新代码请用 [`Self::encode_ordinary_checked`] 检测失败。
    pub fn encode_ordinary(&self, text: &str) -> Vec<i32> {
        let mut ids: Vec<i32> = Vec::new();
        if let Err(e) = self.encode_ordinary_into(text, &mut ids, None) {
            // R4-4 的既定语义：非严格路径报警后返回**已覆盖的部分**（不是空）
            crate::pre_tokenizer::report_pretokenize_error(&e);
        }
        ids
    }

    /// `encode_ordinary` 的**严格版**（R4-4）：预分词失败返回
    /// [`BbpeError::PreTokenize`]，而不是返回不完整 ids。
    ///
    /// Python 绑定的 `encode_ordinary` 已切换到本方法（与 `encode` 同口径：
    /// 错误映射为异常）；Rust 侧需要“失败可感知”的调用方也应用本方法。
    /// # 为什么不再转调 `encode`
    ///
    /// 原实现是 `self.encode(text, &empty_set, false).ids` —— 走的是完整路径，
    /// **为每个 token 克隆一次字符串并记录字节区间**，最后把 tokens/offsets 整体
    /// 丢弃。10MB 中文实测这部分占掉一半以上时间（2.4M token × String clone）。
    ///
    /// 语义等价性：`allowed_special` 为空时，`encode` 内部对每个 special 命中都走
    /// "按普通文本编码" 的分支（C4 的 all 放行不适用），因此整段扫描 special 与
    /// 直接整段预分词的结果逐 token 相同 —— 已用基线二进制对 10MB/6.8MB/17 行
    /// 边界用例/10 段随机切片做 sha256 差分验证。
    pub fn encode_ordinary_checked(&self, text: &str) -> Result<Vec<i32>, BbpeError> {
        self.encode_ordinary_checked_cancel(text, None)
    }

    /// [`Self::encode_ordinary_checked`] 的可取消版本。
    ///
    /// 取消时返回 [`BbpeError::InferenceCancelled`]，**不返回部分结果**；
    /// `cancel = None` 与旧路径逐字节等价（编译器会消除检查分支）。
    pub fn encode_ordinary_checked_cancel(
        &self,
        text: &str,
        cancel: CancelCheck<'_>,
    ) -> Result<Vec<i32>, BbpeError> {
        let mut ids: Vec<i32> = Vec::new();
        self.encode_ordinary_into(text, &mut ids, cancel)?;
        Ok(ids)
    }

    /// 裸 ID 路径的唯一实现：出错时 `ids` 保留**已覆盖的前缀**（非严格调用方依赖此语义）。
    #[inline]
    fn encode_ordinary_into(
        &self,
        text: &str,
        ids: &mut Vec<i32>,
        cancel: CancelCheck<'_>,
    ) -> Result<(), BbpeError> {
        crate::inference_runtime::check_process().map_err(BbpeError::CapacityExceeded)?;
        let result =
            self.pre_tokenizer
                .tokenize_with_checked_cancel(text, cancel, |chunk, _off| {
                    self.bpe_core_ordinary(chunk, ids, cancel);
                });
        // 取消优先：即使是非严格路径，也不能把“被打断的半截结果”当成功返回。
        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }
        result
    }

    // ---------- 全功能长文本并行护城河 ----------
    pub fn encode_parallel(
        &self,
        text: &str,
        allowed_special: &HashSet<&str>,
        allow_all_special: bool,
        num_threads: Option<usize>,
    ) -> Encoding {
        // R4-4：与 encode 同构 —— 非严格模式大声报警后尽力返回
        self.encode_parallel_with_mode(
            text,
            allowed_special,
            allow_all_special,
            num_threads,
            false,
            None,
        )
        .unwrap_or_else(|_| Encoding {
            ids: Vec::new(),
            tokens: Vec::new(),
            offsets: Vec::new(),
        })
    }

    /// `encode_parallel` 的**严格版**（R4-4）：预分词失败返回 `Err`，
    /// 与 [`Self::encode_checked`] 同语义。
    pub fn encode_parallel_checked(
        &self,
        text: &str,
        allowed_special: &HashSet<&str>,
        allow_all_special: bool,
        num_threads: Option<usize>,
    ) -> Result<Encoding, BbpeError> {
        self.encode_parallel_with_mode(
            text,
            allowed_special,
            allow_all_special,
            num_threads,
            true,
            None,
        )
    }

    /// [`Self::encode_parallel_checked`] 的可取消版本。
    ///
    /// 取消位由调用方共享（主线程设置），每个 Rayon 任务与 chunk 合并循环只读
    /// 标志；取消后不返回部分结果。
    pub fn encode_parallel_checked_cancel(
        &self,
        text: &str,
        allowed_special: &HashSet<&str>,
        allow_all_special: bool,
        num_threads: Option<usize>,
        cancel: CancelCheck<'_>,
    ) -> Result<Encoding, BbpeError> {
        self.encode_parallel_with_mode(
            text,
            allowed_special,
            allow_all_special,
            num_threads,
            true,
            cancel,
        )
    }

    fn encode_parallel_with_mode(
        &self,
        text: &str,
        allowed_special: &HashSet<&str>,
        allow_all_special: bool,
        num_threads: Option<usize>,
        strict: bool,
        cancel: CancelCheck<'_>,
    ) -> Result<Encoding, BbpeError> {
        crate::inference_runtime::check_process().map_err(BbpeError::CapacityExceeded)?;
        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }
        // I1：短请求前移分流。此前先做 special 扫描并把**全部** ChunkJob 物化进
        // Vec，之后才按 5000 字节阈值选择串行 —— 短请求因此白付任务数组与借用
        // 记录的成本。现在在收集任何任务之前直接走串行实现：它按同一
        // `matcher_for` 语义逐段产出 special/normal，输出顺序与原短路径逐字段一致，
        // 且同样"取消优先于预分词错误"。阈值保持 5000 字节不变（方案要求首轮不改）。
        if text.len() < 5000 && !crate::bench_variant::i1_dispatch_legacy() {
            return self.encode_with_mode(text, allowed_special, allow_all_special, strict, cancel);
        }
        let mut jobs = Vec::new();
        // R4-4：严格模式下记住首个预分词错误（收集任务的主线程无 `?` 可用）
        let mut pretokenize_err: Option<BbpeError> = None;
        let mut last_end = 0;
        // C4：与 encode 同口径的 "all" 约定（详见 encode 内注释）
        let is_all_allowed = allow_all_special || allowed_special.contains("all");

        // 1. 极速扫描收集任务 (主线程 O(N) 极低开销)
        // R06：与串行路径共用 `matcher_for`，两条路径的白名单语义不会漂移。
        let matcher = self.matcher_for(allowed_special, is_all_allowed)?;
        if let Some(matcher) = matcher.as_ref() {
            for mat in matcher.find_iter(text) {
                if cancelled(cancel) {
                    return Err(cancel_error(cancel));
                }
                let start = mat.start();
                let end = mat.end();
                // C1 双保险：空 pattern 匹配（start == end）直接跳过，理由同 encode
                if start == end {
                    continue;
                }
                let match_str = &text[start..end];

                if start > last_end {
                    self.collect_jobs(
                        &text[last_end..start],
                        last_end,
                        &mut jobs,
                        &mut pretokenize_err,
                        strict,
                        cancel,
                    );
                }

                if cancelled(cancel) {
                    return Err(cancel_error(cancel));
                }
                if is_all_allowed || allowed_special.contains(match_str) {
                    let id = self.state.special_tokens[match_str];
                    jobs.push(ChunkJob::Special {
                        id,
                        token_str: match_str,
                        offset: (start, end),
                    });
                } else {
                    self.collect_jobs(
                        match_str,
                        start,
                        &mut jobs,
                        &mut pretokenize_err,
                        strict,
                        cancel,
                    );
                }
                last_end = end;
            }
        }

        if last_end < text.len() {
            self.collect_jobs(
                &text[last_end..],
                last_end,
                &mut jobs,
                &mut pretokenize_err,
                strict,
                cancel,
            );
        }

        // 任务收集阶段（正则全量扫描）也可能很长，先取消则不必进入 Rayon。
        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }

        if let Some(e) = pretokenize_err {
            return Err(e);
        }

        // 2. 动态调度阈值：保护短对话的绝对极速，赋予长文本的多核算力
        if text.len() < 5000 {
            let mut enc = Encoding {
                ids: Vec::new(),
                tokens: Vec::new(),
                offsets: Vec::new(),
            };
            for job in jobs {
                if cancelled(cancel) {
                    return Err(cancel_error(cancel));
                }
                match job {
                    ChunkJob::Special {
                        id,
                        token_str,
                        offset,
                    } => {
                        enc.ids.push(id);
                        enc.tokens.push(token_str.to_string());
                        enc.offsets.push(offset);
                    }
                    ChunkJob::Normal { bytes, offset } => {
                        self.bpe_core_full(
                            bytes,
                            offset,
                            &mut enc.ids,
                            &mut enc.tokens,
                            &mut enc.offsets,
                            cancel,
                        );
                    }
                }
            }
            if cancelled(cancel) {
                return Err(cancel_error(cancel));
            }
            Ok(enc)
        } else {
            // 【核心注入】：将 Rayon 的并发逻辑包在一个闭包里
            let execute_parallel = || {
                jobs.par_iter()
                    .try_fold(
                        || Encoding {
                            ids: Vec::new(),
                            tokens: Vec::new(),
                            offsets: Vec::new(),
                        },
                        |mut acc, job| {
                            if cancelled(cancel) {
                                return Err(cancel_error(cancel));
                            }
                            match job {
                                ChunkJob::Special {
                                    id,
                                    token_str,
                                    offset,
                                } => {
                                    acc.ids.push(*id);
                                    acc.tokens.push(token_str.to_string());
                                    acc.offsets.push(*offset);
                                }
                                ChunkJob::Normal { bytes, offset } => {
                                    self.bpe_core_full(
                                        bytes,
                                        *offset,
                                        &mut acc.ids,
                                        &mut acc.tokens,
                                        &mut acc.offsets,
                                        cancel,
                                    );
                                }
                            }
                            if cancelled(cancel) {
                                return Err(cancel_error(cancel));
                            }
                            Ok(acc)
                        },
                    )
                    .try_reduce(
                        || Encoding {
                            ids: Vec::new(),
                            tokens: Vec::new(),
                            offsets: Vec::new(),
                        },
                        |mut a, b| {
                            if cancelled(cancel) {
                                return Err(cancel_error(cancel));
                            }
                            a.ids.extend(b.ids);
                            a.tokens.extend(b.tokens);
                            a.offsets.extend(b.offsets);
                            Ok(a)
                        },
                    )
            };

            // 【资源控制分发】：受限池按容量缓存并受线程总预算约束（pool_cache），
            // 不再每次调用临时建池；预算不足时显式失败，不静默退回全局池。
            let enc = match num_threads {
                Some(n) if n > 0 => crate::pool_cache::with_pool(n, execute_parallel)
                    .map_err(BbpeError::CapacityExceeded)?,
                _ => crate::pool_cache::with_default_pool(execute_parallel)
                    .map_err(BbpeError::CapacityExceeded)?,
            }?;
            // worker 看到取消位后会提前收尾；这里统一裁决，绝不把半截结果当成功。
            if cancelled(cancel) {
                return Err(cancel_error(cancel));
            }
            Ok(enc)
        }
    }

    // ---------- 极致裸 ID 并行引擎 (SFT 训练标签生成神技) ----------
    //
    // R4-4 收口：与 encode_ordinary 同语义 —— **非严格**快速路径，预分词失败
    // 大声报警后返回不完整结果；需要硬失败的调用方用
    // [`Self::encode_ordinary_parallel_checked`]。两者的任务执行逻辑共用
    // `execute_ordinary_jobs`（与 m2 同一种修法：消除复制，而非就地修补）。
    pub fn encode_ordinary_parallel(&self, text: &str, num_threads: Option<usize>) -> Vec<i32> {
        if let Err(e) = crate::inference_runtime::check_process() {
            crate::pre_tokenizer::report_pretokenize_error(&BbpeError::CapacityExceeded(e));
            return Vec::new();
        }
        // 直接绕过所有的特殊字符校验，调用预分词器生成只包含 Normal 字节的任务
        let chunks = self.pre_tokenizer.pre_tokenize(text);
        match self.execute_ordinary_jobs(&chunks, text.len(), num_threads, None) {
            Ok(ids) => ids,
            Err(e) => {
                // 非严格路径没有 Result 可返回：容量/预算错误必须先大声报出，
                // 再退回串行执行（不绕过线程预算）。
                crate::pre_tokenizer::report_pretokenize_error(&e);
                self.execute_ordinary_jobs(&chunks, 0, None, None)
                    .unwrap_or_default()
            }
        }
    }

    /// `encode_ordinary_parallel` 的**严格版**（R4-4）：预分词失败返回 `Err`，
    /// 与 [`Self::encode_ordinary_checked`] 同语义。Python 绑定的
    /// `encode_ordinary_parallel` 已切换到本方法。
    pub fn encode_ordinary_parallel_checked(
        &self,
        text: &str,
        num_threads: Option<usize>,
    ) -> Result<Vec<i32>, BbpeError> {
        self.encode_ordinary_parallel_checked_cancel(text, num_threads, None)
    }

    /// I7(B) 核心：在已进入的池内按实际容量分段，各段并行"预分词 + BPE"，按段序拼接。
    /// 必须在 `pool_cache::with_*` 的闭包内调用，使 `rayon::current_num_threads()`
    /// 反映实际池容量。None 让调用方沿用整串预分词 + 并行 BPE，并保留全局错误位置。
    fn i7_encode_segmented(
        &self,
        text: &str,
        cancel: CancelCheck<'_>,
    ) -> Result<Option<Vec<i32>>, BbpeError> {
        let cap = rayon::current_num_threads();
        if cap <= 1 {
            return Ok(None);
        }
        let target = cap
            .checked_mul(4)
            .ok_or_else(|| BbpeError::CapacityExceeded(format!("分段数溢出：池容量 {cap} × 4")))?;
        let mut bounds = crate::pre_tokenizer::safe_split_points_cancel(text, target, cancel)?;
        if bounds.is_empty() {
            return Ok(None);
        }
        bounds.insert(0, 0);
        bounds.push(text.len());
        let results: Result<Vec<_>, BbpeError> = bounds
            .par_windows(2)
            .map(|w| {
                if cancelled(cancel) {
                    return Err(cancel_error(cancel));
                }
                let seg = &text[w[0]..w[1]];
                let mut ids = Vec::with_capacity(seg.len() / 2);
                self.pre_tokenizer
                    .tokenize_with_checked_cancel(seg, cancel, |bytes, _| {
                        self.bpe_core_ordinary(bytes, &mut ids, cancel);
                    })?;
                Ok(ids)
            })
            .collect();
        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }
        let parts = match results {
            Err(BbpeError::PreTokenize(_)) => return Ok(None),
            other => other?,
        };
        Self::join_i7_parts(parts, cancel).map(Some)
    }

    fn join_i7_parts(parts: Vec<Vec<i32>>, cancel: CancelCheck<'_>) -> Result<Vec<i32>, BbpeError> {
        let mut out = Vec::with_capacity(parts.iter().map(Vec::len).sum());
        for part in parts {
            out.extend(part);
            if cancelled(cancel) {
                return Err(cancel_error(cancel));
            }
        }
        Ok(out)
    }

    /// [`Self::encode_ordinary_parallel_checked`] 的可取消版本。
    pub fn encode_ordinary_parallel_checked_cancel(
        &self,
        text: &str,
        num_threads: Option<usize>,
        cancel: CancelCheck<'_>,
    ) -> Result<Vec<i32>, BbpeError> {
        crate::inference_runtime::check_process().map_err(BbpeError::CapacityExceeded)?;
        // I1：普通裸 ID 短文本直接预分词并执行 BPE，不构造 `(bytes, offset)` 任务数组。
        // 阈值 5000 与 `execute_ordinary_jobs` 的分流阈值一致；`encode_ordinary_into`
        // 同样"取消优先于预分词错误"且不交付半截结果。
        if text.len() < 5000 && !crate::bench_variant::i1_dispatch_legacy() {
            let mut ids = Vec::new();
            self.encode_ordinary_into(text, &mut ids, cancel)?;
            return Ok(ids);
        }
        // I7(B)：长文本按安全切点分段，各段并行"预分词 + BPE"，避免主线程串行预分词
        // 成为并行扩展上限（§19.1）。§20.4 修正后的边界：
        //   * 只对实际 `DEFAULT_PATTERN` 分段（其它 pattern 的空白语义未证明，走 A）；
        //   * 进入 `pool_cache` 的预算入口，显式线程数与默认池都受预算约束；
        //   * 在池内按**实际容量**决定段数（先过预算，再分段，避免溢出）；
        //   * 收拢后、交付前检查取消，取消优先于预分词错误；
        //   * 任一段出现预分词错误时回退整串路径，返回与串行完全一致的全局错误位置。
        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }
        if text.len() >= 5000
            && num_threads != Some(1)
            && !crate::bench_variant::i7_parallel_pretok_legacy()
            && self.pre_tokenizer.pattern() == crate::pre_tokenizer::DEFAULT_PATTERN
        {
            let encode = || self.i7_encode_segmented(text, cancel);
            let result = match num_threads {
                Some(n) if n > 0 => crate::pool_cache::with_pool(n, encode),
                _ => crate::pool_cache::with_default_pool(encode),
            };
            if cancelled(cancel) {
                return Err(cancel_error(cancel));
            }
            if let Some(ids) = result.map_err(BbpeError::CapacityExceeded)?? {
                return Ok(ids);
            }
        }
        let mut chunks = Vec::new();
        self.pre_tokenizer
            .tokenize_with_checked_cancel(text, cancel, |bytes, offset| {
                chunks.push((bytes, offset))
            })?;
        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }
        let ids = self.execute_ordinary_jobs(&chunks, text.len(), num_threads, cancel)?;
        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }
        Ok(ids)
    }

    /// 裸 ID 任务的唯一执行实现（串行/并行分发与资源控制）。
    fn execute_ordinary_jobs(
        &self,
        chunks: &[(&[u8], usize)],
        text_len: usize,
        num_threads: Option<usize>,
        cancel: CancelCheck<'_>,
    ) -> Result<Vec<i32>, BbpeError> {
        if text_len < 5000 {
            let mut final_ids = Vec::with_capacity(text_len / 2);
            for &(bytes, _) in chunks {
                self.bpe_core_ordinary(bytes, &mut final_ids, cancel);
            }
            Ok(final_ids)
        } else {
            let execute_parallel = || {
                chunks
                    .par_iter()
                    .fold(Vec::new, |mut acc, &(bytes, _)| {
                        self.bpe_core_ordinary(bytes, &mut acc, cancel);
                        acc
                    })
                    .reduce(Vec::new, |mut a, b| {
                        a.extend(b);
                        a
                    })
            };

            // 【资源控制分发】：受限池按容量缓存 + 线程总预算（pool_cache）。
            match num_threads {
                Some(n) if n > 0 => crate::pool_cache::with_pool(n, execute_parallel)
                    .map_err(BbpeError::CapacityExceeded),
                _ => crate::pool_cache::with_default_pool(execute_parallel)
                    .map_err(BbpeError::CapacityExceeded),
            }
        }
    }

    // ---------- BPE 合并核心（唯一实现）----------
    //
    // m2：历史上 `bpe_core_full` / `bpe_core_ordinary` / `encode_normal_chunk`
    // 各持一份 ~110 行的复制实现。任何一处语义修改都必须同步三处，否则串行
    // `encode` 与并行 `encode_parallel` 会**静默分叉**（只有 T-8 能发现）。
    // 此处统一为一份实现，三个入口全部退化为薄封装。
    //
    // `track` 决定收集粒度：
    //   - `None`             ⟹ 只产出 id（极速裸 ID 路径：不建偏移表、不查字符串）
    //   - `Some((tok, off))` ⟹ 额外产出 token 字符串与字节偏移
    //
    // 偏移继承语义（与合并前三份实现逐条一致）：合并时左侧节点吞噬右侧节点的
    // 结束偏移，即 `off[left].1 = off[right].1`。
    #[inline(always)]
    fn bpe_merge_core(
        &self,
        bytes_chunk: &[u8],
        global_offset: usize,
        final_ids: &mut Vec<i32>,
        track: Option<Track<'_>>,
        cancel: CancelCheck<'_>,
    ) {
        // 取消后不再产出新 token：外层见到 Err 会整体丢弃本轮结果。
        if cancelled(cancel) {
            return;
        }

        // ---- 极短 chunk 快速路径（中文语料里大量 1~2 字节的空白/标点/数字）----
        match bytes_chunk.len() {
            0 => return,
            1 => {
                let id = bytes_chunk[0] as i32;
                final_ids.push(id);
                if let Some((tok, off)) = track {
                    tok.push(self.token_string(id));
                    off.push((global_offset, global_offset + 1));
                }
                return;
            }
            2 => {
                let (a, b) = (bytes_chunk[0] as i32, bytes_chunk[1] as i32);
                match self.state.merge_lookup(a, b) {
                    Some(merged) => {
                        final_ids.push(merged);
                        if let Some((tok, off)) = track {
                            tok.push(self.token_string(merged));
                            off.push((global_offset, global_offset + 2));
                        }
                    }
                    None => {
                        final_ids.push(a);
                        final_ids.push(b);
                        if let Some((tok, off)) = track {
                            tok.push(self.token_string(a));
                            tok.push(self.token_string(b));
                            off.push((global_offset, global_offset + 1));
                            off.push((global_offset + 1, global_offset + 2));
                        }
                    }
                }
                return;
            }
            _ => {}
        }

        // 常规路径：先查 chunk 缓存（仅裸 ID 路径），未命中再借用工作区合并
        let use_memo = track.is_none() && bytes_chunk.len() <= MEMO_MAX_CHUNK;
        if use_memo {
            let diag = memo_diag_enabled();
            let legacy = crate::bench_variant::i4_eviction_legacy();
            let mut hit = false;
            CHUNK_MEMO.with(|cell| {
                let mut memo = cell.borrow_mut();
                if memo.owner == self.memo_owner {
                    if legacy {
                        if let Some(ids) = memo.map.get(bytes_chunk) {
                            final_ids.extend_from_slice(ids);
                            hit = true;
                        }
                    } else {
                        // I4(B)：先查 young，再查 old；young 命中则晋升
                        if crate::bench_variant::i4_eviction_c() {
                            if let Some((ids, n)) = memo.young_c.get_mut(bytes_chunk) {
                                let ids: &[i32] = ids;
                                final_ids.extend_from_slice(ids);
                                hit = true;
                                *n = (*n).saturating_add(1);
                                if *n >= 2 && !memo.old.contains_key(bytes_chunk) {
                                    let (ids, _) = memo.young_c.remove(bytes_chunk).unwrap();
                                    let kb = memo_entry_bytes(bytes_chunk, &ids);
                                    memo.young_bytes = memo.young_bytes.saturating_sub(kb);
                                    memo.old.insert(bytes_chunk.into(), ids);
                                    memo.old_bytes += kb;
                                }
                            } else if let Some(ids) = memo.old.get(bytes_chunk) {
                                final_ids.extend_from_slice(ids);
                                hit = true;
                            }
                        } else if let Some(ids) = memo.young.remove(bytes_chunk) {
                            final_ids.extend_from_slice(&ids);
                            hit = true;
                            let kb = memo_entry_bytes(bytes_chunk, &ids);
                            memo.young_bytes = memo.young_bytes.saturating_sub(kb);
                            if memo.old.contains_key(bytes_chunk) {
                                // 已在 old：直接丢弃 young 副本
                            } else {
                                memo.old.insert(bytes_chunk.into(), ids);
                                memo.old_bytes += kb;
                            }
                        } else if let Some(ids) = memo.old.get(bytes_chunk) {
                            final_ids.extend_from_slice(ids);
                            hit = true;
                        }
                    }
                    if hit && diag {
                        MEMO_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
            if hit {
                return;
            }
            if diag {
                MEMO_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }

        let start = final_ids.len();
        BPE_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            self.bpe_merge_core_inner(
                &mut guard,
                bytes_chunk,
                global_offset,
                final_ids,
                track,
                cancel,
            );
        });

        // 取消时丢弃本 chunk 的残留产出（长度回退），避免把半截 chunk 写进结果。
        if cancelled(cancel) {
            final_ids.truncate(start);
            return;
        }

        if use_memo {
            let diag = memo_diag_enabled();
            let legacy = crate::bench_variant::i4_eviction_legacy();
            let ids: Box<[i32]> = final_ids[start..].into();
            CHUNK_MEMO.with(|cell| {
                let mut memo = cell.borrow_mut();
                if memo.owner != self.memo_owner {
                    // 换了模型：旧缓存作废，避免把别的词表结果当命中
                    if diag
                        && !(memo.map.is_empty() && memo.young.is_empty() && memo.old.is_empty())
                    {
                        MEMO_OWNER_RESETS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        MEMO_BYTES.store(0, std::sync::atomic::Ordering::Relaxed);
                    }
                    memo.map.clear();
                    memo.young.clear();
                    memo.old.clear();
                    memo.young_bytes = 0;
                    memo.old_bytes = 0;
                    memo.owner = self.memo_owner;
                }
                let kb = memo_entry_bytes(bytes_chunk, &ids);
                if legacy {
                    if memo.map.len() < MEMO_CAP {
                        memo.map.insert(bytes_chunk.into(), ids);
                        if diag {
                            MEMO_INSERTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            MEMO_BYTES.fetch_add(kb as i64, std::sync::atomic::Ordering::Relaxed);
                        }
                    } else if diag {
                        MEMO_DROPS_FULL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    return;
                }
                // I4(B)：新条目进 young；young 超过半预算则整代清空。
                // 清空时用实际字节记账，被淘汰的条目不再占预算。
                let budget = memo.budget();
                // young 半预算、old 一倍预算：实测 young 放大到一倍预算并不减少重复插入
                // （插入量是淘汰策略的固有成本，与 young 大小无关），且吞吐更差。
                let young_cap = budget / 2;
                if memo.young_bytes + kb > young_cap {
                    if diag {
                        MEMO_DROPS_FULL.fetch_add(
                            memo.young.len() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        MEMO_BYTES.fetch_sub(
                            memo.young_bytes as i64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                    memo.young.clear();
                    memo.young_bytes = 0;
                }
                // 已在 old 的不再进 young（命中路径会处理）
                if crate::bench_variant::i4_eviction_c() {
                    if memo.young_bytes + kb > young_cap {
                        let mut rng = memo.rng;
                        // 随机逐条淘汰：只淘汰到腾出空间为止，不整代清空。
                        // FxHashMap 迭代顺序稳定，用随机偏移取一个 key 再 remove。
                        while memo.young_bytes + kb > young_cap && !memo.young_c.is_empty() {
                            rng = rng
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add(1442695040888963407);
                            let pick = (rng >> 33) as usize % memo.young_c.len();
                            let key: Box<[u8]> = memo.young_c.keys().nth(pick).unwrap().clone();
                            if let Some((v, _)) = memo.young_c.remove(&key) {
                                memo.young_bytes =
                                    memo.young_bytes.saturating_sub(memo_entry_bytes(&key, &v));
                                if diag {
                                    MEMO_DROPS_FULL
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        }
                        memo.rng = rng;
                    }
                    if !memo.old.contains_key(bytes_chunk) {
                        memo.young_c.insert(bytes_chunk.into(), (ids, 0));
                        memo.young_bytes += kb;
                        if diag {
                            MEMO_INSERTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            MEMO_BYTES.fetch_add(kb as i64, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    return;
                }
                if !memo.old.contains_key(bytes_chunk) {
                    memo.young.insert(bytes_chunk.into(), ids);
                    memo.young_bytes += kb;
                    if diag {
                        MEMO_INSERTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        MEMO_BYTES.fetch_add(kb as i64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                // old 超过预算则整代清空（热条目会在下一次 young 命中时重新晋升）
                if memo.old_bytes > budget {
                    if diag {
                        MEMO_DROPS_FULL
                            .fetch_add(memo.old.len() as u64, std::sync::atomic::Ordering::Relaxed);
                        MEMO_BYTES
                            .fetch_sub(memo.old_bytes as i64, std::sync::atomic::Ordering::Relaxed);
                    }
                    memo.old.clear();
                    memo.old_bytes = 0;
                }
            });
        }
    }

    /// BPE 合并主体。`scratch` 由调用方提供并复用（热路径零分配）。
    #[inline(always)]
    fn bpe_merge_core_inner(
        &self,
        scratch: &mut BpeScratch,
        bytes_chunk: &[u8],
        global_offset: usize,
        final_ids: &mut Vec<i32>,
        mut track: Option<Track<'_>>,
        cancel: CancelCheck<'_>,
    ) {
        // 合并循环内的检查间隔：每 CANCEL_CHECK_MERGES 次成功合并读一次标志。
        let mut merges_since_check: usize = 0;
        let BpeScratch {
            ids,
            prev,
            next,
            deleted,
            heap,
            legacy_offsets,
        } = scratch;
        let use_legacy_offsets = crate::bench_variant::i3a_offsets_legacy();
        let mut legacy_offsets = if use_legacy_offsets {
            Some(legacy_offsets)
        } else {
            None
        };

        ids.clear();
        ids.extend(bytes_chunk.iter().map(|&b| b as i32));
        let len = ids.len();

        // I3a：不再维护逐字节偏移数组。由归纳法：初始节点 i 覆盖 [i, i+1)；
        // 合并只保留左节点并令 next[left] = next[right]，故合并后左节点恰好覆盖
        // [left, next[left])。因此输出时第 i 个存活节点覆盖 [i, next[i])，末节点
        // next == len。加上 global_offset 即得绝对偏移，无需另存 start。
        // 64 位下省掉完整路径每个输入字节对应的两个 usize 临时槽。
        // A 变体恢复旧的逐字节偏移数组以供单变量 A/B。
        if let Some(off) = legacy_offsets.as_mut() {
            off.clear();
            if track.is_some() {
                off.extend((0..len).map(|i| (global_offset + i, global_offset + i + 1)));
            }
        }

        prev.clear();
        prev.extend((0..len).map(|i| i as isize - 1));
        next.clear();
        next.extend((0..len).map(|i| i as isize + 1));
        deleted.clear();
        deleted.resize(len, false);
        heap.clear();

        // P0-3：初始候选扫描按处理量补检。此前的检查点只在 pop 循环内，而
        // "超长且无候选"的 chunk 根本不进 pop 循环，整段初始化不可中断。
        let mut init_since_check: usize = 0;
        for i in 0..len - 1 {
            init_since_check += 1;
            if init_since_check >= CANCEL_CHECK_SCAN {
                init_since_check = 0;
                if cancelled(cancel) {
                    return;
                }
            }
            if let Some(rank) = self.state.merge_lookup(ids[i], ids[i + 1]) {
                heap.push(MergeItem {
                    rank,
                    pos: i,
                    id0: ids[i],
                    id1: ids[i + 1],
                });
            }
        }

        while let Some(item) = heap.pop() {
            // 取消检查点：无 token 时该分支被编译器消除，普通调用零成本。
            if !cfg!(feature = "experiment-no-cancel-checks") && cancel.is_some() {
                merges_since_check += 1;
                if merges_since_check >= CANCEL_CHECK_MERGES {
                    merges_since_check = 0;
                    if cancelled(cancel) {
                        return;
                    }
                }
            }

            let left_idx = item.pos;
            if deleted[left_idx] {
                continue;
            }
            let right_idx = next[left_idx] as usize;
            if right_idx >= len || deleted[right_idx] {
                continue;
            }
            if ids[left_idx] != item.id0 || ids[right_idx] != item.id1 {
                continue;
            }

            ids[left_idx] = item.rank;
            deleted[right_idx] = true;
            // I3a：偏移不再需要显式继承 —— 下面的 next[left_idx] = next[right_idx]
            // 本身就让 left 的覆盖区间延伸到 right 的结束位置。
            // A 变体：显式继承旧偏移表的结束位置。
            if let Some(off) = legacy_offsets.as_mut() {
                if track.is_some() {
                    off[left_idx].1 = off[right_idx].1;
                }
            }

            let new_right_idx = next[right_idx];
            next[left_idx] = new_right_idx;
            if (new_right_idx as usize) < len {
                prev[new_right_idx as usize] = left_idx as isize;
            }

            let prev_idx = prev[left_idx];
            if prev_idx >= 0 {
                let p = prev_idx as usize;
                if !deleted[p] {
                    if let Some(rank) = self.state.merge_lookup(ids[p], ids[left_idx]) {
                        heap.push(MergeItem {
                            rank,
                            pos: p,
                            id0: ids[p],
                            id1: ids[left_idx],
                        });
                    }
                }
            }

            if (new_right_idx as usize) < len {
                let n = new_right_idx as usize;
                if !deleted[n] {
                    if let Some(rank) = self.state.merge_lookup(ids[left_idx], ids[n]) {
                        heap.push(MergeItem {
                            rank,
                            pos: left_idx,
                            id0: ids[left_idx],
                            id1: ids[n],
                        });
                    }
                }
            }
        }

        // P0-3：输出扫描同样按处理量补检（完整路径每个 token 还要克隆字符串）。
        // 返回时 final_ids 只包含已完整写出的 token；外层 `bpe_merge_core` 见到
        // 取消位会 truncate 到本 chunk 起点，不会交付半截结果。
        let mut out_since_check: usize = 0;
        let mut curr = 0isize;
        while curr < len as isize {
            out_since_check += 1;
            if out_since_check >= CANCEL_CHECK_SCAN {
                out_since_check = 0;
                if cancelled(cancel) {
                    return;
                }
            }
            if !deleted[curr as usize] {
                let id = ids[curr as usize];
                final_ids.push(id);
                if let Some((tok, off)) = track.as_mut() {
                    tok.push(self.token_string(id));
                    if let Some(lo) = legacy_offsets.as_ref() {
                        off.push(lo[curr as usize]);
                    } else {
                        // I3a：存活节点 curr 覆盖 [curr, next[curr])，加 global_offset。
                        let start = global_offset + curr as usize;
                        off.push((start, global_offset + next[curr as usize] as usize));
                    }
                }
            }
            curr = next[curr as usize];
        }
    }

    /// O(1) 取 token 的字符串表示。
    ///
    /// nit2：原 `encode_normal_chunk` 用 `self.state.vocab[&id]` 直接索引 HashMap
    /// 再 `from_utf8_lossy` —— 既慢（每次哈希查找，而预计算数组是 O(1) 下标），
    /// 又会在 id 缺失时 panic。改为优先查预计算数组，缺失回退 vocab 表，再缺失返回空串。
    /// 注意用 `usize::try_from(id)` 而非 `id as usize`：后者对负 id 会得到巨值。
    #[inline(always)]
    fn token_string(&self, id: i32) -> String {
        if let Some(s) = usize::try_from(id)
            .ok()
            .and_then(|i| self.vocab_strings.get(i))
        {
            if !s.is_empty() {
                return s.clone();
            }
        }
        self.state
            .vocab
            .get(&id)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default()
    }

    // ---------- BPE 核心：全记录版本 ----------
    #[inline(always)]
    fn bpe_core_full(
        &self,
        bytes_chunk: &[u8],
        global_offset: usize,
        final_ids: &mut Vec<i32>,
        final_tokens: &mut Vec<String>,
        final_offsets: &mut Vec<(usize, usize)>,
        cancel: CancelCheck<'_>,
    ) {
        self.bpe_merge_core(
            bytes_chunk,
            global_offset,
            final_ids,
            Some((final_tokens, final_offsets)),
            cancel,
        );
    }

    // ---------- BPE 核心：极速裸 ID 版本 ----------
    #[inline(always)]
    /// 基准/诊断入口：暴露预分词器引用（只读，供 `bench_ab` 拆分阶段计时）。
    pub fn pre_tokenizer_ref(&self) -> &crate::pre_tokenizer::PreTokenizer {
        &self.pre_tokenizer
    }

    /// 基准/诊断入口：对单个 chunk 执行裸 ID BPE 并追加到 `out`（无取消检查）。
    /// 仅供 `bench_ab` 的阶段拆分使用，不是稳定 API。
    pub fn bpe_core_ordinary_pub(&self, bytes: &[u8], out: &mut Vec<i32>) {
        self.bpe_core_ordinary(bytes, out, None);
    }

    fn bpe_core_ordinary(
        &self,
        bytes_chunk: &[u8],
        final_ids: &mut Vec<i32>,
        cancel: CancelCheck<'_>,
    ) {
        // m2：track = None ⟹ 只产出 id，不建偏移表、不查字符串
        self.bpe_merge_core(bytes_chunk, 0, final_ids, None, cancel);
    }

    // ---------- 串行 encode 的普通文本分片入口 ----------
    // 输出三元组借用由 Encoding 维护，避免为内部热路径重新分配上下文。
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn encode_normal_chunk_mode(
        &self,
        text_chunk: &str,
        global_offset: usize,
        final_ids: &mut Vec<i32>,
        final_tokens: &mut Vec<String>,
        final_offsets: &mut Vec<(usize, usize)>,
        strict: bool,
        cancel: CancelCheck<'_>,
    ) -> Result<(), BbpeError> {
        // m2：原实现在此处内联了第三份 BPE 合并循环（~110 行），并用
        // `self.state.vocab[&id]` 做哈希查找。现在只负责预分词 + 偏移换算，
        // 合并逻辑统一走 `bpe_merge_core`（与并行路径同源，杜绝静默分叉）。
        //
        // R4-4：`strict` 决定预分词错误的去向 —— true 时向上传播（调用方拿到
        // 机器可处理的 Err）；false 时保持历史行为（`eprintln!` 大声报警后
        // 丢弃该分片剩余部分，尽力返回）。
        let result = self.pre_tokenizer.tokenize_with_checked_cancel(
            text_chunk,
            cancel,
            |bytes_chunk, local_offset| {
                let chunk_global_start = global_offset + local_offset;
                self.bpe_merge_core(
                    bytes_chunk,
                    chunk_global_start,
                    final_ids,
                    Some((final_tokens, final_offsets)),
                    cancel,
                );
            },
        );
        // 取消优先于预分词错误：两者同时发生时，调用方看到的是“被中断”。
        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }
        match result {
            Ok(()) => Ok(()),
            Err(e) => {
                if strict {
                    Err(e)
                } else {
                    crate::pre_tokenizer::report_pretokenize_error(&e);
                    Ok(())
                }
            }
        }
    }

    pub fn decode(&self, ids: &[i32]) -> Result<String, BbpeError> {
        self.decode_cancel(ids, None)
    }

    /// [`Self::decode`] 的可取消版本：每 1024 个 id 读一次取消位。
    ///
    /// 大输入走按 id 直接寻址的临时表：`state.vocab` 是 HashMap，逐 token 哈希在
    /// 百万级 id 上比数组索引慢约 2.8 倍（见 `examples/decode_phase_split.rs`）。
    /// 表的建表成本是 O(vocab)，故只对超过 `FLAT_TABLE_MIN_IDS` 的调用启用，
    /// 避免退化成"每个小请求重建 15 万项"。
    pub fn decode_cancel(&self, ids: &[i32], cancel: CancelCheck<'_>) -> Result<String, BbpeError> {
        /// 最小输入门槛；小请求保持原有 HashMap 路径。
        const FLAT_TABLE_MIN_IDS: usize = 16 * 1024;
        /// 防御异常/稀疏 id：超出该上界不建表，退回哈希查找，避免巨量分配。
        /// 该表的每个槽位是一个 fat pointer，1M 槽位约占 16MiB。
        const FLAT_TABLE_MAX_ID: i32 = 1 << 20;
        /// 临时表规模的启发式限制，不是通用的性能盈亏平衡点。
        /// 建表还需遍历整个 vocab；收益取决于模型、输入和硬件。
        const FLAT_TABLE_MAX_SLOTS_PER_ID: usize = 16;

        crate::inference_runtime::check_process().map_err(BbpeError::CapacityExceeded)?;
        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }

        let max_id = if ids.len() >= FLAT_TABLE_MIN_IDS {
            let mut max_id = -1;
            for (i, &id) in ids.iter().enumerate() {
                if i & 0x3FF == 0 && cancelled(cancel) {
                    return Err(cancel_error(cancel));
                }
                max_id = max_id.max(id);
            }
            max_id
        } else {
            -1
        };
        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }
        let mut table: Option<Vec<Option<&[u8]>>> = None;
        if (0..FLAT_TABLE_MAX_ID).contains(&max_id) {
            let slots = max_id as usize + 1;
            let setup_budget = ids.len().saturating_mul(FLAT_TABLE_MAX_SLOTS_PER_ID);
            if slots <= setup_budget && self.state.vocab.capacity() <= setup_budget {
                let mut candidate = Vec::new();
                // The table is optional: allocation failure falls back to HashMap.
                if candidate.try_reserve_exact(slots).is_ok() {
                    while candidate.len() < slots {
                        if cancelled(cancel) {
                            return Err(cancel_error(cancel));
                        }
                        candidate.resize((candidate.len() + 1024).min(slots), None);
                    }
                    for (i, (id, bytes)) in self.state.vocab.iter().enumerate() {
                        if i & 0x3FF == 0 && cancelled(cancel) {
                            return Err(cancel_error(cancel));
                        }
                        if *id >= 0 && *id <= max_id {
                            candidate[*id as usize] = Some(bytes.as_slice());
                        }
                    }
                    table = Some(candidate);
                }
            }
        }
        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }

        let mut res_bytes: Vec<u8> = Vec::new();
        // 平均 3–5 字节/token；饱和乘法避免溢出，预留失败退回按需增长。
        let _ = res_bytes.try_reserve(ids.len().saturating_mul(4).min(64 << 20));
        for (i, &id) in ids.iter().enumerate() {
            if i & 0x3FF == 0 && cancelled(cancel) {
                return Err(cancel_error(cancel));
            }
            let bytes = match &table {
                Some(t) if id >= 0 && id <= max_id => {
                    t[id as usize].ok_or(BbpeError::InvalidTokenId(id))?
                }
                _ => self
                    .state
                    .vocab
                    .get(&id)
                    .ok_or(BbpeError::InvalidTokenId(id))?,
            };
            res_bytes.extend_from_slice(bytes);
        }
        // `from_utf8_lossy` 在输入合法时仍会整段复制一次；先尝试零拷贝接管，
        // 只有确实非法（任意 id 拼接）时才走有损路径。
        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }
        let text = match String::from_utf8(res_bytes) {
            Ok(text) => text,
            Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
        };
        if cancelled(cancel) {
            return Err(cancel_error(cancel));
        }
        Ok(text)
    }

    // A8：以下三个符号已删除 —— `encode_with_types` / `encode_with_types_batch`
    //     / `SftEncoding` / `TokenType`。
    //
    // 原因（全仓 grep 确认：引用完全封闭在本文件内，无任何外部调用者 ——
    // 未导出到 Python、CLI 未用、无测试覆盖）：
    //
    // 1. **零调用者**。它是"供 SFT 掩码引擎使用"的半成品，但 SFT 掩码最终在
    //    Python 侧实现（`python/bbpe_tokenizer/core.py:encode_dialogue_safely`）。
    //
    // 2. **两者语义不同，Rust 版不能替代 Python 版**。Rust 版按 **token 类型**
    //    （Normal/Special）标注；Python 版按 **对话轮次角色**（assistant 轮才
    //    计入 labels）生成 `-100` 掩码。SFT 的正确语义是后者：若按 token 类型
    //    掩码，user 轮里出现的 special token 会被当成"可学习"，从而把 user
    //    内容泄漏进 labels。故 Rust 版并非"更好的实现"，而是**被废弃的替代方案**。
    //
    // 3. 两份逻辑并存本身就是分叉隐患 —— 未来改 SFT 语义时极易改错那一份。
    //
    // 保留 `encode_ordinary_batch`（megadata_rs 实际在用），删除的只是
    // encode_with_types / encode_with_types_batch / SftEncoding / TokenType。

    // ==========================================
    // 接口 2 & 3：零开销的多线程批处理 (Rayon 驱动)
    // ==========================================
    /// 兼容用的尽力批量编码（仅普通文本 ID）。出错时报警，仍可能返回部分结果
    /// 或空批次；新代码请用 [`Self::encode_ordinary_batch_checked`]。
    pub fn encode_ordinary_batch<'a, I>(&self, texts: I) -> Vec<Vec<i32>>
    where
        I: IntoParallelIterator<Item = &'a str>,
    {
        if let Err(e) = crate::inference_runtime::check_process() {
            crate::pre_tokenizer::report_pretokenize_error(&BbpeError::CapacityExceeded(e));
            return Vec::new();
        }
        let texts = texts.into_par_iter();
        match crate::pool_cache::with_default_pool(|| {
            texts.map(|text| self.encode_ordinary(text)).collect()
        }) {
            Ok(encoded) => encoded,
            Err(e) => {
                crate::pre_tokenizer::report_pretokenize_error(&BbpeError::CapacityExceeded(e));
                Vec::new()
            }
        }
    }

    /// 并行严格编码普通文本，只返回 ID，不识别 special token。
    ///
    /// 保持输入顺序，空字符串对应空 ID 序列。只要有一条失败，就丢弃整个批次的
    /// 结果，返回最先失败的输入下标（从 0 开始）及原错误。预分词错误会标明
    /// 条内 UTF-8 字节位置；整批无法启动时，不会报告虚假的输入下标。
    pub fn encode_ordinary_batch_checked(
        &self,
        texts: Vec<&str>,
    ) -> Result<Vec<Vec<i32>>, BatchEncodeError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let results: Vec<_> = crate::pool_cache::with_default_pool(|| {
            texts
                .into_par_iter()
                .map(|text| self.encode_ordinary_checked(text))
                .collect()
        })
        .map_err(|e| BatchEncodeError::Runtime(BbpeError::CapacityExceeded(e)))?;
        results
            .into_iter()
            .enumerate()
            .map(|(index, result)| {
                result.map_err(|source| BatchEncodeError::Item { index, source })
            })
            .collect()
    }

    // ==========================================
    // 接口 4：FSM 探测 API 与 特殊字符探测
    // ==========================================
    /// 【极速探测】：O(1) 判定该 ID 是否属于特殊控制字符
    #[inline(always)]
    pub fn is_special_id(&self, token_id: i32) -> bool {
        self.special_token_ids.contains(&token_id)
    }

    /// 【极速防线】：探测当前 Token 在进行长序列 Packing 截断时是否会导致乱码
    /// 结合预计算的 hangs (悬空字节)，精准拦截把半个汉字切断的惨剧
    #[inline(always)]
    pub fn is_safe_to_truncate_after(&self, token_id: i32) -> bool {
        if token_id < 0 {
            return true;
        }
        let idx = token_id as usize;
        if idx < self.fsm_props_array.len() {
            // 如果 hangs == 0，说明这个 Token 结尾是干净的，可以直接截断
            self.fsm_props_array[idx].hangs == 0
        } else {
            true // 未知词 / 特殊控制符默认安全
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_commit_boundary_cancel_before_and_during_commit() {
        let dir = std::env::temp_dir().join(format!(
            "bbpe_save_boundary_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("model.json");
        let state = cancel_fixture().state().clone();
        for existing in [false, true] {
            if existing {
                std::fs::write(&path, b"old model").unwrap();
            }
            let mut checks = 0;
            let result = state.save_with_commit_check(
                path.to_str().unwrap(),
                SaveOptions::default(),
                || {
                    checks += 1;
                    if checks == 2 {
                        return Err(BbpeError::SaveCancelled(CancelReason::User));
                    }
                    Ok(())
                },
            );
            assert!(matches!(result, Err(BbpeError::SaveCancelled(_))));
            assert_eq!(checks, 2);
            if existing {
                assert_eq!(std::fs::read(&path).unwrap(), b"old model");
            } else {
                assert!(!path.exists());
            }
            assert_eq!(
                std::fs::read_dir(&dir).unwrap().count(),
                usize::from(existing)
            );
        }
        let cancel = CancelToken::new();
        let mut checks = 0;
        state
            .save_with_commit_check(path.to_str().unwrap(), SaveOptions::default(), || {
                checks += 1;
                if checks == 2 {
                    cancel.cancel(CancelReason::User);
                }
                Ok(())
            })
            .unwrap();
        assert!(cancel.is_cancelled());
        assert_eq!(checks, 2);
        assert!(BpeState::load(path.to_str().unwrap()).is_ok());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        let original = std::fs::read(&path).unwrap();
        assert!(matches!(
            state.save_cancel(path.to_str().unwrap(), Some(&cancel)),
            Err(BbpeError::SaveCancelled(_))
        ));
        assert_eq!(std::fs::read(&path).unwrap(), original);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn r24_replace_state_rebuilds_memo_and_special_matchers() {
        let mut tok = cancel_fixture();
        assert_eq!(tok.encode_ordinary_checked("aaa").unwrap(), vec![256, 97]);
        tok.encode_checked("<S>", &HashSet::from(["<S>"]), false)
            .unwrap();
        let mut state = tok.state().clone();
        state.truncate_to_k(0);
        state.special_tokens.clear();
        state.vocab.remove(&257);
        tok.replace_state(state).unwrap();
        let ids = tok.encode_ordinary_checked("aaa").unwrap();
        assert_eq!(ids, vec![97; 3]);
        assert_eq!(
            tok.encode_checked("aaa", &HashSet::new(), false)
                .unwrap()
                .ids,
            ids
        );
        let encoded = tok.encode_checked("<S>", &HashSet::new(), true).unwrap();
        assert_eq!(tok.decode(&encoded.ids).unwrap(), "<S>");
        assert!(!encoded.ids.contains(&257));
    }

    #[test]
    fn r24_from_state_missing_special_vocab_returns_error() {
        for id in [-1, 999, i32::MAX] {
            let mut state = cancel_fixture().state().clone();
            state.special_tokens.insert("<X>".to_owned(), id);
            assert!(BBPETokenizer::from_state(state).is_err(), "id={id}");
        }
        let mut state = cancel_fixture().state().clone();
        state.vocab.insert(257, b"wrong".to_vec());
        assert!(BBPETokenizer::from_state(state).is_err());
    }

    #[test]
    fn r24_forward_merge_is_rejected_and_valid_prefix_is_closed() {
        let mut state = cancel_fixture().state().clone();
        state.special_tokens.clear();
        state.vocab.insert(256, b"abc".to_vec());
        state.vocab.insert(257, b"ab".to_vec());
        state.merges = HashMap::from([((257, 99), 256), ((97, 98), 257)]);
        assert!(state.validate().is_err());
        let mut state = cancel_fixture().state().clone();
        state.truncate_to_k(0);
        state.validate().unwrap();
    }

    fn cancel_fixture() -> BBPETokenizer {
        let mut vocab: HashMap<i32, Vec<u8>> = (0..256).map(|id| (id, vec![id as u8])).collect();
        vocab.insert(256, b"aa".to_vec());
        vocab.insert(257, b"<S>".to_vec());
        BBPETokenizer::from_state(BpeState {
            vocab,
            merges: HashMap::from([((97, 97), 256)]),
            merges_fast: FxHashMap::default(),
            special_tokens: HashMap::from([("<S>".to_owned(), 257)]),
            pre_tokenizer_pattern: "(?s).+".to_owned(),
            max_chunk_bytes: crate::pre_tokenizer::DEFAULT_MAX_CHUNK_BYTES,
            meta: None,
            format_version: Some(FORMAT_VERSION),
            format: Some(MODEL_FORMAT.to_owned()),
            legacy_pattern_fallback: false,
        })
        .unwrap()
    }

    #[cfg(not(feature = "experiment-no-cancel-checks"))]
    fn cancel_after_checks(
        token: Arc<CancelToken>,
        limit: usize,
    ) -> std::rc::Rc<std::cell::Cell<usize>> {
        let count = std::rc::Rc::new(std::cell::Cell::new(0));
        let seen = count.clone();
        CANCEL_TEST_HOOK.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                seen.set(seen.get() + 1);
                if seen.get() == limit {
                    token.cancel(CancelReason::User);
                }
            }))
        });
        count
    }

    #[test]
    #[cfg(not(feature = "experiment-no-cancel-checks"))]
    fn i7_cancel_during_scan_segment_and_join() {
        let token = Arc::new(CancelToken::new());
        let count = cancel_after_checks(token.clone(), 2);
        let scan =
            crate::pre_tokenizer::safe_split_points_cancel(&"x".repeat(200_000), 8, Some(&token));
        CANCEL_TEST_HOOK.with(|hook| *hook.borrow_mut() = None);
        assert_eq!(count.get(), 2);
        assert!(matches!(
            scan,
            Err(BbpeError::InferenceCancelled(CancelReason::User))
        ));

        let tok = cancel_fixture()
            .with_pattern(crate::pre_tokenizer::DEFAULT_PATTERN)
            .unwrap();
        let token = Arc::new(CancelToken::new());
        let worker_token = token.clone();
        // 每个 worker 的第 10 次检查都在段内；独立测试池不占用进程缓存。
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .start_handler(move |_| {
                cancel_after_checks(worker_token.clone(), 10);
            })
            .build()
            .unwrap();
        let text = "aaaa\nb".repeat(2000);
        let result = pool.install(|| tok.i7_encode_segmented(&text, Some(&token)));
        assert!(matches!(
            result,
            Err(BbpeError::InferenceCancelled(CancelReason::User))
        ));

        for limit in [1, 2] {
            let token = Arc::new(CancelToken::new());
            let count = cancel_after_checks(token.clone(), limit);
            let result = BBPETokenizer::join_i7_parts(vec![vec![1], vec![2]], Some(&token));
            CANCEL_TEST_HOOK.with(|hook| *hook.borrow_mut() = None);
            assert_eq!(count.get(), limit);
            assert!(matches!(
                result,
                Err(BbpeError::InferenceCancelled(CancelReason::User))
            ));
        }
    }

    #[test]
    fn i7_no_cut_falls_back_to_parallel_jobs() {
        let tok = cancel_fixture()
            .with_pattern(crate::pre_tokenizer::DEFAULT_PATTERN)
            .unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.install(|| {
            let text = "a\n\u{3000}b".repeat(1000);
            assert!(tok.i7_encode_segmented(&text, None).unwrap().is_none());
            let text = "a\nb".repeat(2000);
            let ids = tok.i7_encode_segmented(&text, None).unwrap().unwrap();
            assert_eq!(ids, tok.encode_ordinary_checked(&text).unwrap());
        });
    }

    #[test]
    #[cfg(not(feature = "experiment-no-cancel-checks"))]
    fn decode_cancel_covers_flat_table_setup() {
        let tokenizer = cancel_fixture();
        let ids = vec![256; 16 * 1024];

        // Entry check is #1; the max-id scan checks at i=0 and i=1024.
        let token = Arc::new(CancelToken::new());
        let count = cancel_after_checks(token.clone(), 2);
        let result = tokenizer.decode_cancel(&ids, Some(&token));
        CANCEL_TEST_HOOK.with(|hook| *hook.borrow_mut() = None);
        assert!(matches!(result, Err(BbpeError::InferenceCancelled(_))));
        assert!(count.get() <= 3, "max-id scan must be interruptible");

        // Entry + 16 scan checkpoints + pre-allocation + initialization.
        // Cancel on the first vocabulary fill checkpoint.
        let token = Arc::new(CancelToken::new());
        let count = cancel_after_checks(token.clone(), 20);
        let result = tokenizer.decode_cancel(&ids, Some(&token));
        CANCEL_TEST_HOOK.with(|hook| *hook.borrow_mut() = None);
        assert!(matches!(result, Err(BbpeError::InferenceCancelled(_))));
        assert!(
            count.get() <= 20,
            "flat-table construction must be interruptible"
        );
    }

    #[test]
    fn decode_negative_sentinel_is_safe_with_overflow_checks() {
        let tokenizer = cancel_fixture();
        assert_eq!(tokenizer.decode(&[]).unwrap(), "");
        assert_eq!(tokenizer.decode(&[97]).unwrap(), "a");
        assert_eq!(
            tokenizer.decode(&vec![97; 16383]).unwrap(),
            "a".repeat(16383)
        );
        for ids in [vec![-1], vec![-1; 16384], vec![i32::MIN; 16384]] {
            assert!(
                matches!(tokenizer.decode(&ids), Err(BbpeError::InvalidTokenId(id)) if id == ids[0])
            );
        }
    }

    #[test]
    fn decode_flat_table_ratio_boundaries() {
        let mut tokenizer = cancel_fixture();
        let n = 16384;
        for id in [n * 16 - 1, n * 16, (1 << 20) - 1, 1 << 20] {
            tokenizer.state.vocab.insert(id, b"x".to_vec());
            assert_eq!(
                tokenizer.decode(&vec![id; n as usize]).unwrap(),
                "x".repeat(n as usize)
            );
        }
        tokenizer.state.vocab.reserve(1 << 19);
        assert_eq!(
            tokenizer.decode(&vec![97; n as usize]).unwrap(),
            "a".repeat(n as usize)
        );
    }

    #[test]
    fn decode_large_ids_and_fallback_preserve_contract() {
        let tokenizer = cancel_fixture();
        let ids = vec![256; 16 * 1024];
        assert_eq!(tokenizer.decode(&ids).unwrap(), "aa".repeat(ids.len()));

        // A sparse/unknown large id must not trigger a large table allocation and
        // must retain the established InvalidTokenId error.
        assert!(matches!(
            tokenizer.decode(&[1_048_576]),
            Err(BbpeError::InvalidTokenId(1_048_576))
        ));
        for bad in [-1, 300, 1_048_576, i32::MAX] {
            let mut invalid = ids.clone();
            invalid[0] = bad;
            assert!(matches!(
                tokenizer.decode(&invalid),
                Err(BbpeError::InvalidTokenId(id)) if id == bad
            ));
        }
    }

    #[test]
    fn decode_matches_reference_across_thresholds_and_utf8_errors() {
        let mut tokenizer = cancel_fixture();
        for n in [0, 1, 1024, 16383, 16384, 16385, 65536] {
            let ids: Vec<i32> = (0..n).map(|i| i % 258).collect();
            let bytes: Vec<u8> = ids
                .iter()
                .flat_map(|id| tokenizer.state.vocab[id].iter().copied())
                .collect();
            assert_eq!(
                tokenizer.decode(&ids).unwrap(),
                String::from_utf8_lossy(&bytes)
            );
        }
        let ids = vec![256; 16384];
        tokenizer.state.vocab.insert(256, b"changed".to_vec());
        assert_eq!(tokenizer.decode(&ids).unwrap(), "changed".repeat(ids.len()));
        tokenizer.state.vocab.remove(&256);
        assert!(matches!(
            tokenizer.decode(&ids),
            Err(BbpeError::InvalidTokenId(256))
        ));
        tokenizer.state.vocab.insert(i32::MAX, b"sparse".to_vec());
        assert_eq!(
            tokenizer.decode(&vec![i32::MAX; 16384]).unwrap(),
            "sparse".repeat(16384)
        );
    }

    #[test]
    #[cfg(not(feature = "experiment-no-cancel-checks"))]
    fn inference_cancel_pre_cancelled_all_core_entries() {
        let tokenizer = cancel_fixture();
        let token = CancelToken::new();
        token.cancel(CancelReason::User);
        for text in ["", "<S>", "ordinary"] {
            assert!(matches!(
                tokenizer.encode_checked_cancel(text, &HashSet::new(), true, Some(&token)),
                Err(BbpeError::InferenceCancelled(_))
            ));
            assert!(matches!(
                tokenizer.encode_parallel_checked_cancel(
                    text,
                    &HashSet::new(),
                    true,
                    None,
                    Some(&token)
                ),
                Err(BbpeError::InferenceCancelled(_))
            ));
            assert!(matches!(
                tokenizer.encode_ordinary_checked_cancel(text, Some(&token)),
                Err(BbpeError::InferenceCancelled(_))
            ));
            assert!(matches!(
                tokenizer.encode_ordinary_parallel_checked_cancel(text, None, Some(&token)),
                Err(BbpeError::InferenceCancelled(_))
            ));
            assert!(matches!(
                tokenizer.decode_cancel(&[], Some(&token)),
                Err(BbpeError::InferenceCancelled(_))
            ));
        }
    }

    #[test]
    #[cfg(not(feature = "experiment-no-cancel-checks"))]
    fn inference_cancel_middle_special_scan_and_execution() {
        let tokenizer = cancel_fixture();
        for unit in ["<S>", "aaa<S>"] {
            let text = unit.repeat(4096);
            let token = Arc::new(CancelToken::new());
            let count = cancel_after_checks(token.clone(), 20);
            let result = tokenizer.encode_parallel_checked_cancel(
                &text,
                &HashSet::new(),
                true,
                None,
                Some(&token),
            );
            CANCEL_TEST_HOOK.with(|hook| *hook.borrow_mut() = None);
            assert!(matches!(result, Err(BbpeError::InferenceCancelled(_))));
            assert!(count.get() <= 22, "扫描必须立即停止，不能扫完剩余 special");
        }
        crate::pool_cache::with_pool(1, || {
            let text = "<S>".repeat(4096);
            let token = Arc::new(CancelToken::new());
            let count = cancel_after_checks(token.clone(), 4096 * 2 + 5);
            let result = tokenizer.encode_parallel_checked_cancel(
                &text,
                &HashSet::new(),
                true,
                Some(1),
                Some(&token),
            );
            CANCEL_TEST_HOOK.with(|hook| *hook.borrow_mut() = None);
            assert!(matches!(result, Err(BbpeError::InferenceCancelled(_))));
            assert!(count.get() < 4096 * 2 + 20, "执行取消后不能遍历全部 jobs");
        })
        .unwrap();
    }

    #[test]
    fn inference_cancel_large_chunk_merge_gate() {
        let mut tokenizer = cancel_fixture();
        tokenizer.pre_tokenizer = PreTokenizer::with_max_chunk_bytes("(?s).+", 0).unwrap();
        let text = "a".repeat(16_384);
        let expected = tokenizer.encode_ordinary_checked(&text).unwrap();
        assert_eq!(expected, vec![256; text.len() / 2]);
        let token = CancelToken::new();
        token.cancel(CancelReason::User);
        let mut scratch = BpeScratch::default();
        let mut actual = Vec::new();
        tokenizer.bpe_merge_core_inner(
            &mut scratch,
            text.as_bytes(),
            0,
            &mut actual,
            None,
            Some(&token),
        );
        if cfg!(feature = "experiment-no-cancel-checks") {
            assert_eq!(actual, expected);
            let full = tokenizer
                .encode_checked_cancel(&text, &HashSet::new(), false, Some(&token))
                .unwrap();
            assert_eq!(full.ids, expected);
            assert_eq!(
                tokenizer
                    .encode_ordinary_checked_cancel(&text, Some(&token))
                    .unwrap(),
                expected
            );
            assert_eq!(
                tokenizer
                    .encode_parallel_checked_cancel(
                        &text,
                        &HashSet::new(),
                        false,
                        None,
                        Some(&token)
                    )
                    .unwrap()
                    .ids,
                expected
            );
        } else {
            assert!(actual.is_empty(), "内层取消必须在生成结果前退出");
        }
        #[cfg(not(feature = "experiment-no-cancel-checks"))]
        {
            // P0-3 后检查点分布在三处：初始化扫描（每 4096 字节）、合并循环
            // （每 1024 次 pop）、输出扫描。16384 字节的 chunk 初始化阶段恰好
            // 触发 3 次检查，这里把触发点放到第 5 次，确保落在**合并循环**内。
            let token = Arc::new(CancelToken::new());
            let count = cancel_after_checks(token.clone(), 5);
            actual.clear();
            tokenizer.bpe_merge_core_inner(
                &mut scratch,
                text.as_bytes(),
                0,
                &mut actual,
                None,
                Some(&token),
            );
            CANCEL_TEST_HOOK.with(|hook| *hook.borrow_mut() = None);
            assert_eq!(count.get(), 5);
            assert!(actual.is_empty());
            assert!(
                scratch.deleted.iter().any(|&deleted| deleted),
                "取消前确已完成部分合并"
            );
            assert!(
                scratch.deleted.iter().filter(|&&deleted| deleted).count() < text.len() / 2,
                "不能自然完成所有合并后才报告取消"
            );
        }
    }

    /// P0-3：初始化扫描自身的检查点。此前的检查点只在合并循环内，"超长且无候选"
    /// 的 chunk 根本不进 pop 循环，整段初始化不可中断。这里用无 merge 规则的
    /// 模型 + 预置取消位，验证在第一次合并之前就能退出。
    #[test]
    #[cfg(not(feature = "experiment-no-cancel-checks"))]
    fn inference_cancel_covers_initial_candidate_scan() {
        let mut tokenizer = cancel_fixture();
        tokenizer.pre_tokenizer = PreTokenizer::with_max_chunk_bytes("(?s).+", 0).unwrap();
        let text = "a".repeat(16_384);
        let token = Arc::new(CancelToken::new());
        // 第 1 次检查在初始化扫描的第 4096 个字节；此时还没有任何合并发生。
        let count = cancel_after_checks(token.clone(), 1);
        let mut scratch = BpeScratch::default();
        let mut actual = Vec::new();
        tokenizer.bpe_merge_core_inner(
            &mut scratch,
            text.as_bytes(),
            0,
            &mut actual,
            None,
            Some(&token),
        );
        CANCEL_TEST_HOOK.with(|hook| *hook.borrow_mut() = None);
        assert_eq!(count.get(), 1);
        assert!(actual.is_empty(), "初始化扫描内取消不得产出任何 token");
        assert!(
            !scratch.deleted.iter().any(|&d| d),
            "取消发生在合并之前，不得有 deleted 标记"
        );
        // 同一文本不取消时必须完整产出，证明检查点本身不改变结果。
        let expected = tokenizer.encode_ordinary_checked(&text).unwrap();
        assert_eq!(expected.len(), text.len() / 2);
    }

    #[test]
    fn test_fsm_utf8_properties() {
        // 我们不加载文件，直接手动模拟几个典型 Token 测试 FSM 算法
        //
        // R4-17：测试改用与 load 共用的 `fsm_props_of` —— 原先这里另抄一份
        // 计算逻辑，"前导字节区间修正"只改了 load 一份，测试继续按旧区间
        // 放行 C0/C1/F5–F7，属于"改了代码没改测试"的漂移形态。

        // 案例 1：纯英文，不悬空不提供
        let p1 = fsm_props_of(b"hello");
        assert_eq!(p1.provides, 0);
        assert_eq!(p1.hangs, 0);

        // 案例 2：汉字“中”的第一个字节 0xE4 (11100100)，需要 2 个后续字节
        let p2 = fsm_props_of(&[0xE4]);
        assert_eq!(p2.provides, 0);
        assert_eq!(p2.hangs, 2);

        // 案例 3：汉字“中”的后两个字节 0xB8 0xAD (10xxxxxx)，提供了 2 个延续字节
        let p3 = fsm_props_of(&[0xB8, 0xAD]);
        assert_eq!(p3.provides, 2);
        assert_eq!(p3.hangs, 0);

        // 案例 4：坏死重置（先来一个 3 字节头，但中间断了，又来一个 2 字节头）
        let p4 = fsm_props_of(&[0xE4, 0xC2]); // C2 是 11000010，悬空 1
        assert_eq!(p4.provides, 0);
        assert_eq!(p4.hangs, 1, "坏死恢复计算错误");

        // 案例 5（R4-17）：非法前导字节必须**不开启悬空**，否则 FSM 会把
        // overlong / 超范围序列当合法字符放行（"严格 UTF-8"名不副实）
        for b in [0xC0u8, 0xC1, 0xF5, 0xF6, 0xF7, 0x80, 0xFF] {
            assert_eq!(
                fsm_props_of(&[b]).hangs,
                0,
                "字节 {b:#04x} 不是合法 UTF-8 前导"
            );
        }
        // 合法边界值：C2 是最小合法 2 字节头，F4 是最大合法 4 字节头
        assert_eq!(fsm_props_of(&[0xC2]).hangs, 1);
        assert_eq!(fsm_props_of(&[0xF4]).hangs, 3);
    }

    // R4-17（第五轮补）：序列级断言 —— 评审点名的三个非法序列。
    //
    // 保证边界已收敛为“前导字节级”（见 utf8_lead_hangs 文档）：
    // - C0/C1 开头的 overlong 序列：非法前导**不开启悬空**，FSM 不再把
    //   它当“合法 2 字节字符”跟踪（旧实现 C0 会开 hangs=1，80 补齐后
    //   以“合法字符”身份通过掩码）；
    // - surrogate / 超范围标量：前导本身合法（ED/F4），计数层面被当作
    //   完整字符消费（hangs 归零）—— FSM **不拒绝**它们，与 docstring
    //   声明一致。本测试把该边界钉死：未来若升级为序列级校验，这里会
    //   显式失败提醒同步更新所有声明处，而不是静默漂移。
    #[test]
    fn r4_17_sequence_level_matches_leading_byte_contract() {
        // C0 80（overlong U+0000）：C0 非法前导 ⟹ 不开启悬空；
        // 80 是孤立延续字节，也不开启悬空 ⟹ (0, 0)
        let p = fsm_props_of(&[0xC0, 0x80]);
        assert_eq!(
            (p.provides, p.hangs),
            (0, 0),
            "C0 80 不得被当作合法 2 字节字符跟踪"
        );
        // C1 BF（overlong 上界）同理
        assert_eq!(fsm_props_of(&[0xC1, 0xBF]).hangs, 0);

        // ED A0 80（surrogate U+D800）：前导合法，计数层面消费完整（2→1→0）
        let s = fsm_props_of(&[0xED, 0xA0, 0x80]);
        assert_eq!(
            (s.provides, s.hangs),
            (0, 0),
            "surrogate 在计数层面被消费（FSM 不拒绝，已如实声明）"
        );

        // F4 90 80 80（> U+10FFFF）：同上（3→2→1→0）
        let o = fsm_props_of(&[0xF4, 0x90, 0x80, 0x80]);
        assert_eq!(
            (o.provides, o.hangs),
            (0, 0),
            "超范围标量在计数层面被消费（FSM 不拒绝，已如实声明）"
        );

        // 对照：合法序列同样消费完整（证明断言不是“凡多字节就拒绝”）
        assert_eq!(fsm_props_of(&[0xC2, 0xA2]).hangs, 0); // ¢ U+00A2
        assert_eq!(fsm_props_of("中".as_bytes()).hangs, 0);

        // 关键差异在“孤立前导是否开启悬空”：合法前导开，非法前导不开
        assert_eq!(fsm_props_of(&[0xED]).hangs, 2);
        assert_eq!(fsm_props_of(&[0xF4]).hangs, 3);
        assert_eq!(fsm_props_of(&[0xC0]).hangs, 0);
        assert_eq!(fsm_props_of(&[0xF5]).hangs, 0);
    }
}
