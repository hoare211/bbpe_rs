//! 单变量 A/B 基准开关。
//!
//! 目的：在**同一份二进制**里切换某个优化项的新/旧实现，其它项保持一致，
//! 从而把性能差异归因到唯一变量。不用 cargo feature：不同 feature 组合会改变
//! 代码布局与内联决策，引入与目标项无关的差异；运行时开关只多一次分支。
//!
//! 约定：环境变量 `BBPE_VARIANT_<NAME>=A` 表示使用**旧逻辑**（基线），
//! 未设置或任何其它值表示当前实现（B）。每个开关只读一次并缓存。
//!
//! 诊断/基准用途，不属于模型契约；生产构建不设置这些变量即为当前实现。
//!
//! ## 维护边界
//!
//! | 开关 | 未设置时（默认） | 置其它值时 | 维护状态 |
//! |---|---|---|---|
//! | `I1_DISPATCH` / `I1_MATCHER` | 新实现 | `A` = 旧分流 / 旧 matcher | 对照保留 |
//! | `T3A_REFILL` | 按需容量 top-K | `A` = 固定 K+1 容量逐项 push | 对照保留 |
//! | `T1A_DENSE` | 64 KiB 稠密字节表 | `A` = 哈希计数三趟扫描 | 对照保留 |
//! | `T1B_BUCKET` | 按桶扫描、不建哈希总表 | `A` = 先合并哈希总表再扫描 | 对照保留 |
//! | `I3A_OFFSETS` | 存活链推导偏移 | `A` = 逐字节偏移数组 | 对照保留 |
//! | `T4_HYSTERESIS` | arena 滞回 | `A` = 85% 水位即重建 | 对照保留；内存不足时可单独回退 |
//! | `T2_LOCAL` | 局部邻接更新 | `A` = 整词全扫描 | 对照保留；定位回归时单独使用 |
//! | `T3B_AGG` | 跨 Shard 聚合注入 | `A` = 逐 Shard 注入 | 对照保留；定位回归时单独使用 |
//! | `I7_PRETOK` | 合格输入分段并行预分词 | `A` = 整串预分词 | 对照保留 |
//! | `I4_EVICTION` | **A = 固定 200K 条/线程** | `B` = 字节预算 + 分代淘汰；`C` = 随机逐条淘汰（不推荐） | 默认为旧策略；B 供内存敏感场景 |
//! | `T4_FREEZE` | **A = 冻结轮整体重建** | `B` = 下标重映射（实测回退，不采纳） | 方向相反；仅对照 |
//! | `T3C` | **A = 全部 pair 入堆** | `B` = 跳过 `< min_frequency` 入堆（小幅收益，不设默认） | 方向相反；可选 |
//! | `T2_SNAP` | **A = 每词快照后局部更新** | `B` = 两遍扫描（更慢，不采纳） | 方向相反；仅对照 |
//! | `T1C_ALIVE` | **A = pass2/pass3 各自判活** | `B` = 存活位图（无可测收益，不采纳） | 方向相反；仅对照 |
//!
//! 约定：这些是**进程级诊断开关**，不是持久化的模型或运行时配置；值在进程内
//! 缓存一次，切换必须在启动新进程之前完成。`describe()` 的输出记入基准清单，
//! 用于事后核对"实际跑的是哪个变体"。旧实现只允许作为 A/B 对照维护，不得在
//! 生产默认路径上重新启用；删除某项旧实现前须确认对应的 A/B 结论已归档。
//! `cargo` 会把这些 bin 一并构建，但发布脚本（`scripts/release.sh` 的
//! `FULL_BINS`）不打包 `bench_ab` / `bench_attribution`。

use std::sync::OnceLock;

/// 每个开关各自的缓存。此前实现把 `static CELL: OnceLock` 写在 `flag()` 函数体内，
/// 所有开关**共享同一个** OnceLock：第一个被调用的开关读到的值会被后续所有开关复用
/// （§14 的"单独置 A"因此从未真正切换过目标项）。这里改为按开关名各自缓存。
macro_rules! variant_flag {
    ($name:literal) => {{
        static CELL: OnceLock<bool> = OnceLock::new();
        *CELL.get_or_init(|| std::env::var($name).as_deref() == Ok("A"))
    }};
}

/// I1-分流：`A` = 并行入口先物化全部任务再按阈值分流（旧逻辑）。
pub fn i1_dispatch_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_I1_DISPATCH")
}

/// I1-matcher：`A` = `matcher_for` 旧逻辑（无早退、总遍历模型侧全部 key）。
pub fn i1_matcher_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_I1_MATCHER")
}

/// T3a：`A` = `refill_heap` 旧逻辑（每项 push，超长即 pop，容量 K+1）。
pub fn t3a_refill_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_T3A_REFILL")
}

/// T1a：`A` = 初始 pair 统计旧逻辑（AHashMap 哈希计数 + 哈希判活）。
pub fn t1a_dense_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_T1A_DENSE")
}

/// I3a：`A` = BPE 工作区保留逐字节偏移数组（旧逻辑）。
pub fn i3a_offsets_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_I3A_OFFSETS")
}

/// T4：`A` = 现行 arena GC 策略（85% 水位即重建）；未设置时为滞回策略（B）。
pub fn t4_hysteresis_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_T4_HYSTERESIS")
}

/// T2：`A` = 现行全扫描 `apply_merge`（旧词全部边扣除 + 新词全部边加回）；
/// 未设置时为局部邻接更新（B）。
pub fn t2_local_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_T2_LOCAL")
}

/// T3b：`A` = 现行逐 Shard 注入（同一 pair 被多个 Shard 各更新/各 push 一次）；
/// 未设置时为轮级跨 Shard 聚合后注入（B）。
pub fn t3b_aggregate_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_T3B_AGG")
}

/// I4：**默认为现行策略**（固定 200K 条/线程，满了就丢弃新键）——大语料 A/B 显示
/// 分代淘汰用 −2.4% 吞吐换 −31% 峰值 RSS，按"稳定回退不采纳"规则不设为默认。
/// 设置 `BBPE_VARIANT_I4_EVICTION=B` 启用字节预算 + 分代淘汰，供内存敏感场景选用。
pub fn i4_eviction_legacy() -> bool {
    // A = 固定 200K 条（默认）；B = 分代整代清空；C = 分代 + 命中计数晋升 + 随机逐条淘汰
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| {
        !matches!(
            std::env::var("BBPE_VARIANT_I4_EVICTION").as_deref(),
            Ok("B") | Ok("C")
        )
    })
}

/// I4-C：命中 2 次才晋升、young 随机逐条淘汰（而非整代清空）。
pub fn i4_eviction_c() -> bool {
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| std::env::var("BBPE_VARIANT_I4_EVICTION").as_deref() == Ok("C"))
}

/// T4-freeze：**默认 = A（原路径：冻结轮整体重建倒排索引）**。§19.2 大语料 A/B 裁决
/// 重映射方案回退 +45%（arena 重建 15→51 轮），故不采纳。
/// 设置 `BBPE_VARIANT_T4_FREEZE=B` 才启用重映射实现（仅供对照）。
///
/// 注意：本开关与其它开关方向相反（其它开关未设置 = 新实现）。曾因默认值写反，
/// 导致 `805a29f`–`de368ba` 期间默认路径一直是被否决的重映射实现（merge 慢约 17%）。
pub fn t4_freeze_legacy() -> bool {
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| std::env::var("BBPE_VARIANT_T4_FREEZE").as_deref() != Ok("B"))
}

/// T3c：**默认 = A（现行：所有非零 pair 都入堆，含 < min_frequency）**。
/// §19.4 大语料 A/B 裁决"跳过 <m 入堆"收益 −1.2% 在噪声边缘，不设为默认。
/// 设置 `BBPE_VARIANT_T3C=B` 才启用跳过（仅供对照）。refill 仍覆盖全部正频次，
/// 终止原因判定不变。
///
/// 注意：本开关与大多数开关方向相反（未设置 = legacy）。曾因默认值写反，
/// 在 §19.9 修复 T4-freeze 默认值时漏掉本项，导致一次"生产数字"运行实际启用了 T3c。
pub fn t3c_legacy() -> bool {
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| std::env::var("BBPE_VARIANT_T3C").as_deref() != Ok("B"))
}

/// I7 并行预分词：`A` = 现行（主线程串行预分词收集全部 chunk，再并行 BPE）；
/// 未设置时（B）按安全切点（"\n 两侧均非空白"）把长文本分段，各段并行预分词+BPE。
pub fn i7_parallel_pretok_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_I7_PRETOK")
}

/// T2-snap：**默认 = A（现行：`apply_merge_local` 每个词 `to_vec()` 做旧词快照）**。
/// §19.3 实测两遍扫描（B）比快照版更慢（25.7 s vs 24.0 s），不采纳。
/// 设置 `BBPE_VARIANT_T2_SNAP=B` 才启用两遍扫描（仅供对照）。方向与大多数开关相反。
pub fn t2_snap_legacy() -> bool {
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| std::env::var("BBPE_VARIANT_T2_SNAP").as_deref() != Ok("B"))
}

/// T1c：**默认 = A（现行：pass2 与 pass3 各做一次完整判活扫描）**。
/// §19.5 实测存活位图（B）在阶段 2 无可测收益（−0.2%），不采纳。
/// 设置 `BBPE_VARIANT_T1C_ALIVE=B` 才启用位图（仅供对照）。方向与大多数开关相反。
pub fn t1c_alive_bitmap_legacy() -> bool {
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| std::env::var("BBPE_VARIANT_T1C_ALIVE").as_deref() != Ok("B"))
}

/// T1b：`A` = 现行（先把 256 个词频桶合并为 `word_freqs` 总表，再做三趟扫描）；
/// 未设置时（B）直接按桶做三趟扫描，不建总表。
pub fn t1b_bucket_scan_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_T1B_BUCKET")
}

/// 返回当前生效的变体描述，供基准输出记录。
pub fn describe() -> String {
    format!(
        concat!(
            "i1_dispatch={} i1_matcher={} t3a_refill={} t1a_dense={} i3a_offsets={} ",
            "t4_hysteresis={} t2_local={} t3b_agg={} i4_evict={} t4_freeze={} t3c={} ",
            "i7_pretok={} t2_snap={} t1c_alive={} t1b_bucket={} ",
            "i3b_byte_table={} s21_merge_item={} s21_short_chunk={} ",
            "s21_single_hit={} s21_py_short={}"
        ),
        on_off(i1_dispatch_legacy()),
        on_off(i1_matcher_legacy()),
        on_off(t3a_refill_legacy()),
        on_off(t1a_dense_legacy()),
        on_off(i3a_offsets_legacy()),
        on_off(t4_hysteresis_legacy()),
        on_off(t2_local_legacy()),
        on_off(t3b_aggregate_legacy()),
        if i4_eviction_legacy() {
            "A(legacy)"
        } else if i4_eviction_c() {
            "C"
        } else {
            "B(current)"
        },
        if t4_freeze_legacy() {
            "A(rebuild,default)"
        } else {
            "B(remap)"
        },
        if t3c_legacy() {
            "A(all-push,default)"
        } else {
            "B(skip-below-m)"
        },
        on_off(i7_parallel_pretok_legacy()),
        if t2_snap_legacy() {
            "A(snapshot,default)"
        } else {
            "B(two-pass)"
        },
        if t1c_alive_bitmap_legacy() {
            "A(rescan,default)"
        } else {
            "B(bitmap)"
        },
        on_off(t1b_bucket_scan_legacy()),
        on_off(i3b_byte_table_legacy()),
        on_off(s21_merge_item_wide_legacy()),
        on_off(s21_short_chunk_legacy()),
        on_off(s21_single_hit_legacy()),
        on_off(s21_py_short_path_legacy()),
    )
}

fn on_off(legacy: bool) -> &'static str {
    if legacy { "A(legacy)" } else { "B(current)" }
}

// ---------- §21 外部建议复核后保留的对照开关 ----------
//
// 约定同上：置 `A` 走复核前的实现，未设置走采纳的实现（默认）。复核中未采纳的
// 候选（I3c 无候选快退、pair 直接映射缓存）已删除代码，结论与数据见文档 §21.5。
//
// | 开关 | 未设置时（默认） | 置 `A` 时 |
// |---|---|---|
// | `I3B_BYTE_TABLE` | 基础字节对查 65536 格直接表 | 一律查 `merges_fast` 哈希表 |
// | `S21_MERGE_ITEM` | 16 B 堆项（4 × u32） | 24 B 堆项（`i32 + usize + i32 + i32`） |
// | `S21_SHORT_CHUNK` | ≤ 64 字节的 chunk 用栈上工作区 | 一律用线程局部通用工作区 |
// | `S21_SINGLE_HIT` | 加载期自验证的单 token 直命中表 | 不建表 |
// | `S21_PY_SHORT` | Python 短文本借用 `&str` 同步执行 | owned 文本 + CancelToken 统一执行器 |

/// I3b：`A` = 基础字节对也查 `merges_fast`（复核前实现）。
pub fn i3b_byte_table_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_I3B_BYTE_TABLE")
}

/// `A` = `MergeItem` 保持 `i32 + usize + i32 + i32`（24 B，复核前布局）。
pub fn s21_merge_item_wide_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_S21_MERGE_ITEM")
}

/// `A` = 短 chunk 也走通用工作区（复核前实现）。
pub fn s21_short_chunk_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_S21_SHORT_CHUNK")
}

/// `A` = 不建"单 token 直命中"表（复核前实现）。
pub fn s21_single_hit_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_S21_SINGLE_HIT")
}

/// `A` = Python 短文本仍走 owned + CancelToken 统一执行器（复核前实现）。
pub fn s21_py_short_path_legacy() -> bool {
    variant_flag!("BBPE_VARIANT_S21_PY_SHORT")
}

/// 置 `BBPE_S21_NO_MEMO=1` 时关闭 chunk memo（仅用于 §21 的纯合并核心微基准：
/// 让每次迭代都真正执行合并，而不是命中上一轮的缓存）。不是 A/B 开关，
/// 不改变任何输出。
pub fn s21_memo_disabled() -> bool {
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| std::env::var("BBPE_S21_NO_MEMO").as_deref() == Ok("1"))
}

#[cfg(test)]
mod tests {
    //! 回归：开关缓存曾错误地跨开关共享（同一个 OnceLock），导致"单独置 A"从未生效。
    use super::*;

    #[test]
    fn switches_are_independent() {
        // 子进程里设置单个变量，验证只有目标开关相对默认值翻转。
        // 大多数开关置 "A" 翻转（默认为 false）；T4-freeze 默认 true，置 "B" 翻转。
        for (env, value, target) in [
            ("BBPE_VARIANT_I1_DISPATCH", "A", "i1_dispatch_legacy"),
            ("BBPE_VARIANT_I1_MATCHER", "A", "i1_matcher_legacy"),
            ("BBPE_VARIANT_T3A_REFILL", "A", "t3a_refill_legacy"),
            ("BBPE_VARIANT_T1A_DENSE", "A", "t1a_dense_legacy"),
            ("BBPE_VARIANT_I3A_OFFSETS", "A", "i3a_offsets_legacy"),
            ("BBPE_VARIANT_T4_HYSTERESIS", "A", "t4_hysteresis_legacy"),
            ("BBPE_VARIANT_T3B_AGG", "A", "t3b_aggregate_legacy"),
            ("BBPE_VARIANT_T4_FREEZE", "B", "t4_freeze_legacy"),
            ("BBPE_VARIANT_T3C", "B", "t3c_legacy"),
            ("BBPE_VARIANT_I7_PRETOK", "A", "i7_parallel_pretok_legacy"),
            ("BBPE_VARIANT_T2_SNAP", "B", "t2_snap_legacy"),
            ("BBPE_VARIANT_T1C_ALIVE", "B", "t1c_alive_bitmap_legacy"),
            ("BBPE_VARIANT_T1B_BUCKET", "A", "t1b_bucket_scan_legacy"),
            ("BBPE_VARIANT_I3B_BYTE_TABLE", "A", "i3b_byte_table_legacy"),
            (
                "BBPE_VARIANT_S21_MERGE_ITEM",
                "A",
                "s21_merge_item_wide_legacy",
            ),
            (
                "BBPE_VARIANT_S21_SHORT_CHUNK",
                "A",
                "s21_short_chunk_legacy",
            ),
            ("BBPE_VARIANT_S21_SINGLE_HIT", "A", "s21_single_hit_legacy"),
            ("BBPE_VARIANT_S21_PY_SHORT", "A", "s21_py_short_path_legacy"),
        ] {
            let exe = std::env::current_exe().unwrap();
            let out = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "bench_variant::tests::child_probe",
                    "--nocapture",
                ])
                .env(env, value)
                .env("BBPE_PROBE_EXPECT", target)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stdout.contains("PROBE_OK"),
                "{env}: 子进程未报告 PROBE_OK\n{stdout}\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn child_probe() {
        let Ok(expect) = std::env::var("BBPE_PROBE_EXPECT") else {
            return;
        };
        let all = [
            ("i1_dispatch_legacy", i1_dispatch_legacy()),
            ("i1_matcher_legacy", i1_matcher_legacy()),
            ("t3a_refill_legacy", t3a_refill_legacy()),
            ("t1a_dense_legacy", t1a_dense_legacy()),
            ("i3a_offsets_legacy", i3a_offsets_legacy()),
            ("t4_hysteresis_legacy", t4_hysteresis_legacy()),
            ("t3b_aggregate_legacy", t3b_aggregate_legacy()),
            ("t4_freeze_legacy", t4_freeze_legacy()),
            ("t3c_legacy", t3c_legacy()),
            ("i7_parallel_pretok_legacy", i7_parallel_pretok_legacy()),
            ("t2_snap_legacy", t2_snap_legacy()),
            ("t1c_alive_bitmap_legacy", t1c_alive_bitmap_legacy()),
            ("t1b_bucket_scan_legacy", t1b_bucket_scan_legacy()),
            ("i3b_byte_table_legacy", i3b_byte_table_legacy()),
            ("s21_merge_item_wide_legacy", s21_merge_item_wide_legacy()),
            ("s21_short_chunk_legacy", s21_short_chunk_legacy()),
            ("s21_single_hit_legacy", s21_single_hit_legacy()),
            ("s21_py_short_path_legacy", s21_py_short_path_legacy()),
        ];
        // 开关默认值（未设置环境变量时）：除 T4-freeze 外均为 false；T4-freeze 默认 true。
        // 判断"相对默认值是否翻转"，暴露"第一个调用污染其余"的共享缓存问题。
        let defaults = [
            false, false, false, false, false, false, false, true, true, false, true, true, false,
            false, false, false, false, false,
        ];
        let flipped: Vec<&str> = all
            .iter()
            .zip(defaults.iter())
            .filter(|((_, v), d)| *v != **d)
            .map(|((n, _), _)| *n)
            .collect();
        assert_eq!(
            flipped,
            vec![expect.as_str()],
            "只有目标开关应相对默认值翻转"
        );
        println!("PROBE_OK");
    }
}

#[cfg(test)]
mod default_env_tests {
    //! §17.3：常规运行不设置任何变量时的实际变体必须与最终方案一致。
    use super::*;

    fn probe(envs: &[(&str, &str)]) -> String {
        let exe = std::env::current_exe().unwrap();
        let mut cmd = std::process::Command::new(exe);
        cmd.args([
            "--exact",
            "bench_variant::default_env_tests::child_describe",
            "--nocapture",
        ])
        .env_remove("BBPE_DIAG");
        for k in [
            "BBPE_VARIANT_I1_DISPATCH",
            "BBPE_VARIANT_I1_MATCHER",
            "BBPE_VARIANT_T3A_REFILL",
            "BBPE_VARIANT_T1A_DENSE",
            "BBPE_VARIANT_I3A_OFFSETS",
            "BBPE_VARIANT_T4_HYSTERESIS",
            "BBPE_VARIANT_T2_LOCAL",
            "BBPE_VARIANT_T3B_AGG",
            "BBPE_VARIANT_I4_EVICTION",
            "BBPE_VARIANT_T4_FREEZE",
            "BBPE_VARIANT_T3C",
            "BBPE_VARIANT_I7_PRETOK",
            "BBPE_VARIANT_T2_SNAP",
            "BBPE_VARIANT_T1C_ALIVE",
            "BBPE_VARIANT_T1B_BUCKET",
            "BBPE_VARIANT_I3B_BYTE_TABLE",
            "BBPE_VARIANT_S21_MERGE_ITEM",
            "BBPE_VARIANT_S21_SHORT_CHUNK",
            "BBPE_VARIANT_S21_SINGLE_HIT",
            "BBPE_VARIANT_S21_PY_SHORT",
        ] {
            cmd.env_remove(k);
        }
        for (k, v) in envs {
            cmd.env(k, v);
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .find(|l| l.starts_with("DESC "))
            .unwrap()[5..]
            .to_string()
    }

    #[test]
    fn child_describe() {
        if std::env::var_os("BBPE_PROBE_DESC").is_none() {
            return;
        }
        println!("DESC {}", describe());
    }

    /// 裁决表：(开关, 文档裁决是否采纳为默认, legacy 的期望默认值)。
    /// 任何"裁决不采纳但默认仍是新实现"的组合在此立即失败（§19.9 事故的防线）。
    #[test]
    fn defaults_match_documented_verdicts() {
        // (describe() 中的标签前缀, 文档裁决是否采纳为新实现默认)
        let table = [
            ("i1_dispatch", true),
            ("i1_matcher", true),
            ("t3a_refill", true),
            ("t1a_dense", true),
            ("i3a_offsets", true),
            ("t4_hysteresis", true),
            ("t2_local", true),
            ("t3b_agg", true),
            ("i4_evict", false),       // A 固定缓存为默认
            ("t4_freeze", false),      // §19.2 不采纳
            ("t3c", false),            // §19.4 不设默认
            ("i7_pretok", true),       // §19.1 采纳
            ("t2_snap", false),        // §19.3 不采纳
            ("t1c_alive", false),      // §19.5 不采纳
            ("t1b_bucket", true),      // §19.7 采纳
            ("i3b_byte_table", true),  // §21.5 采纳
            ("s21_merge_item", true),  // §21.5 采纳
            ("s21_short_chunk", true), // §21.5 采纳
            ("s21_single_hit", true),  // §21.5 采纳
            ("s21_py_short", true),    // §21.5 采纳
        ];
        let d = probe(&[("BBPE_PROBE_DESC", "1")]);
        for (label, adopted) in table {
            let tok = d
                .split(' ')
                .find(|t| t.starts_with(&format!("{label}=")))
                .unwrap_or_else(|| panic!("describe() 缺少 {label}"));
            // 标签形如 "<name>=A(...)" / "<name>=B(...)"，取 "=" 后首字符
            let is_new = tok.split('=').nth(1).and_then(|r| r.chars().next()) == Some('B');
            assert_eq!(
                is_new, adopted,
                "{label}: 文档裁决采纳={adopted}，但默认环境该项为 {tok}（完整：{d}）"
            );
        }
    }

    #[test]
    fn default_env_matches_final_plan() {
        let d = probe(&[("BBPE_PROBE_DESC", "1")]);
        for want in [
            "i1_dispatch=B(current)",
            "i1_matcher=B(current)",
            "t3a_refill=B(current)",
            "t1a_dense=B(current)",
            "i3a_offsets=B(current)",
            "t4_hysteresis=B(current)",
            "t2_local=B(current)",
            "t3b_agg=B(current)",
            "i4_evict=A(legacy)",
            "t4_freeze=A(rebuild,default)",
            "t3c=A(all-push,default)",
            "i7_pretok=B(current)",
            "t2_snap=A(snapshot,default)",
            "t1c_alive=A(rescan,default)",
            "t1b_bucket=B(current)",
            "i3b_byte_table=B(current)",
            "s21_merge_item=B(current)",
            "s21_short_chunk=B(current)",
            "s21_single_hit=B(current)",
            "s21_py_short=B(current)",
        ] {
            assert!(d.contains(want), "默认变体缺少 {want}\n实际：{d}");
        }
    }

    #[test]
    fn single_switch_only_flips_target() {
        for (k, v, want_on) in [
            ("BBPE_VARIANT_T4_HYSTERESIS", "A", "t4_hysteresis=A(legacy)"),
            ("BBPE_VARIANT_T2_LOCAL", "A", "t2_local=A(legacy)"),
            ("BBPE_VARIANT_T3B_AGG", "A", "t3b_agg=A(legacy)"),
            ("BBPE_VARIANT_I4_EVICTION", "B", "i4_evict=B(current)"),
        ] {
            let env = format!("{k}={v}");
            let d = probe(&[("BBPE_PROBE_DESC", "1"), (k, v)]);
            assert!(d.contains(want_on), "{env}: 期望 {want_on}\n实际：{d}");
            // 其它开关保持默认（按 token 精确比较，避免前缀误匹配）
            let flipped = [
                "t4_hysteresis=A(legacy)",
                "t2_local=A(legacy)",
                "t3b_agg=A(legacy)",
                "i4_evict=B(current)",
            ];
            for wrong in flipped {
                if wrong != want_on {
                    assert!(
                        !d.split(' ').any(|t| t == wrong),
                        "{env}: {wrong} 不应被翻转\n{d}"
                    );
                }
            }
        }
    }
}
