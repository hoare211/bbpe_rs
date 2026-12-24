// src/sampling.rs
//
// 轨 A 行级均匀随机采样核心（从 sample_corpus bin 抽取为库函数，供回归测试共用）。
//
// 设计要点（依据方案 §19.1 / 小黑板 2026-09-04（六）轨 A 参数规格）：
//   - **禁止取前 N 行**：语料按来源排序会引入严重偏置；必须全语料均匀随机。
//   - **行级而非字节级**：换行是预分词边界，行级采样不切词，保证语义完整。
//   - **固定种子**：splitmix64，同一 (seed, rate) 必得同一样本，实验可复现。
//   - **训练/held-out 互斥**：同一行先掷 held-out 骰子，命中则写入 held-out 且
//     绝不进入训练集，两者严格不相交。
//   - **嵌套性保证（F18，2026-09-07 夜修复）**：trng / hrng **每一行都消耗**，
//     与 held-out 是否命中、held-out 是否启用无关。⟹ 同一 seed 下
//     `rate₁ < rate₂` 的训练集**严格嵌套**（rate₁ ⊆ rate₂），且 held-out 集合
//     与 rate 无关。修复前 held-out 命中行会跳过 trng ⟹ 同 seed 不同配置的
//     样本互相独立，曾导致"嵌套对照"实验误判。
//   - **--max-bytes 与 rate 无关**：截断点只依赖累计字节数 ⟹ 嵌套性在截断下也保持。
//   - **两条流域分离（R12，2026-11-20 评审）**：held-out 流用 `domain_split_seed`
//     派生种子，`heldout_seed == seed` 时不再退化成逐行同步（训练集必空）。
//
// 本模块的正确性由 tests/track_a_test.rs 常驻守护（嵌套性/互斥性/held-out 稳定性）。

use std::io::{BufRead, Write};

/// held-out 流的域分离标签（R12，2026-11-20 评审）。
///
/// 原实现让两个 `SplitMix64` 分别直接使用 `seed` 与 `heldout_seed`，且每行同步
/// 推进。两者相等时 `u_train == u_held`，训练入选条件退化为
/// `heldout_rate <= u < rate`，(rate, heldout_rate) = (0.2, 0.2) 时训练集**必空**，
/// 而不是独立流应有的 `rate × (1 - heldout_rate)` ≈ 16%。这是配置层面完全合理、
/// 结果却灾难性错误的情形，必须从根上消掉，而不是靠文档警告。
///
/// 做法：held-out 流使用 `domain_split(heldout_seed)` 派生种子。**训练流保持
/// 原种子不变** —— 不启用 held-out 的绝大多数用法采样结果逐位不变；启用 held-out
/// 的配置会得到不同的 held-out 划分（一次性漂移，同配置仍完全可复现）。
const HELDOUT_STREAM_TAG: u64 = 0xD1B5_4A32_D192_ED03;

/// 把一个用户种子映射到带域标签的新种子（splitmix64 混合一次，避免简单异或
/// 在相邻种子上留下线性结构）。
pub fn domain_split_seed(user_seed: u64, tag: u64) -> u64 {
    let mut s = SplitMix64::new(user_seed ^ tag);
    s.next_u64()
}

/// held-out 流的实际种子（公开给测试/诊断，语义见 [`HELDOUT_STREAM_TAG`]）。
pub fn heldout_stream_seed(user_seed: u64) -> u64 {
    domain_split_seed(user_seed, HELDOUT_STREAM_TAG)
}

/// splitmix64：小而快的确定性 PRNG，同种子必然复现。
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// [0, 1) 均匀分布（53 位精度，足够 rate 判定使用）
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// 采样统计（供调用方打印 / 测试断言）。
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SampleStats {
    pub total_lines: u64,
    pub total_bytes: u64,
    pub train_lines: u64,
    pub train_bytes: u64,
    pub held_lines: u64,
    pub held_bytes: u64,
}

/// 采样参数（`sample_lines` 的配置，避免 8 个位置参数）。
/// A1(clean)：原先 8 个位置参数触发 clippy::too_many_arguments，
/// 且调用方（cli/train、cli/sample）只能靠位置记忆，易传错顺序。
#[derive(Debug, Clone, Copy)]
pub struct SampleParams {
    /// 训练集采样率 ∈ [0,1]
    pub rate: f64,
    /// 训练集采样 PRNG 种子
    pub seed: u64,
    /// held-out 采样率 ∈ [0,1]（0 = 不启用）
    pub heldout_rate: f64,
    /// held-out 采样 PRNG 种子（与 seed 独立）
    pub heldout_seed: u64,
    /// 累计读入字节上限（达到即停，行完整保留；0 不读取任何行）
    pub max_bytes: u64,
}

/// 行级均匀随机采样。
///
/// 语义（与 sample_corpus bin 的历史行为逐条一致，仅参数校验收紧）：
///   1. 每行先掷 `u_held`，若 `heldout_rate > 0 && u_held < heldout_rate`：
///      行写入 held_out（若提供）且**绝不**进入训练集；
///   2. 否则掷 `u_train`，`u_train < rate` 的行写入训练集；
///   3. 两个 rng 每行都推进（F18 嵌套性保证，见模块注释）；
///   4. 累计读入字节达到 `max_bytes` 时停止（行完整保留，不产生半行）。
///
/// 错误：rate 不在 [0,1]、`heldout_rate > 0` 但未提供 held_out writer 时返回
/// `InvalidInput`（后者旧行为是静默丢行——既不进训练集也不落盘，属配置错误）。
pub fn sample_lines<R, W>(
    reader: &mut R,
    train_out: &mut W,
    held_out: Option<&mut W>,
    p: SampleParams,
) -> std::io::Result<SampleStats>
where
    R: BufRead,
    W: Write,
{
    sample_lines_cancel(reader, train_out, held_out, p, None)
}

/// R6-1 P3 补遗：带取消令牌的采样。
///
/// 原 [`sample_lines`] 转调本函数（`cancel=None`），因此 CLI 与既有测试的
/// 行为逐位不变。绑定层把采样放进 worker 后，主线程信号泵置位令牌，
/// 本循环每 4096 行检查一次并提前退出 —— 200GB 语料的预读阶段也能被
/// Ctrl+C 停止，而不是等预读跑完才响应。
pub fn sample_lines_cancel<R, W>(
    reader: &mut R,
    train_out: &mut W,
    held_out: Option<&mut W>,
    p: SampleParams,
    cancel: Option<&crate::cancel::CancelToken>,
) -> std::io::Result<SampleStats>
where
    R: BufRead,
    W: Write,
{
    sample_lines_with_context(reader, train_out, held_out, p, cancel).map_err(|(_, err)| err)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SampleOperation {
    Validate,
    Cancel,
    Read,
    WriteTrain,
    WriteHeldout,
    FlushTrain,
    FlushHeldout,
}

pub(crate) fn sample_lines_with_context<R: BufRead, W: Write>(
    reader: &mut R,
    train_out: &mut W,
    mut held_out: Option<&mut W>,
    p: SampleParams,
    cancel: Option<&crate::cancel::CancelToken>,
) -> Result<SampleStats, (SampleOperation, std::io::Error)> {
    use SampleOperation::*;
    let invalid = |message: String| {
        (
            Validate,
            std::io::Error::new(std::io::ErrorKind::InvalidInput, message),
        )
    };
    let SampleParams {
        rate,
        seed,
        heldout_rate,
        heldout_seed,
        max_bytes,
    } = p;
    if !(0.0..=1.0).contains(&rate) {
        return Err(invalid(format!("rate 必须在 [0,1]，实际 {rate}")));
    }
    if !(0.0..=1.0).contains(&heldout_rate) {
        return Err(invalid(format!(
            "heldout_rate 必须在 [0,1]，实际 {heldout_rate}"
        )));
    }
    if heldout_rate > 0.0 && held_out.is_none() {
        return Err(invalid(
            "heldout_rate > 0 时必须提供 held-out 输出（否则命中行会被静默丢弃）".into(),
        ));
    }

    let check_cancel = || {
        if cancel.is_some_and(|c| c.is_cancelled()) {
            Err((
                Cancel,
                std::io::Error::new(std::io::ErrorKind::Interrupted, "采样被取消"),
            ))
        } else {
            Ok(())
        }
    };
    check_cancel()?;

    // R12：held-out 流走域分离种子，保证 `heldout_seed == seed` 时两条流仍独立。
    let mut trng = SplitMix64::new(seed);
    let mut hrng = SplitMix64::new(heldout_stream_seed(heldout_seed));
    let mut stats = SampleStats::default();
    let mut buf: Vec<u8> = Vec::with_capacity(1 << 16);

    while stats.total_bytes < max_bytes {
        buf.clear();
        let n = reader.read_until(b'\n', &mut buf).map_err(|e| (Read, e))?;
        if n == 0 {
            break;
        }
        stats.total_lines += 1;
        stats.total_bytes += n as u64;

        if stats.total_lines % 4096 == 0 {
            check_cancel()?;
        }

        // 关键：① 先掷 held-out —— 命中则绝不进入训练集，两者严格不相交；
        //       ② 两个 rng **每行都推进**（F18），否则 trng 序列会随 held-out
        //          命中情况漂移，同 seed 不同 rate 不再嵌套，标定实验会失真。
        let u_train = trng.next_f64();
        let u_held = hrng.next_f64();
        if heldout_rate > 0.0 && u_held < heldout_rate {
            stats.held_lines += 1;
            stats.held_bytes += n as u64;
            if let Some(w) = held_out.as_mut() {
                w.write_all(&buf).map_err(|e| (WriteHeldout, e))?;
            }
        } else if u_train < rate {
            stats.train_lines += 1;
            stats.train_bytes += n as u64;
            train_out.write_all(&buf).map_err(|e| (WriteTrain, e))?;
        }

        if stats.total_bytes >= max_bytes {
            break;
        }
    }
    train_out.flush().map_err(|e| (FlushTrain, e))?;
    if let Some(w) = held_out.as_mut() {
        w.flush().map_err(|e| (FlushHeldout, e))?;
    }
    check_cancel()?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cancel::{CancelReason, CancelToken};
    use std::io::BufReader;

    fn params() -> SampleParams {
        SampleParams {
            rate: 1.0,
            seed: 42,
            heldout_rate: 0.0,
            heldout_seed: 43,
            max_bytes: u64::MAX,
        }
    }

    #[test]
    fn r24_zero_and_positive_byte_budgets_preserve_whole_lines() {
        for (budget, expected) in [(0, 0), (1, 2), (2, 2), (3, 4)] {
            let mut input = std::io::Cursor::new(b"a\nb\n".as_slice());
            let mut train = Vec::new();
            let mut held = Vec::new();
            let stats = sample_lines(
                &mut input,
                &mut train,
                Some(&mut held),
                SampleParams {
                    max_bytes: budget,
                    ..params()
                },
            )
            .unwrap();
            assert_eq!(stats.total_bytes, expected);
            assert_eq!(input.position(), expected);
            assert_eq!(train.len() as u64, expected);
            assert_eq!(stats.train_lines, expected / 2);
            assert!(held.is_empty());
        }
    }

    #[test]
    fn r6_1_sampling_loop_honors_cancel_token() {
        let token = CancelToken::new();
        token.cancel(CancelReason::User);
        let text = "中文采样测试 abc\n".repeat(10_000);
        let mut input = BufReader::new(std::io::Cursor::new(text.into_bytes()));
        let mut out: Vec<u8> = Vec::new();
        let err = sample_lines_cancel(
            &mut input,
            &mut out,
            None::<&mut Vec<u8>>,
            params(),
            Some(&token),
        )
        .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::Interrupted);
    }

    /// R12（2026-11-20 评审）：`heldout_seed == seed` 是最容易被写出来的
    /// "两个种子填一样"配置。原实现下两条流逐行同步 ⟹ `u_train == u_held`，
    /// rate = heldout_rate = 0.2 时训练集**必空**。域分离后必须两边都非空。
    #[test]
    fn r12_equal_seeds_do_not_starve_training_set() {
        let text = "line\n".repeat(5_000);
        let mut train: Vec<u8> = Vec::new();
        let mut held: Vec<u8> = Vec::new();
        let s = sample_lines(
            &mut BufReader::new(std::io::Cursor::new(text.as_bytes())),
            &mut train,
            Some(&mut held),
            SampleParams {
                rate: 0.2,
                seed: 42,
                heldout_rate: 0.2,
                heldout_seed: 42,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        assert!(
            s.train_lines > 0,
            "相同种子不得让训练集必空（实际 {} 行）",
            s.train_lines
        );
        assert!(s.held_lines > 0, "held-out 必须采到行");
        // 采样率量级应接近独立流：训练 ~rate×(1-heldout)，held-out ~heldout
        assert!(s.train_lines < 5_000, "训练集不应接近全量");
        assert!(s.train_lines + s.held_lines <= s.total_lines);
    }

    /// R12：域分离后仍保持"同配置逐位可复现"，且 held-out 流与训练流互不相关。
    #[test]
    fn r12_streams_are_deterministic_and_independent() {
        assert_ne!(
            heldout_stream_seed(42),
            heldout_stream_seed(43),
            "相邻种子必须派生出不同流"
        );
        let text = "abc\n".repeat(2_000);
        let run = || {
            let mut train: Vec<u8> = Vec::new();
            let mut held: Vec<u8> = Vec::new();
            sample_lines(
                &mut BufReader::new(std::io::Cursor::new(text.as_bytes())),
                &mut train,
                Some(&mut held),
                SampleParams {
                    rate: 0.5,
                    seed: 42,
                    heldout_rate: 0.3,
                    heldout_seed: 7,
                    max_bytes: u64::MAX,
                },
            )
            .unwrap();
            (train, held)
        };
        let a = run();
        let b = run();
        assert_eq!(a, b, "同配置必须逐位可复现");
    }

    #[test]
    fn followup_unique_lines_are_disjoint_nested_and_proportional() {
        use std::collections::HashSet;
        let text: String = (0..20_000).map(|i| format!("line-{i}\n")).collect();
        for seed in [0, 7, 42] {
            let run = |rate| {
                let mut train = Vec::new();
                let mut held = Vec::new();
                sample_lines(
                    &mut std::io::Cursor::new(text.as_bytes()),
                    &mut train,
                    Some(&mut held),
                    SampleParams {
                        rate,
                        seed,
                        heldout_rate: 0.2,
                        heldout_seed: seed,
                        max_bytes: u64::MAX,
                    },
                )
                .unwrap();
                let lines = |data: Vec<u8>| -> HashSet<String> {
                    String::from_utf8(data)
                        .unwrap()
                        .lines()
                        .map(str::to_owned)
                        .collect()
                };
                (lines(train), lines(held))
            };
            let (small, held) = run(0.2);
            let (large, held_again) = run(0.5);
            assert!(small.is_disjoint(&held));
            assert!(small.is_subset(&large));
            assert_eq!(held, held_again);
            assert!((2800..3600).contains(&small.len()));
            assert!((3500..4500).contains(&held.len()));
        }
    }

    #[test]
    fn followup_cancel_during_flush_is_not_lost() {
        struct CancelWriter<'a>(&'a CancelToken);
        impl Write for CancelWriter<'_> {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                self.0.cancel(CancelReason::User);
                Ok(())
            }
        }
        for lines in [0, 32, 4095, 4096, 4097] {
            let token = CancelToken::new();
            let text = "a\n".repeat(lines);
            let err = sample_lines_cancel(
                &mut std::io::Cursor::new(text),
                &mut CancelWriter(&token),
                None,
                params(),
                Some(&token),
            )
            .unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::Interrupted);
        }
    }

    #[test]
    fn r6_1_matches_sample_lines_when_not_cancelled() {
        let text = "中文采样测试 abc\n".repeat(10_000);
        let mut a: Vec<u8> = Vec::new();
        let mut b: Vec<u8> = Vec::new();
        let s1 = sample_lines(
            &mut BufReader::new(std::io::Cursor::new(text.as_bytes())),
            &mut a,
            None::<&mut Vec<u8>>,
            params(),
        )
        .unwrap();
        let token = CancelToken::new();
        let s2 = sample_lines_cancel(
            &mut BufReader::new(std::io::Cursor::new(text.as_bytes())),
            &mut b,
            None::<&mut Vec<u8>>,
            params(),
            Some(&token),
        )
        .unwrap();
        assert_eq!(s1, s2);
        assert_eq!(a, b);
    }
}
