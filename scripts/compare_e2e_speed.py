# scripts/compare_e2e_speed.py
#
# ⚠️ **当前无法运行**（2026-10-07 整理时发现，此前一直放在 tests/ 下被误认为
#    有效测试，实际必然 ImportError）：
#
# 1. 它 `from bbpe.trainer import BBPETrainer` / `from bbpe.corpus_reader import ...`，
#    而仓库根目录**不存在 `bbpe/` 包** —— 纯 Python 基线实现早已被 Rust 版取代，
#    因此"纯 Python vs Rust"的对照已无对照物。
# 2. `import bbpe_rs` 路径也不对：maturin 把扩展装在 `bbpe_tokenizer.bbpe_rs`。
# 3. 还额外依赖 `loguru`（非本项目依赖）。
#
# 因此把它从 `tests/` 移到 `scripts/`：它是一个**历史对照脚本**而非测试，
# 放在 tests/ 下会被 pytest/unittest 收集并必然失败。若将来要恢复该对照，
# 需要先重新实现纯 Python 基线（或改与 HF `tokenizers` 对照，见
# run_pipeline_hf.py），并修正上述导入。
# compare_e2e_speed.py
import time
import os
from loguru import logger

# 纯 Python 模块
from bbpe.trainer import BBPETrainer as PyTrainer
from bbpe.corpus_reader import JsonlFileReader as PyJsonlReader

# Rust 模块
import bbpe_rs

def main():
    JSONL_PATH = "data/pretrain_t2t_mini.jsonl"
    VOCAB_SIZE = 1000
    os.makedirs("output", exist_ok=True)
    
    if not os.path.exists(JSONL_PATH):
        logger.error(f"请确保存在数据文件: {JSONL_PATH}")
        return

    logger.info("*" * 60)
    logger.info("💥 BBPE 世纪对决：纯 Python 版 vs 底层 Rust C-API 版 💥")
    logger.info("*" * 60)

    # ==========================================
    # 对决 A：纯 Python 实现
    # ==========================================
    logger.info("\n>>> 启动 [纯 Python] 流水线 (多进程 MapReduce + JSON解析)...")
    py_reader = PyJsonlReader(JSONL_PATH, text_key="text")
    py_trainer = PyTrainer(num_shards=4, use_hf_mapping=False)
    
    start_time = time.time()
    py_trainer.train(py_reader, vocab_size=VOCAB_SIZE)
    py_trainer.save("output/py_e2e_model")
    py_cost = time.time() - start_time
    logger.info(f"🐢 [纯 Python] 训练耗时: {py_cost:.4f} 秒")


    # ==========================================
    # 对决 B：Rust 扩展实现
    # ==========================================
    logger.info("\n>>> 启动 [Rust PyO3] 流水线 (避开 GIL + 底层流式读取)...")
    bbpe_rs.init_rust_logger() # 开启 Rust 的底层日志
    
    # 使用刚用 Rust 写的跨语言封装
    rs_reader = bbpe_rs.JsonlFileReader(JSONL_PATH, text_key="text")
    rs_trainer = bbpe_rs.BBPETrainer()
    
    start_time = time.time()
    rs_trainer.train(rs_reader, vocab_size=VOCAB_SIZE, num_shards=4)
    rs_trainer.save("output/rs_e2e_model.json")
    rs_cost = time.time() - start_time
    logger.info(f"🚀 [Rust PyO3] 训练耗时: {rs_cost:.4f} 秒")


    # ==========================================
    # 结果与一致性校验
    # ==========================================
    speedup = py_cost / rs_cost if rs_cost > 0 else float('inf')
    logger.success(f"\n🏆 结论: Rust 版本比纯 Python 版本快了 {speedup:.2f} 倍！！！")

    # 验证底层状态 100% 同构
    import json
    with open("output/py_e2e_model/merges.json") as f: py_merges = json.load(f)
    with open("output/rs_e2e_model.json") as f: rs_merges = json.load(f)["merges"]
    
    assert py_merges == rs_merges, "天哪，字典对不上了！(如果有错请检查环境)"
    logger.success("✅ 逻辑一致性：两边的算法学出来的 Merge 规则完全一致 (字典校验通过)！")

if __name__ == "__main__":
    main()