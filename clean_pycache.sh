#!/bin/bash
set -euo pipefail

# 获取当前脚本所在的目录
# 这种方法可以可靠地处理符号链接和各种调用方式
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)

# 在脚本所在目录中查找并删除所有名为 "__pycache__" 的目录
# -type d 表示只查找目录
# -name "__pycache__" 表示查找名称为 "__pycache__" 的目录
# -exec rm -r {} + 是一种高效的删除方式，它会将找到的路径附加到 rm -r 命令的末尾
find "$SCRIPT_DIR" -type d -name "__pycache__" -exec rm -r {} +

# 输出完成信息
echo "所有 “__pycache__” 目录已成功删除。"
