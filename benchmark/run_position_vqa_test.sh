#!/bin/bash
# 使用issaclab环境运行位置VQA测试

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# 首先激活conda环境
echo "激活issaclab conda环境..."
conda activate issaclab

# 检查是否成功激活
if [ $? -ne 0 ]; then
    echo "错误: 无法激活issaclab conda环境"
    echo "请确保conda环境issaclab存在"
    exit 1
fi

echo "使用issaclab环境运行测试..."

# 运行测试脚本
python "$REPO_ROOT/benchmark/test_position_vqa_video00210.py" --headless "$@"

exit $?
