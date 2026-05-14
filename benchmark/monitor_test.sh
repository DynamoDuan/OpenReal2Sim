#!/bin/bash
# 监控位置VQA测试进度

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TEST_PID=$1
LOG_FILE="/tmp/position_vqa_test_output.log"
RESULTS_FILE="$SCRIPT_DIR/output/video_00210/position_vqa_test_results.json"
QUESTIONS_FILE="$SCRIPT_DIR/output/video_00210/position_vqa_questions.txt"

echo "监控测试进程 $TEST_PID..."
echo "日志文件: $LOG_FILE"
echo "结果文件: $RESULTS_FILE"

# 等待进程完成
while kill -0 $TEST_PID 2>/dev/null; do
    sleep 5
    echo "[$(date '+%H:%M:%S')] 测试仍在运行... 最新日志:"
    tail -3 "$LOG_FILE" 2>/dev/null || echo "日志文件尚未生成"
    echo "---"
done

echo "[$(date '+%H:%M:%S')] 测试完成！"

# 显示最终结果
echo ""
echo "="*60
echo "测试结果总结"
echo "="*60

if [ -f "$RESULTS_FILE" ]; then
    echo "✓ 结果文件已生成: $RESULTS_FILE"

    # 提取关键信息
    python3 -c "
import json
with open('$RESULTS_FILE', 'r') as f:
    data = json.load(f)

print(f'测试状态: {'通过' if data.get(\"test_summary\", {}).get(\"test_passed\", False) else \"失败\"}')
print(f'测试问题���: {data.get(\"test_summary\", {}).get(\"total_questions_tested\", 0)}')
print(f'可用物体数: {data.get(\"test_summary\", {}).get(\"available_objects_count\", 0)}')

if data.get('best_question'):
    print(f'最佳问题: {data[\"best_question\"][\"obj1\"]} vs {data[\"best_question\"][\"obj2\"]}')
    print(f'最佳问题分数: {data[\"best_question\"][\"score\"]:.3f}')

if data.get('best_question_result'):
    print(f'最佳问题答案: {data[\"best_question_result\"][\"answer_text\"]}')
"
else
    echo "✗ 结果文件未生成，检查日志文件"
    tail -20 "$LOG_FILE"
fi

echo ""
echo "详细问题列表保存在: $QUESTIONS_FILE"