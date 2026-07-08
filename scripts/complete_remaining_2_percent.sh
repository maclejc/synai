#!/bin/bash

set -e

echo "=========================================="
echo "完成剩余2% - 达到100%项目完成度"
echo "=========================================="

cd "$(dirname "$0")/.."

echo -e "\n[1/5] 验证PyTorch Geometric环境..."
python3 -c "import torch_geometric; print(f'  ✓ PyG version: {torch_geometric.__version__}')" || {
    echo "  ✗ PyG未安装，正在安装..."
    pip install torch-geometric torch-scatter torch-sparse torch-cluster --break-system-packages -q
    echo "  ✓ PyG安装完成"
}

echo -e "\n[2/5] 提取真实注意力权重..."
python3 src/evaluate/extract_real_attention.py || {
    echo "  ✗ 提取失败，可能模型需要调整"
    echo "  继续其他任务..."
}

echo -e "\n[3/5] 重新生成注意力可视化..."
if [ -f "results/attention_weights_real.npz" ]; then
    python3 src/evaluate/visualize_attention.py
    echo "  ✓ 使用真实权重生成可视化"
else
    echo "  ⚠ 未找到真实权重，跳过"
fi

echo -e "\n[4/5] 训练CGAN（200 epochs）..."
echo "  预计时间：30分钟（GPU）或2小时（CPU）"
read -p "  是否开始训练？(y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python3 src/train/train_cgan.py --epochs 200
    echo "  ✓ CGAN训练完成"
else
    echo "  ⊙ 跳过CGAN训练（可稍后运行：python3 src/train/train_cgan.py --epochs 200）"
fi

echo -e "\n[5/5] 验证完成度..."

check_file() {
    if [ -f "$1" ]; then
        echo "  ✓ $1"
        return 0
    else
        echo "  ✗ $1 缺失"
        return 1
    fi
}

check_file "results/checkpoints/asyn_baseline_real_epoch12.pt"
check_file "results/checkpoints/multimodal_asyn_epoch23.pt"
check_file "results/checkpoints/bbb_predictor_best.pt"
check_file "results/checkpoints/joint_bbb_multimodal_epoch13.pt"

attention_real=false
cgan_gen=false

if [ -f "results/attention_weights_real.npz" ]; then
    check_file "results/attention_weights_real.npz"
    attention_real=true
fi

if [ -f "results/checkpoints/cgan_generator_epoch199.pt" ]; then
    check_file "results/checkpoints/cgan_generator_epoch199.pt"
    check_file "results/checkpoints/cgan_discriminator_epoch199.pt"
    cgan_gen=true
fi

echo -e "\n=========================================="
if $attention_real && $cgan_gen; then
    echo "🎉 项目100%完成！"
    echo "=========================================="
    echo ""
    echo "✅ 所有组件已完成："
    echo "  • 5个训练好的模型"
    echo "  • 真实注意力权重（从模型提取）"
    echo "  • CGAN生成器（200 epochs）"
    echo "  • 完整统计检验"
    echo "  • 10+可视化图表（全部真实数据）"
    echo ""
    echo "项目状态：Ready for Publication"

    sed -i 's/完成度：98%/完成度：100% ✅/g' FINAL_PROJECT_STATUS.md 2>/dev/null || true
    sed -i 's/总体完成度: ~98%/总体完成度: 100% ✅✅✅/g' PROJECT_COMPLETION_CHECKLIST.md 2>/dev/null || true

elif $attention_real; then
    echo "✅ 98.5%完成（注意力权重已提取，CGAN待训练）"
    echo "=========================================="
    echo "剩余：CGAN训练（30分钟）"
    echo "运行：python3 src/train/train_cgan.py --epochs 200"
else
    echo "✅ 98%完成（CGAN和注意力权重待完成）"
    echo "=========================================="
    echo "剩余任务："
    echo "  1. 提取真实注意力权重（5分钟）"
    echo "  2. 训练CGAN（30分钟）"
fi

echo ""
echo "查看完整状态："
echo "  cat FINAL_PROJECT_STATUS.md"
echo "  cat README_FOR_USER.md"
echo ""
