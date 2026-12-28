
# CaT-SleepNet

**CaT-SleepNet** 是一个面向 **EEG–EOG 多模态睡眠分期（Sleep Stage Classification）** 的混合深度学习框架，结合了**双向交叉注意力（Bidirectional Cross-Attention）**、**预训练 Transformer 编解码**与 **XGBoost 分类器**，能够有效融合原始时域信号与短时傅里叶变换（STFT）时频特征。

## ✨ 核心特点

- **双流特征提取**：分别对原始 EEG/EOG 信号（1D-CNN）和时频图谱（线性投影 + GELU）进行域特定特征提取。
- **双向交叉注意力融合**：通过 `TF→Raw` 与 `Raw→TF` 双向注意力机制，自适应融合时域与频域互补信息。
- **分层 Transformer 建模**：
  - 通道级独立 Transformer：捕捉每个通道内部的时序依赖；
  - 全局 Transformer：建模多通道之间的生理关联与全局上下文。
- **XGBoost 分类器**：接收 Transformer 提取的特征向量，提升睡眠分期判别能力。

## 📊 实验结果

在三个公开数据集上进行 10 折交叉验证，分类准确率如下：

| Dataset | Accuracy |
| :--- | :---: |
| Sleep-EDF-20 | 88.5% |
| Sleep-EDF-78 | 86.8% |
| ISRUC-S3 | 84.0% |

## 📁 项目结构

```text
.
├── Kfold_trainer.py        # 10 折交叉验证训练主脚本
├── args.py                 # 参数配置
├── check_labels.py         # 标签检查工具
└── README_predict.md       # 推理/预测说明
