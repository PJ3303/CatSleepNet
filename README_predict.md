# MultiChannelSleepNet 预测指南

本指南将帮助您使用训练好的 MultiChannelSleepNet 模型进行睡眠阶段预测。

## 准备工作

### 1. 激活虚拟环境

使用 conda 激活 DiGCN 环境：

```bash
conda activate DiGCN
```

### 2. 准备模型文件

确保您有训练好的模型文件（.pkl 格式）。模型文件通常保存在 `Kfold_models/foldX/` 目录下，其中 X 是折数（0-9）。

例如：
```
Kfold_models/fold0/model.pkl
Kfold_models/fold1/model.pkl
...
Kfold_models/fold9/model.pkl
```

## 数据格式要求

模型需要特定格式的输入数据。根据模型配置，您可能需要提供以下数据：

### 1. 原始信号数据 (raw_data)

- 形状：(N, 3, 3000)
  - N：样本数量
  - 3：通道数量（默认使用 Fpz-Cz、Pz-Oz 和 EOG 三个通道）
  - 3000：每个通道的信号长度（对应 30 秒的 EEG 信号，采样率 100Hz）
- 数据类型：float32

### 2. 时频图像数据 (tf_data)

- 形状：(N, 3, 29, 128)
  - N：样本数量
  - 3：通道数量
  - 29：时间维度
  - 128：频率维度
- 数据类型：float32

## 使用预测脚本

### 1. 基本用法

运行预测脚本：

```bash
python predict.py
```

这将使用默认的模型文件（`Kfold_models/fold0/model.pkl`）和示例数据进行预测。

### 2. 自定义预测

如果您想使用自己的数据进行预测，可以修改 `predict.py` 文件中的 `example_predict()` 函数，或者创建一个新的脚本。

以下是使用自定义数据进行预测的示例代码：

```python
from predict import load_model, prepare_input_data, predict
import numpy as np

# 加载模型
model_path = './Kfold_models/fold0/model.pkl'
model, config = load_model(model_path)

# 加载您的自定义数据
# 假设您已经有了 raw_data 和 tf_data
# raw_data 形状：(N, 3, 3000)
# tf_data 形状：(N, 3, 29, 128)
raw_data = np.load('your_raw_data.npy')
tf_data = np.load('your_tf_data.npy')

# 准备输入数据
inputs = prepare_input_data(raw_data, tf_data, input_mode=config.input_mode)

# 进行预测
predictions, probabilities = predict(model, inputs, config)

# 处理预测结果
class_names = ['W', 'N1', 'N2', 'N3', 'REM']
for i in range(len(predictions)):
    print(f"样本 {i+1}:")
    print(f"  预测类别: {class_names[predictions[i]]}")
    print(f"  概率: {probabilities[i]}")
```

## 模型输入模式

模型支持三种输入模式：

1. **'both'**：同时使用原始信号和时频图像数据（默认）
2. **'raw'**：仅使用原始信号数据
3. **'tf'**：仅使用时频图像数据

您可以在 `args.py` 文件中修改 `input_mode` 参数，或者在预测时根据实际情况调整。

## 注意事项

1. 确保您的输入数据与模型训练时使用的数据具有相同的格式和预处理方式。
2. 如果您的数据没有经过预处理（如标准化），可能会影响预测结果。
3. 建议使用与训练时相同的预处理方法处理您的输入数据。

## 示例数据

预测脚本中包含了示例数据生成代码，您可以使用这些代码了解输入数据的格式。实际使用时，请替换为您自己的数据。

```python
# 生成示例 raw 数据，形状为 (1, 3, 3000)
example_raw = np.random.randn(1, 3, 3000).astype('float32')

# 生成示例 tf 数据，形状为 (1, 3, 29, 128)
example_tf = np.random.randn(1, 3, 29, 128).astype('float32')
```

## 联系信息

如果您在使用过程中遇到问题，请联系项目作者：

Yang Dai
Email: valar_d@163.com
