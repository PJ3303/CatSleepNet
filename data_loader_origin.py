import os
from pathlib import Path  
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

from args import Config  

def data_generator(path_labels, path_tf_dataset, path_raw_dataset, augment=False):  # Set augment to False by default
    config = Config()

    # 确保路径是 Path 对象（兼容 Linux/Windows）
    path_labels = Path(path_labels) if not isinstance(path_labels, Path) else path_labels
    path_tf_dataset = Path(path_tf_dataset) if not isinstance(path_tf_dataset, Path) else path_tf_dataset
    path_raw_dataset = Path(path_raw_dataset) if not isinstance(path_raw_dataset, Path) else path_raw_dataset

    # 加载标签（使用 pathlib 拼接路径）
    label_files = sorted(path_labels.glob("*.npy"))  # 直接获取 .npy 文件列表
    labels = []
    for f in label_files:
        labels.append(np.load(f))  # Path 对象可直接用于 np.load
    labels = np.concatenate(labels, axis=0)
    labels = torch.from_numpy(labels).long()

    # 加载 TF 特征（使用 pathlib 拼接路径）
    tf_FpzCz = np.load(path_tf_dataset / 'TF_F3_mean_std.npy').astype('float32')
    tf_PzOz = np.load(path_tf_dataset / 'TF_F4_mean_std.npy').astype('float32')
    tf_EOG = np.load(path_tf_dataset / 'TF_EOG_mean_std.npy').astype('float32')
    dataset_tf = np.stack([tf_FpzCz, tf_PzOz, tf_EOG], axis=1)  # (N, 3, 29, 128)

    # 加载 Raw 原始信号
    raw_FpzCz = np.load(path_raw_dataset / 'raw_F3_mean_std.npy').astype('float32')
    raw_PzOz = np.load(path_raw_dataset / 'raw_F4_mean_std.npy').astype('float32')
    raw_EOG = np.load(path_raw_dataset / 'raw_EOG_mean_std.npy').astype('float32')
    dataset_raw = np.stack([raw_FpzCz, raw_PzOz, raw_EOG], axis=1)  # (N, 3, 3000)

    # 对齐数据长度
    min_len = min(len(dataset_tf), len(dataset_raw), len(labels))
    dataset_tf = torch.from_numpy(dataset_tf[:min_len])
    dataset_raw = torch.from_numpy(dataset_raw[:min_len])
    labels = labels[:min_len]

    print('TF dataset shape:', dataset_tf.shape)
    print('Raw dataset shape:', dataset_raw.shape)
    print('Labels shape:', labels.shape)

    # 划分验证集
    raw_train_test, raw_val, tf_train_test, tf_val, y_train_test, y_val = train_test_split(
        dataset_raw, dataset_tf, labels,
        test_size=1 / (config.num_fold + 1),
        random_state=0,
        stratify=labels
    )

    # 创建验证集 DataLoader
    val_set = TensorDataset(raw_val, tf_val, y_val)
    val_loader = DataLoader(
        val_set, 
        batch_size=config.batch_size, 
        shuffle=False,
        pin_memory=True  # 加速 GPU 传输
    )

    return raw_train_test, tf_train_test, y_train_test, val_loader
