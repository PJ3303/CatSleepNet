import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler

def concat_channel_data(channel_dir, sample_length=3000):
    file_list = sorted([f for f in os.listdir(channel_dir) if f.endswith('.npy')])
    if len(file_list) == 0:
        raise ValueError(f"未找到文件于: {channel_dir}")

    full_sequence = []
    for fname in tqdm(file_list, desc=f"读取中: {channel_dir}"):
        fpath = os.path.join(channel_dir, fname)
        data = np.load(fpath).astype(np.float32)
        # data = np.squeeze(data, axis=1)
        
        # 确保每个样本的形状是 (N, 3000)
        if data.shape[1] != sample_length:
            raise ValueError(f"样本 {fname} 的形状不正确: {data.shape}, 应为: (N, {sample_length})")
        
        full_sequence.append(data)

    return np.concatenate(full_sequence, axis=0)  # shape: (total_samples, sample_length)

def normalize_signal(signal):
    """标准化：零均值单位方差"""
    scaler = StandardScaler()
    signal = scaler.fit_transform(signal.reshape(-1, 1)).squeeze()
    return signal

def save_concatenated_channels(raw_root_dir, save_dir, channel_names, sampling_rate=128, sample_length=3000):
    os.makedirs(save_dir, exist_ok=True)
    for ch in channel_names:
        ch_dir = os.path.join(raw_root_dir, ch)
        concat_data = concat_channel_data(ch_dir, sample_length=sample_length)
        
        normalized = normalize_signal(concat_data)
        if normalized.ndim == 1:
            normalized = normalized.reshape(-1, sample_length)
        save_path = os.path.join(save_dir, f"raw_{ch}_mean_std.npy")
        np.save(save_path, normalized)
        print(f"保存到: {save_path}, 形状: {normalized.shape}")

if __name__ == "__main__":
    raw_root = "data/ISRUC_S1/data_array/raw_data"
    save_to = "data/ISRUC_S1/data_array/full_raw"
    channel_names = ['F3', 'F4', 'EOG']
    # channel_names = ['EEG_Fpz-Cz', 'EEG_Pz-Oz', 'EOG']
    save_concatenated_channels(raw_root, save_to, channel_names)