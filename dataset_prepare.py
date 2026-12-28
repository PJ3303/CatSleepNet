import os
import shutil

import mne
import numpy as np
import scipy.io as sio  
from scipy.signal import resample
from scipy.fftpack import fft
from scipy import signal
from tqdm import tqdm

from args import Path

        
def prepare_SleepEDF_20(path_PSG, path_hypnogram, save_path):
    """extract 30-s epoch from EDF files"""
    for file in os.listdir(path_PSG):
        if "Hypnogram" in file:
            original_path = os.path.join(path_PSG, file)
            target_path = os.path.join(path_hypnogram, file)
            shutil.move(original_path, target_path)

    annotation_desc_2_event_id = {'Sleep stage W': 1,
                                  'Sleep stage 1': 2,
                                  'Sleep stage 2': 3,
                                  'Sleep stage 3': 4,
                                  'Sleep stage 4': 4,
                                  'Sleep stage R': 5}
    event_id = {'Sleep stage W': 1,
                'Sleep stage 1': 2,
                'Sleep stage 2': 3,
                'Sleep stage 3/4': 4,
                'Sleep stage R': 5}

    event_id_with_no_N3N4 = {'Sleep stage W': 1,
                             'Sleep stage 1': 2,
                             'Sleep stage 2': 3,
                             'Sleep stage R': 5}

    dir_PSG = os.listdir(path_PSG)
    dir_annotation = os.listdir(path_hypnogram)

    for i, j in zip(dir_PSG, dir_annotation):
        print('current file: ', i, j)

        PSG_file = os.path.join(path_PSG, i)
        annotation_file = os.path.join(path_hypnogram, j)

        raw_train = mne.io.read_raw_edf(PSG_file, stim_channel='marker', misc=['rectal'])
        annotation_train = mne.read_annotations(annotation_file)
        raw_train.set_annotations(annotation_train, emit_warning=False)

        annotation_train.crop(annotation_train[1]['onset'] - 30 * 60, annotation_train[-2]['onset'] + 30 * 60)
        raw_train.set_annotations(annotation_train, emit_warning=False)
        events_train, sleep_stage_exist = mne.events_from_annotations(raw_train, event_id=annotation_desc_2_event_id,
                                                                      chunk_duration=30.)

        tmax = 30. - 1. / raw_train.info['sfreq']  # tmax in included

        if len(sleep_stage_exist) <= 4:
            epochs_train = mne.Epochs(raw=raw_train, events=events_train, event_id=event_id_with_no_N3N4, tmin=0.,
                                      tmax=tmax, baseline=None, preload=True)
        else:
            epochs_train = mne.Epochs(raw=raw_train, events=events_train, event_id=event_id, tmin=0., tmax=tmax,
                                      baseline=None, preload=True)

        X_train_eeg_FpzCz = epochs_train.copy().pick_channels(['EEG Fpz-Cz']).get_data()
        X_train_eeg_PzOz = epochs_train.copy().pick_channels(['EEG Pz-Oz']).get_data()
        X_train_eog = epochs_train.copy().pick_channels(['EOG horizontal']).get_data()
        y_train = epochs_train.copy().pick_channels(['EEG Fpz-Cz']).events[:, 2]
        y_train = y_train - 1

        for channel in ['EEG_Fpz-Cz', 'EEG_Pz-Oz', 'EOG', 'labels']:
            if not os.path.exists(os.path.join(save_path, channel)):
                os.makedirs(os.path.join(save_path, channel)) 

        np.save(save_path + '/EEG_Fpz-Cz/{}_EEG_Fpz-Cz.npy'.format(i[0:12]), X_train_eeg_FpzCz)
        np.save(save_path + '/EEG_Pz-Oz/{}_EEG_Pz-Oz.npy'.format(i[0:12]), X_train_eeg_PzOz)
        np.save(save_path + '/EOG/{}_EOG.npy'.format(i[0:12]), X_train_eog)
        np.save(save_path + '/labels/{}_label.npy'.format(i[0:12]), y_train)




def prepare_ISRUC_S3(path_array, channels, output_folder):
    """
    Load data from .mat files, downsample to 100Hz, and process EOG signals (LOC - ROC).
    Note: Assumes raw EOG signals are already pre-filtered.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    print('Preparing dataset:')
    for f in tqdm(os.listdir(path_array)):
        if f.endswith('.mat'): 
            mat_data = sio.loadmat(os.path.join(path_array, f))
            subject_name = f.split('.')[0]
            
            # Process EEG channels (F3_A2, F4_A1)
            for channel in channels:
                if channel in mat_data:
                    data = mat_data[channel].astype('float32')
                    data_downsampled = resample(data, int(data.shape[1] / 2), axis=1)
                    output_file = os.path.join(output_folder, f'{subject_name}_{channel}.npy')
                    np.save(output_file, data_downsampled)
            
            # ===== 处理 EOG 信号（仅差分，不滤波）=====
            if 'LOC_A2' in mat_data and 'ROC_A1' in mat_data:
                loc = mat_data['LOC_A2'].astype('float32')
                roc = mat_data['ROC_A1'].astype('float32')
                
                # 降采样到 100Hz
                loc_down = resample(loc, int(loc.shape[1] / 2), axis=1)
                roc_down = resample(roc, int(roc.shape[1] / 2), axis=1)
                
                # 计算水平眼动信号 (LOC - ROC)
                eog_horizontal = loc_down - roc_down
                
                # 保存处理后的 EOG
                eog_file = os.path.join(output_folder, f'{subject_name}_EOG')
                np.save(eog_file, eog_horizontal)
                print(f'Processed EOG (LOC - ROC) saved: {eog_file}')
            else:
                print(f"Warning: Missing LOC_A2 or ROC_A1 in {f}")



def organize_npy_files(source_dir):

    for filename in os.listdir(source_dir):
        if filename.endswith(".npy"):
            field_name = filename.split("_")[1]
            target_folder = os.path.join(source_dir, field_name)
            
            if not os.path.exists(target_folder):
                os.makedirs(target_folder)
            
            target_path = os.path.join(target_folder, filename)
            
            shutil.move(os.path.join(source_dir, filename), target_path)
            print(f"移动文件 {filename} 到文件夹 {target_folder}")

def txt_to_npy(txt_file, npy_file):

    data = np.loadtxt(txt_file)

    data[data == 5] = 4
    data = data[:-30]  # 去掉最后30个label


    # 确保数据是一维的 (N,)
    if len(data.shape) > 1:
        data = data.flatten()
    
    np.save(npy_file, data)
    print(f'Saved: {npy_file}')

def atxt_to_npy(input_folder, output_folder):

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    for filename in os.listdir(input_folder):
        if filename.endswith('.txt'):
            txt_file = os.path.join(input_folder, filename)
            npy_file = os.path.join(output_folder, filename.replace('.txt', '.npy'))
            txt_to_npy(txt_file, npy_file)


if __name__ == '__main__':
#   数据路径
    path = Path()
    # prepare_SleepEDF_20(path_PSG=path.path_PSG, path_hypnogram=path.path_hypnogram, save_path=path.path_raw_data)#sleepEDF-20数据集的预处理
    path_array = 'dataset/ISRUC_S1/data'  
    output_folder = 'data/ISRUC_S1/data_array/raw_data' 

    # # 指定通道
    channels = ['F4_A1', 'F3_A2', 'LOC_A2','ROC_A1']

    # 执行降采样并保存
    prepare_ISRUC_S3(path_array, channels, output_folder)

    source_directory = "data\\ISRUC_S1\\data_array\\raw_data"  # 替换为ISRUC的源目录路径
    organize_npy_files(source_directory)

    # labels-ISRUC
    input_folder = 'dataset\\ISRUC_S1\\labels' 
    output_folder = 'data\\ISRUC_S1\\data_array\\raw_data\\labels'  
    atxt_to_npy(input_folder, output_folder)