import numpy as np
import os
import glob

data_dir = 'd:/0Aproject/MultiChannelSleepNet-main/data/ISRUC_S3/data_array/raw_data/labels'
label_files = sorted(glob.glob(os.path.join(data_dir, '*.npy')))

print('Label files:')
for f in label_files:
    print(f)

print('\nLabel shapes:')
labels = []
for f in label_files:
    label = np.load(f)
    labels.append(label)
    print(f'{f.split(os.sep)[-1]} shape: {label.shape}')

combined_labels = np.concatenate(labels, axis=0)
print(f'\nCombined labels shape: {combined_labels.shape}')
print(f'Unique labels: {np.unique(combined_labels)}')
