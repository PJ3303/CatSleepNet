import numpy as np
from tqdm import tqdm
from sklearn.metrics import recall_score, accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns

import torch
from torch.utils.data import TensorDataset, DataLoader
from torch.autograd import Variable

from model import Transformer
from data_loader import data_generator
from args import Config, Path
from util import plot_confusion_matrix  # 导入util中的函数

def specificity(y_true, y_pred, n=5):
    spec = []
    con_mat = confusion_matrix(y_true, y_pred)
    for i in range(n):
        number = np.sum(con_mat[:, :])
        tp = con_mat[i][i]
        fn = np.sum(con_mat[i, :]) - tp
        fp = np.sum(con_mat[:, i]) - tp
        tn = number - tp - fn - fp
        spec1 = tn / (tn + fp)
        spec.append(spec1)
    return np.mean(spec)

def class_wise_evaluate(con_mat):
    result = np.empty((5, 3))
    for i in range(5):
        precision = con_mat[i, i] / np.sum(con_mat[:, i])
        recall = con_mat[i, i] / np.sum(con_mat[i, :])
        f1 = 2 * precision * recall / (precision + recall)
        result[i] = [precision, recall, f1]
    return result

def test(model, test_loader, config):
    model.eval()
    pred, label = [], []

    with torch.no_grad():
        for raw, tf, target in tqdm(test_loader, total=len(test_loader), desc="Evaluating"):
            raw, tf, target = raw.to(config.device), tf.to(config.device), target.to(config.device)
            output = model((raw, tf))
            pred.extend(torch.argmax(output, dim=1).cpu().numpy())
            label.extend(target.cpu().numpy())

    accuracy = accuracy_score(label, pred)
    cohens_kappa = cohen_kappa_score(label, pred)
    macro_f1 = f1_score(label, pred, average='macro')
    sensitivity = recall_score(label, pred, average='macro')
    spec = specificity(label, pred)
    con_mat = confusion_matrix(label, pred)

    return accuracy, cohens_kappa, macro_f1, sensitivity, spec, con_mat, label, pred  # 返回label和pred用于绘图

def evaluate(config, path):
    raw_data, tf_data, labels, _ = data_generator(
        path_labels=path.path_s3labels,
        path_tf_dataset=path.path_TFs3,
        path_raw_dataset=path.path_full_raws3,
    )

    kf = StratifiedKFold(n_splits=config.num_fold, shuffle=True, random_state=0)

    ACC = Kappa = MF1 = Sens = Spec = 0
    Confusion_mat = np.zeros((5, 5))
    all_labels = []
    all_preds = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(raw_data, labels)):
        print(f'\n{"-" * 15} > Fold {fold} < {"-" * 15}')
        model_path = f'./Kfold_models/fold{fold}/model.pkl'

        model = Transformer(config).to(config.device)
        model.load_state_dict(torch.load(model_path))
        model.eval()

        test_raw = raw_data[test_idx]
        test_tf = tf_data[test_idx]
        test_labels = labels[test_idx]

        test_set = TensorDataset(test_raw, test_tf, test_labels)
        test_loader = DataLoader(test_set, batch_size=config.batch_size, shuffle=False)

        acc, kappa, f1, sens, spec, con_mat, fold_labels, fold_preds = test(model, test_loader, config)
        
        all_labels.extend(fold_labels)
        all_preds.extend(fold_preds)

        ACC += acc
        Kappa += kappa
        MF1 += f1
        Sens += sens
        Spec += spec
        Confusion_mat += con_mat

        del model

    ACC /= config.num_fold
    Kappa /= config.num_fold
    MF1 /= config.num_fold
    Sens /= config.num_fold
    Spec /= config.num_fold

    class_results = class_wise_evaluate(Confusion_mat)
    
    # 绘制整体混淆矩阵
    class_names = ['W', 'N1', 'N2', 'N3', 'REM']  # 根据实际情况修改
    plot_confusion_matrix(all_labels, all_preds, class_names, './', 'overall')

    return ACC, Kappa, MF1, Sens, Spec, Confusion_mat, class_results

if __name__ == '__main__':
    config = Config()
    path = Path()

    ACC, Kappa, MF1, Sens, Spec, Confusion_mat, class_results = evaluate(config=config, path=path)

    print(f'ACC: {ACC:.4f}')
    print(f'Cohen\'s Kappa: {Kappa:.4f}')
    print(f'MF1: {MF1:.4f}')
    print(f'Sensitivity: {Sens:.4f}')
    print(f'Specificity: {Spec:.4f}')
    print('Confusion Matrix:\n', Confusion_mat)
    print('Class-wise Precision, Recall, F1:\n', class_results)