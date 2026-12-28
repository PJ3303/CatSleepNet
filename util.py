import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report



def plot_accuracy_trends(train_acc_list, val_acc_list, test_acc_list, fold_dir, fold_index):
    """绘制每个fold的准确率趋势图"""
    plt.figure(figsize=(8, 5))
    plt.plot(train_acc_list, label='Train Accuracy')
    plt.plot(val_acc_list, label='Val Accuracy')
    plt.plot(test_acc_list, label='Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(f'Accuracy Trend - Fold {fold_index}')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(fold_dir, f'accuracy_trend_fold{fold_index}.png'))
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, fold_dir, fold_index):
    """绘制并保存混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix - Fold {fold_index}')
    plt.tight_layout()
    plt.savefig(os.path.join(fold_dir, f'confusion_matrix_fold{fold_index}.png'))
    plt.close()


def save_classification_report(y_true, y_pred, class_names, fold_dir, fold_index):
    """保存每个fold的分类报告"""
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)

    with open(os.path.join(fold_dir, f'classification_report_fold{fold_index}.txt'), 'w') as f:
        f.write(report)




