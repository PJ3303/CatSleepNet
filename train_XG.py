
import os
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, cohen_kappa_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, plot_importance
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from util import plot_confusion_matrix, save_classification_report, plot_accuracy_trends
from model_best import Transformer
from args import Config, Path
from data_loader_origin import data_generator

from sklearn.manifold import TSNE

def plot_tsne(X, y, class_names, fold_dir, fold_index):
    tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
    X_embedded = tsne.fit_transform(X)

    
    plt.figure(figsize=(12, 12))
    
    for i, name in enumerate(class_names):
        idx = (y == i)
        plt.scatter(X_embedded[idx, 0], X_embedded[idx, 1], label=name, s=40, alpha=0.7)  # 增大点的大小
    
    # 图例 - 使用更大的标记
    legend = plt.legend(markerscale=3, frameon=True, fancybox=True, framealpha=0.8)
    
    # 标题和坐标轴标签
    plt.title(f"t-SNE Visualization (Fold {fold_index})", pad=25)
    plt.xlabel("t-SNE 1", labelpad=15)
    plt.ylabel("t-SNE 2", labelpad=15)
    
    # 坐标轴刻度
    plt.tick_params(axis='both', which='major', labelsize=18, length=6, width=2)
    
    plt.tight_layout()
    plt.savefig(os.path.join(fold_dir, f"tsne_fold{fold_index}.png"), dpi=300, bbox_inches='tight')
    plt.close()

# 特征提取函数
def extract_features_from_model(model, dataloader, config):
    features, labels = [], []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting features"):
            if config.input_mode == 'both':
                raw, tf, label = batch
                raw, tf = raw.to(config.device), tf.to(config.device)
                input_data = (raw, tf)
            elif config.input_mode == 'raw':
                raw, label = batch
                input_data = raw.to(config.device)
            elif config.input_mode == 'tf':
                tf, label = batch
                input_data = tf.to(config.device)

            output = model(input_data)
            features.append(output.cpu().numpy())
            labels.append(label.numpy())

    X = np.concatenate(features, axis=0)
    y = np.concatenate(labels, axis=0)
    return X, y

# 训练 XGBoost 并生成混淆矩阵与 F1 分数
def train_xgboost_kfold():
    config = Config()
    path = Path()
    config.input_mode = 'both'  # raw or 'tf' or 'both'

    result = data_generator(
        path_labels=path.path_s3labels,
        path_tf_dataset=path.path_TFs3,
        path_raw_dataset=path.path_full_raws3
    )
    
    if config.input_mode == 'both':
        raw_data, tf_data, labels, _ = result
    elif config.input_mode == 'raw':
        raw_data, labels, _ = result
    elif config.input_mode == 'tf':
        tf_data, labels, _ = result

    kf = StratifiedKFold(n_splits=config.num_fold, shuffle=True, random_state=42)

    # 初始化存储结果的列表
    all_acc, all_f1, all_macro_f1, all_kappa = [], [], [], []

    for fold, (train_idx, test_idx) in enumerate(kf.split(labels, labels)):
        print(f"\n{'-' * 10} Fold {fold} {'-' * 10}")
        fold_dir = f'./Kfold_models_xg/fold{fold}'
        os.makedirs(fold_dir, exist_ok=True)

        # 划分数据
        if config.input_mode == 'both':
            raw_train, raw_test = raw_data[train_idx], raw_data[test_idx]
            tf_train, tf_test = tf_data[train_idx], tf_data[test_idx]
            y_train, y_test = labels[train_idx], labels[test_idx]
            train_set = TensorDataset(raw_train, tf_train, y_train)
            test_set = TensorDataset(raw_test, tf_test, y_test)
        elif config.input_mode == 'raw':
            raw_train, raw_test = raw_data[train_idx], raw_data[test_idx]
            y_train, y_test = labels[train_idx], labels[test_idx]
            train_set = TensorDataset(raw_train, y_train)
            test_set = TensorDataset(raw_test, y_test)
        elif config.input_mode == 'tf':
            tf_train, tf_test = tf_data[train_idx], tf_data[test_idx]
            y_train, y_test = labels[train_idx], labels[test_idx]
            train_set = TensorDataset(tf_train, y_train)
            test_set = TensorDataset(tf_test, y_test)

        train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=False)
        test_loader = DataLoader(test_set, batch_size=config.batch_size, shuffle=False)

        # 加载并冻结 Transformer 模型
        model = Transformer(config).to(config.device)
        model.load_state_dict(torch.load('model.pkl', map_location=config.device))
        model.classifier = torch.nn.Identity()
        for p in model.parameters():
            p.requires_grad = False

        # 提取训练和测试特征
        X_train, y_train_np = extract_features_from_model(model, train_loader, config)
        X_test, y_test_np = extract_features_from_model(model, test_loader, config)
        print(f"特征维度: {X_train.shape[1]}")
        # 特征标准化、
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # 计算类别权重
        sample_weights = compute_sample_weight('balanced', y_train_np)
        
        # 划分验证集用于早停
        X_train_split, X_val, y_train_split, y_val = train_test_split(
            X_train, y_train_np, test_size=0.2, stratify=y_train_np, random_state=42
        )

        # 设置 XGBoost 分类器参数
        clf = XGBClassifier(
            n_estimators=1000,  # 设置较大的n_estimators，由早停决定实际迭代次数
            max_depth=10,
            learning_rate=0.05,
            tree_method="hist",
            device="cuda", 
            eval_metric='mlogloss',
            early_stopping_rounds=20,
            verbosity=1
        )

        # 训练 XGBoost 模型（带早停）
        clf.fit(
            X_train_split, 
            y_train_split,
            sample_weight=sample_weights[train_idx[:len(X_train_split)]],  # 对应划分的权重
            eval_set=[(X_val, y_val)],
            verbose=10
        )

        # 保存模型
        joblib.dump(clf, os.path.join(fold_dir, 'xgboost_model.pkl'))
        
        # 绘制特征重要性
        plt.figure(figsize=(10, 8))
        plot_importance(clf, max_num_features=20)
        plt.tight_layout()
        plt.savefig(os.path.join(fold_dir, 'feature_importance.png'))
        plt.close()

        # 测试 XGBoost 模型
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test_np, y_pred)
        f1 = f1_score(y_test_np, y_pred, average='weighted')
        macro_f1 = f1_score(y_test_np, y_pred, average='macro')
        kappa = cohen_kappa_score(y_test_np, y_pred)

        print(f"Fold {fold} - XGBoost Accuracy: {acc:.4f} | F1 Score: {f1:.4f}")
        print(f"Macro-F1: {macro_f1:.4f} | Kappa: {kappa:.4f}")
        
        # 记录结果
        all_acc.append(acc)
        all_f1.append(f1)
        all_macro_f1.append(macro_f1)
        all_kappa.append(kappa)
        
        plot_tsne(X_test, y_test_np, config.class_names, fold_dir, fold)

        # 绘制混淆矩阵
        plot_confusion_matrix(
            y_true=y_test_np,
            y_pred=y_pred,
            class_names=config.class_names,
            fold_dir=fold_dir,
            fold_index=fold
        )
        save_classification_report(
            y_true=y_test_np,
            y_pred=y_pred,
            class_names=config.class_names,
            fold_dir=fold_dir,
            fold_index=fold
        )

    # 输出交叉验证结果摘要
    print("\n\nCross-Validation Summary:")
    print(f"Average Accuracy: {np.mean(all_acc):.4f} ± {np.std(all_acc):.4f}")
    print(f"Average Weighted F1: {np.mean(all_f1):.4f} ± {np.std(all_f1):.4f}")
    print(f"Average Macro-F1: {np.mean(all_macro_f1):.4f} ± {np.std(all_macro_f1):.4f}")
    print(f"Average Kappa: {np.mean(all_kappa):.4f} ± {np.std(all_kappa):.4f}")
    
    # 保存总体结果
    summary = {
        'accuracies': all_acc,
        'weighted_f1': all_f1,
        'macro_f1': all_macro_f1,
        'kappa': all_kappa,
        'mean_accuracy': np.mean(all_acc),
        'std_accuracy': np.std(all_acc),
        'mean_weighted_f1': np.mean(all_f1),
        'std_weighted_f1': np.std(all_f1),
        'mean_macro_f1': np.mean(all_macro_f1),
        'std_macro_f1': np.std(all_macro_f1),
        'mean_kappa': np.mean(all_kappa),
        'std_kappa': np.std(all_kappa)
    }
    joblib.dump(summary, './Kfold_models_xg/cv_summary.pkl')

if __name__ == '__main__':
    train_xgboost_kfold()