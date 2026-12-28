import os
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
from torch import nn, optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.manifold import TSNE

from model import Transformer
from early_stop_tool import EarlyStopping
from data_loader_origin import data_generator 
from args import Config, Path
from util import plot_accuracy_trends, plot_confusion_matrix, save_classification_report

def set_random_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def plot_tsne(X, y, class_names, fold_dir, fold_index):
    """
    X: (N, D) numpy array of features
    y: (N,) numpy array of labels
    """
    # If dataset too large, subsample for plotting (optional). Here we keep all but you can change.
    n_samples = X.shape[0]
    if n_samples > 5000:
        # stratified subsample to speed up t-SNE if extremely large
        idxs = []
        per_class = max(50, 5000 // len(class_names))
        for c in range(len(class_names)):
            cls_idx = np.where(y == c)[0]
            if len(cls_idx) <= per_class:
                idxs.extend(cls_idx.tolist())
            else:
                idxs.extend(np.random.choice(cls_idx, per_class, replace=False).tolist())
        idxs = np.array(idxs)
        X_plot = X[idxs]
        y_plot = y[idxs]
    else:
        X_plot = X
        y_plot = y

    tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
    X_embedded = tsne.fit_transform(X_plot)

    plt.figure(figsize=(12, 12))
    for i, name in enumerate(class_names):
        idx = (y_plot == i)
        if np.sum(idx) == 0:
            continue
        plt.scatter(X_embedded[idx, 0], X_embedded[idx, 1], label=name, s=40, alpha=0.7)

    legend = plt.legend(markerscale=2, frameon=True, fancybox=True, framealpha=0.8)
    plt.title(f"t-SNE Visualization (Fold {fold_index})", pad=25)
    plt.xlabel("t-SNE 1", labelpad=15)
    plt.ylabel("t-SNE 2", labelpad=15)
    plt.tick_params(axis='both', which='major', labelsize=12, length=6, width=2)
    plt.tight_layout()
    save_path = os.path.join(fold_dir, f"tsne_fold{fold_index}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()





def extract_features(model, data_loader, config):
    """
    Extract features (the representation before classification) using model.extract_features.
    Returns:
      X: (N, D) numpy array
      y: (N,) numpy array
    """
    model.eval()
    features = []
    labels = []
    device = config.device

    with torch.no_grad():
        for raw, tf, target in data_loader:
            if config.input_mode == 'both':
                raw = raw.to(device)
                tf = tf.to(device)
                feat = model.extract_features((raw, tf))  # returns (B, D)
            elif config.input_mode == 'raw':
                raw = raw.to(device)
                feat = model.extract_features((raw, None))  # if model supports raw-only extract
            elif config.input_mode == 'tf':
                tf = tf.to(device)
                feat = model.extract_features((None, tf))

            if isinstance(feat, tuple):
                # in case extract_features returns (feat, extra), handle feat[0]
                feat = feat[0]

            features.append(feat.cpu().numpy())
            labels.append(target.numpy())

    X = np.concatenate(features, axis=0)
    y = np.concatenate(labels, axis=0)
    return X, y

def test(model, test_loader, config):
    criterion = nn.CrossEntropyLoss()
    model.eval()

    pred = []
    label = []

    test_loss = 0
    with torch.no_grad():
        for raw, tf, target in test_loader:
            if config.input_mode == 'both':
                raw, tf, target = raw.to(config.device), tf.to(config.device), target.to(config.device)
                output = model((raw, tf))  # raw 和 tf 作为输入
            elif config.input_mode == 'raw':
                raw, target = raw.to(config.device), target.to(config.device)
                output = model(raw)  # 仅 raw 输入
            elif config.input_mode == 'tf':
                tf, target = tf.to(config.device), target.to(config.device)
                output = model(tf)  # 仅 tf 输入

            test_loss += criterion(output, target.long()).item()

            pred.extend(np.argmax(output.data.cpu().numpy(), axis=1))
            label.extend(target.data.cpu().numpy())

        accuracy = accuracy_score(label, pred, normalize=True)

    return accuracy, test_loss, label, pred

def train(save_all_checkpoint=False):
    config = Config()
    path = Path()

    class_names = ['W', 'N1', 'N2', 'N3', 'REM']

    # 数据加载，自动根据 input_mode 加载数据
    dataset_raw, dataset_tf, labels, val_loader = data_generator(
        path_labels=path.path_s3labels,
        path_tf_dataset=path.path_TFs3,
        path_raw_dataset=path.path_full_raws3,
    )

    kf = StratifiedKFold(n_splits=config.num_fold, shuffle=True, random_state=0)

    for fold, (train_idx, test_idx) in enumerate(kf.split(dataset_raw, labels)):
        print(f'\n{"-" * 15} > Fold {fold} < {"-" * 15}')
        fold_dir = f'./Kfold_models/fold{fold}'
        os.makedirs(fold_dir, exist_ok=True)

        raw_train, raw_test = dataset_raw[train_idx], dataset_raw[test_idx]
        tf_train, tf_test = dataset_tf[train_idx], dataset_tf[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]
    
        train_set = TensorDataset(raw_train, tf_train, y_train)
        test_set = TensorDataset(raw_test, tf_test, y_test)


        train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True)
        test_loader = DataLoader(test_set, batch_size=config.batch_size, shuffle=False)

        model = Transformer(config).to(config.device)
        criterion = nn.CrossEntropyLoss()  # 使用标准交叉熵损失
        optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0.01)
        early_stopping = EarlyStopping(patience=20, verbose=True, save_all_checkpoint=save_all_checkpoint)

        train_ACC, train_LOSS = [], []
        test_ACC, test_LOSS = [], []
        val_ACC, val_LOSS = [], []

        for epoch in range(config.num_epochs):
            model.train()
            running_loss = 0.0
            correct = 0

            loop = tqdm(train_loader, total=len(train_loader), desc=f'Epoch {epoch}')
            for raw, tf, target in loop:
                if config.input_mode == 'both':
                    raw, tf, target = raw.to(config.device), tf.to(config.device), target.to(config.device)
                    inputs = (raw, tf)  # 传入 raw 和 tf
                elif config.input_mode == 'raw':
                    raw, target = raw.to(config.device), target.to(config.device)
                    inputs = raw  # 仅传入 raw
                elif config.input_mode == 'tf':
                    tf, target = tf.to(config.device), target.to(config.device)
                    inputs = tf  # 仅传入 tf

                optimizer.zero_grad()
                output = model(inputs)  # 根据输入模式选择性传递
                loss = criterion(output, target.long())
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                correct += (output.argmax(dim=1) == target).sum().item()

                batch_acc = (output.argmax(dim=1) == target).float().mean().item()
                loop.set_postfix(train_acc=batch_acc, loss=loss.item())

            train_acc = correct / len(train_loader.dataset)
            test_acc, test_loss, _, _ = test(model, test_loader, config)
            val_acc, val_loss, _, _ = test(model, val_loader, config)

            print(f'Epoch {epoch} | Train Loss: {running_loss:.4f}, Train Acc: {train_acc:.4f}, '
                  f'Val Acc: {val_acc:.4f}, Val Loss: {val_loss:.4f}, '
                  f'Test Acc: {test_acc:.4f}, Test Loss: {test_loss:.4f}')

            train_ACC.append(train_acc)
            train_LOSS.append(running_loss)
            test_ACC.append(test_acc)
            test_LOSS.append(test_loss)
            val_ACC.append(val_acc)
            val_LOSS.append(val_loss)

            early_stopping(val_acc, model, path=os.path.join(fold_dir, f'model_{fold}_epoch{epoch}.pkl'))

            if early_stopping.early_stop:
                print("Early stopping triggered at epoch", epoch)
                break

        # 保存训练曲线数据
        np.save(os.path.join(fold_dir, 'train_LOSS.npy'), np.array(train_LOSS))
        np.save(os.path.join(fold_dir, 'train_ACC.npy'), np.array(train_ACC))
        np.save(os.path.join(fold_dir, 'test_LOSS.npy'), np.array(test_LOSS))
        np.save(os.path.join(fold_dir, 'test_ACC.npy'), np.array(test_ACC))
        np.save(os.path.join(fold_dir, 'val_LOSS.npy'), np.array(val_LOSS))
        np.save(os.path.join(fold_dir, 'val_ACC.npy'), np.array(val_ACC))

        # 绘制准确率趋势图
        plot_accuracy_trends(
            train_acc_list=train_ACC,
            val_acc_list=val_ACC,
            test_acc_list=test_ACC,
            fold_dir=fold_dir,
            fold_index=fold
        )

        # 获取测试集的真实标签和预测标签
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for raw, tf, target in test_loader:
                if config.input_mode == 'both':
                    raw, tf, target = raw.to(config.device), tf.to(config.device), target.to(config.device)
                    inputs = (raw, tf)
                elif config.input_mode == 'raw':
                    raw, target = raw.to(config.device), target.to(config.device)
                    inputs = raw
                elif config.input_mode == 'tf':
                    tf, target = tf.to(config.device), target.to(config.device)
                    inputs = tf

                output = model(inputs)
                y_true.extend(target.cpu().numpy())
                y_pred.extend(output.argmax(dim=1).cpu().numpy())

        # 绘制混淆矩阵
        plot_confusion_matrix(
            y_true=y_true,
            y_pred=y_pred,
            class_names=class_names,
            fold_dir=fold_dir,
            fold_index=fold
        )

        # 保存分类报告
        save_classification_report(
            y_true=y_true,
            y_pred=y_pred,
            class_names=class_names,
            fold_dir=fold_dir,
            fold_index=fold
        )

        # ========== 提取特征并生成 t-SNE ==========
        try:
            print("Extracting features for t-SNE...")
            X_feat, y_feat = extract_features(model, test_loader, config)
            plot_tsne(X_feat, y_feat, class_names, fold_dir, fold)
            print(f"t-SNE saved at {fold_dir}/tsne_fold{fold}.png")
        except Exception as e:
            print("t-SNE extraction/plotting failed:", e)

        del model

if __name__ == '__main__':
    set_random_seed(0)
    train(save_all_checkpoint=False)
