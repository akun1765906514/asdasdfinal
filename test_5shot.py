import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F  # 【新增】用于特征池化
import argparse
from sklearn.model_selection import train_test_split
import function.function as function
from tqdm import tqdm
from function.function import ContrastiveLoss, seed_func, cal_accuracy_fewshot_ensemble_5shot, convert_for_5shots
from CWRU.CWRU_dataset import CWRU
from dataloader.dataloader import FewshotDataset
from torch.utils.data import DataLoader
from net.proposed_model import Ensemble_Net
import librosa
import cv2
from scipy.ndimage import gaussian_filter

# 画图所需依赖
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE

parser = argparse.ArgumentParser(description='Bearing Faults Project Configuration')
parser.add_argument('--dataset', choices=['CWRU', 'PDB'], help='Dataset (Only CWRU or PDB)')
parser.add_argument('--best_weight', type=str, help='Best weight path', required=True)
parser.add_argument('--training_samples_CWRU', type=int, default=60, help='Number of training samples for CWRU')
parser.add_argument('--training_samples_PDB', type=int, default=165, help='Number of training samples for PDB')
parser.add_argument('--episode_num_train', type=int, default=100, help='Number of training episodes')
parser.add_argument('--episode_num_test', type=int, default=75, help='Number of testing episodes')
parser.add_argument('--way_num_CWRU', type=int, default=10, help='Number of classes for CWRU')
parser.add_argument('--noise_DB', type=str, default=None, help='Noise database')
parser.add_argument('--way_num_PDB', type=int, default=11, help='Number of classes for PDB')
parser.add_argument('--spectrum', action='store_true', help='Use spectrum')
parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                    help='Device (cuda or cpu)')
parser.add_argument('--batch_size', type=int, default=1, help='Batch size')
parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
parser.add_argument('--step_size', type=int, default=10)
parser.add_argument('--gamma', type=float, default=0.1)
parser.add_argument('--num_epochs', type=int, default=100, help='Number of epochs')
parser.add_argument('--loss1', default=ContrastiveLoss())
parser.add_argument('--loss2', default=nn.CrossEntropyLoss())
args = parser.parse_args()

print(args)
# ---------------------------------------------------Load dataset-----------------------------------------------------------------------------------------:
if args.dataset == 'CWRU':
    window_size = 2048
    split = args.training_samples_CWRU // 30
    data = CWRU(split, ['12DriveEndFault'], ['1772', '1750', '1730'], window_size)
    data.X_train = data.X_train.astype(np.float32)
    data.X_test = data.X_test.astype(np.float32)
    train_data_CWRU = torch.from_numpy(data.X_train)
    test_data_CWRU = torch.from_numpy(data.X_test)
    test_label_CWRU = torch.from_numpy(data.y_test)
    train_data_CWRU = train_data_CWRU.reshape([args.training_samples_CWRU, 4096])
    test_data_CWRU = test_data_CWRU.reshape([750, 4096])

    if args.noise_DB != None:
        snr_dB = args.noise_DB
        data.add_noise_to_test_data(snr_dB, 0.001)
        noisy_test_data = data.X_test_noisy.reshape([750, 4096])
        if args.spectrum != None:
            test_data_CWRU = function.to_spectrum(noisy_test_data)
        else:
            test_data_CWRU = train_data_CWRU.reshape(test_data_CWRU.shape[0], 1, 64, 64)
    else:
        if args.spectrum != None:
            test_data_CWRU = function.to_spectrum(test_data_CWRU)
        else:
            test_data_CWRU = test_data_CWRU.reshape(test_data_CWRU.shape[0], 1, 64, 64)

    test_dataset = FewshotDataset(test_data_CWRU, test_label_CWRU, episode_num=args.episode_num_test,
                                  way_num=args.way_num_CWRU, shot_num=5, query_num=1)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    way_num = args.way_num_CWRU

elif args.dataset == 'PDB':
    def to_spectrum(data, h=64, w=64, sigma=0.6):
        spectrograms = []
        for i in range(data.shape[0]):
            signal = data[i, :]
            spectrogram = np.abs(librosa.stft(np.array(signal), n_fft=512, hop_length=512)) ** 2
            log_spectrogram = librosa.power_to_db(spectrogram)
            log_spectrogram = cv2.resize(log_spectrogram, (h, w))
            spectrograms.append(gaussian_filter(log_spectrogram, sigma=sigma))
        return torch.from_numpy(np.stack(spectrograms).astype(np.float32)).unsqueeze(dim=1)

    print('Loading data................!!')
    data = torch.load('Paderborn/data_segment.pt')
    label = torch.load('Paderborn/label.pt')
    data = data.reshape(data.shape[0], data.shape[1] * data.shape[2])
    data = to_spectrum(data)
    x_train, x_test, y_train, y_test = train_test_split(data, label, test_size=0.2, random_state=42, stratify=label)

    test_dataset = FewshotDataset(x_test, y_test, episode_num=args.episode_num_test, way_num=args.way_num_PDB,
                                  shot_num=5, query_num=1)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    way_num = args.way_num_PDB

# ---------------------------------------------------Testing & Plotting Phase-----------------------------------------------------------------------------------------:
print('\nLoading model from checkpoint.....')
seed_func()
net = torch.load(args.best_weight).to(args.device)

# 【核心修复】：保持 train 状态，防止 Batch Size=1 时 BatchNorm 报错或导致精度暴跌
net.train()
print(f'Successfully loaded: {args.best_weight}')

# 1. 计算总准确率
acc = cal_accuracy_fewshot_ensemble_5shot(test_loader, net, device=args.device)
print(f'==> Accuracy on {args.dataset} test data: {acc:.4f}')

# 2. 提取特征并画图
print("\n" + "=" * 50)
print("开始在测试集上提取特征并生成图表...")

all_targets, all_outputs = [], []
all_features = [] # 【核心修复】：新增用于存放高维特征的列表

with torch.no_grad():
    for query_images, query_targets, support_images, support_targets in test_loader:
        q = query_images.permute(1, 0, 2, 3, 4).to(args.device)
        # 5-shot 数据对齐必须调用 convert_for_5shots
        s = convert_for_5shots(support_images, support_targets, args.device)
        targets = query_targets.to(args.device).permute(1, 0)

        for i in range(len(q)):
            # 【核心修复】：提取 t-SNE 专用的高维特征
            raw_feat = net.features(q[i])
            pooled_feat = F.adaptive_avg_pool2d(raw_feat, (1, 1)).view(-1)
            all_features.append(pooled_feat.cpu().numpy())

            _, _, output = net(q[i], s)
            all_outputs.append(output.cpu().numpy().flatten())
            all_targets.append(targets[i].cpu().numpy().flatten()[0])

all_outputs = np.array(all_outputs)
all_targets = np.array(all_targets)
all_features = np.array(all_features) # 转换为 numpy
all_preds = np.argmax(all_outputs, axis=1)

# --- 绘制混淆矩阵 ---
cm = confusion_matrix(all_targets, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, annot_kws={"size": 12})
plt.title(f'Confusion Matrix (5-shot, {args.dataset})', fontsize=16)
plt.ylabel('True Label', fontsize=14)
plt.xlabel('Predicted Label', fontsize=14)
plt.tight_layout()
cm_filename = f'test_confusion_matrix_5shot_{args.dataset}.png'
plt.savefig(cm_filename, dpi=300)
plt.close()
print(f"✅ 混淆矩阵已保存为: {cm_filename}")

# --- 绘制 t-SNE ---
print("正在计算 t-SNE 降维 (请稍候)...")
tsne = TSNE(n_components=2, perplexity=50, random_state=42, init='pca', learning_rate='auto')

# 【核心修复】：传入高维特征 all_features 进行降维
tsne_results = tsne.fit_transform(all_features)

plt.figure(figsize=(10, 8))
sns.scatterplot(x=tsne_results[:, 0], y=tsne_results[:, 1], hue=all_targets, palette=sns.color_palette("husl", way_num),
                legend="full", alpha=0.8, s=80, edgecolor=None)
plt.title(f't-SNE Feature Visualization (5-shot, {args.dataset})', fontsize=16)
plt.tight_layout()
tsne_filename = f'test_tsne_5shot_{args.dataset}.png'
plt.savefig(tsne_filename, dpi=300)
plt.close()
print(f"✅ t-SNE 特征分布图已保存为: {tsne_filename}")
print("=" * 50)