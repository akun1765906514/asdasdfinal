import torch
import numpy as np
import torch.nn as nn
import argparse
import torch.optim as optim
from torch.optim import lr_scheduler
from sklearn.model_selection import train_test_split
import function.function as function
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE
import glob
import os
from function.function import ContrastiveLoss, seed_func, convert_for_5shots, cal_accuracy_fewshot_ensemble_5shot
from CWRU.CWRU_dataset import CWRU
from dataloader.dataloader import FewshotDataset
from torch.utils.data import DataLoader
from net.proposed_model import Ensemble_Net
import librosa
import cv2
from scipy.ndimage import gaussian_filter
import torch.nn.functional as F


# ==================== 【新增】中心损失模块 (Center Loss) ====================
class CenterLoss(nn.Module):
    """
    核心功能：拉近特征与各自类别中心的距离，使得 t-SNE 图上同色点紧凑抱团！
    """

    def __init__(self, num_classes=10, feat_dim=64):
        super(CenterLoss, self).__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        # 初始化一个可学习的中心点矩阵，大小为 [类别数, 64]
        self.centers = nn.Parameter(torch.randn(self.num_classes, self.feat_dim))

    def forward(self, x, labels):
        # 取出当前批次样本对应的类别中心
        centers_batch = self.centers[labels]
        # 计算高维特征到类中心的均方误差 (拉力器)
        loss = F.mse_loss(x, centers_batch)
        return loss


# =========================================================================

parser = argparse.ArgumentParser(description='Bearing Faults Project Configuration')
parser.add_argument('--dataset', choices=['CWRU', 'PDB', 'BJTU'], help='Dataset (Only CWRU or PDB or BJTU)')
parser.add_argument('--training_samples_CWRU', type=int, default=30, help='Number of training samples for CWRU')
parser.add_argument('--training_samples_PDB', type=int, default=195, help='Number of training samples for PDB')
parser.add_argument('--training_samples_BJTU', type=int, default=150, help='Number of training samples for BJTU')
parser.add_argument('--model_name', type=str, help='Model name')
parser.add_argument('--episode_num_train', type=int, default=100, help='Number of training episodes')
parser.add_argument('--episode_num_test', type=int, default=75, help='Number of testing episodes')
parser.add_argument('--way_num_CWRU', type=int, default=10, help='Number of classes for CWRU')
parser.add_argument('--noise_DB', type=str, default=None, help='Noise database')
parser.add_argument('--way_num_PDB', type=int, default=11, help='Number of classes for PDB')
parser.add_argument('--way_num_BJTU', type=int, default=5, help='Number of classes for BJTU')
parser.add_argument('--spectrum', action='store_true', help='Use spectrum')
parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                    help='Device (cuda or cpu)')
parser.add_argument('--batch_size', type=int, default=1, help='Batch size')
parser.add_argument('--path_weights', type=str, default='checkpoints/', help='Path to weights')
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
    train_label_CWRU = torch.from_numpy(data.y_train)
    test_data_CWRU = torch.from_numpy(data.X_test)
    test_label_CWRU = torch.from_numpy(data.y_test)
    train_data_CWRU = train_data_CWRU.reshape([args.training_samples_CWRU, 4096])
    test_data_CWRU = test_data_CWRU.reshape([750, 4096])

    if args.noise_DB != None:
        snr_dB = args.noise_DB
        data.add_noise_to_test_data(snr_dB, 0.001)
        noisy_test_data = data.X_test_noisy.reshape([750, 4096])

        if args.spectrum != None:
            train_data_CWRU = function.to_spectrum(train_data_CWRU)
            test_data_CWRU = function.to_spectrum(noisy_test_data)
        else:
            train_data_CWRU = train_data_CWRU.reshape(train_data_CWRU.shape[0], 1, 64, 64)
            test_data_CWRU = train_data_CWRU.reshape(test_data_CWRU.shape[0], 1, 64, 64)

    else:
        if args.spectrum != None:
            train_data_CWRU = function.to_spectrum(train_data_CWRU)
            test_data_CWRU = function.to_spectrum(test_data_CWRU)
        else:
            train_data_CWRU = train_data_CWRU.reshape(train_data_CWRU.shape[0], 1, 64, 64)
            test_data_CWRU = test_data_CWRU.reshape(test_data_CWRU.shape[0], 1, 64, 64)

    print('Shape of CWRU train data:', train_data_CWRU.shape)
    print('Shape of CWRU test data:', test_data_CWRU.shape)

    train_dataset_CWRU = FewshotDataset(train_data_CWRU, train_label_CWRU, episode_num=args.episode_num_train,
                                        way_num=args.way_num_CWRU, shot_num=5, query_num=1)
    train_dataloader_CWRU = DataLoader(train_dataset_CWRU, batch_size=args.batch_size, shuffle=True)
    test_dataset_CWRU = FewshotDataset(test_data_CWRU, test_label_CWRU, episode_num=args.episode_num_test,
                                       way_num=args.way_num_CWRU, shot_num=5, query_num=1)
    test_dataloader_CWRU = DataLoader(test_dataset_CWRU, batch_size=args.batch_size, shuffle=False)

elif args.dataset == 'PDB':
    def to_spectrum(data, h=64, w=64, sigma=0.6):
        spectrograms = []
        for i in range(data.shape[0]):
            signal = data[i, :]
            signal = np.array(signal)
            spectrogram = librosa.stft(signal, n_fft=512, hop_length=512)
            spectrogram = np.abs(spectrogram) ** 2
            log_spectrogram = librosa.power_to_db(spectrogram)
            log_spectrogram = cv2.resize(log_spectrogram, (h, w))
            smoothed_spectrogram = gaussian_filter(log_spectrogram, sigma=sigma)
            spectrograms.append(smoothed_spectrogram)
        data = np.stack(spectrograms).astype(np.float32)
        data = torch.from_numpy(data).unsqueeze(dim=1)
        return data


    print('Loading data................!!')
    data = torch.load('Paderborn/data_segment.pt')
    label = torch.load('Paderborn/label.pt')
    data = data.reshape(data.shape[0], data.shape[1] * data.shape[2])
    data = to_spectrum(data)
    x_train, x_test, y_train, y_test = train_test_split(data, label, test_size=0.2, random_state=42, stratify=label)
    test_size = args.training_samples_PDB / x_train.shape[0]
    _, x_train_limited, _, y_train_limited = train_test_split(x_train, y_train, test_size=test_size, random_state=42,
                                                              stratify=y_train)

    train_dataset_PDB = FewshotDataset(x_train_limited, y_train_limited, episode_num=args.episode_num_train,
                                       way_num=args.way_num_PDB, shot_num=5, query_num=1)
    train_dataloader_PDB = DataLoader(train_dataset_PDB, batch_size=args.batch_size, shuffle=True)
    test_dataset_PDB = FewshotDataset(x_test, y_test, episode_num=args.episode_num_test, way_num=args.way_num_PDB,
                                      shot_num=5, query_num=1)
    test_dataloader_PDB = DataLoader(test_dataset_PDB, batch_size=args.batch_size, shuffle=False)

elif args.dataset == 'BJTU':
    print('Loading BJTU-RAO data................!!')
    data = torch.load('BJTU/data_segment.pt')
    label = torch.load('BJTU/label.pt')
    x_train, x_test, y_train, y_test = train_test_split(data, label, test_size=0.2, random_state=42, stratify=label)
    test_size = args.training_samples_BJTU / x_train.shape[0]
    _, x_train_limited, _, y_train_limited = train_test_split(x_train, y_train, test_size=test_size, random_state=42,
                                                              stratify=y_train)
    train_dataset_BJTU = FewshotDataset(x_train_limited, y_train_limited, episode_num=args.episode_num_train,
                                        way_num=args.way_num_BJTU, shot_num=5, query_num=1)
    train_dataloader_BJTU = DataLoader(train_dataset_BJTU, batch_size=args.batch_size, shuffle=True)
    test_dataset_BJTU = FewshotDataset(x_test, y_test, episode_num=args.episode_num_test, way_num=args.way_num_BJTU,
                                       shot_num=5, query_num=1)
    test_dataloader_BJTU = DataLoader(test_dataset_BJTU, batch_size=args.batch_size, shuffle=False)


def train_and_test_model_ensemble(net,
                                  train_dataloader,
                                  test_loader,
                                  training_samples,
                                  num_epochs=args.num_epochs,
                                  lr=args.lr,
                                  loss1=args.loss1,
                                  loss2=args.loss2,
                                  path_weight=args.path_weights,
                                  way_num=10):  # 【修改点】增加了 way_num 传参以初始化 CenterLoss
    device = args.device

    # ================= 【核心修改】引入 Center Loss 及其优化器 =================
    center_loss = CenterLoss(num_classes=way_num, feat_dim=64).to(device)
    optimizer_centloss = optim.Adam(center_loss.parameters(), lr=0.01)
    # =========================================================================

    optimizer = optim.Adam(net.parameters(), lr=lr)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    loss1.to(device)
    loss2.to(device)
    full_loss = []
    full_acc = []
    pred_acc = 0
    cumulative_time = 0

    for epoch in range(1, num_epochs + 1):
        start_time = time.time()
        running_loss = 0
        num_batches = 0
        running_loss_1 = 0
        running_loss_2 = 0

        optimizer.zero_grad()
        optimizer_centloss.zero_grad()  # 清空 CenterLoss 的梯度

        print('=' * 50, 'Epoch:', epoch, '=' * 50)
        with tqdm(train_dataloader, desc=f'Epoch {epoch}/{num_epochs}', unit='batch') as t:
            for query_images, query_targets, support_images, support_targets in t:
                q = query_images.permute(1, 0, 2, 3, 4).to(device)

                # 5-shot 数据对齐处理
                s = convert_for_5shots(support_images, support_targets, device)

                targets = query_targets.to(device)
                targets = targets.permute(1, 0)

                for i in range(len(q)):
                    m_l, m_u, _ = net(q[i], s)

                    # 【核心修改】提取暂存的高维特征，用于计算向心力
                    q_feat = net.current_q_feat
                    target = targets[i].long()

                    # 1. 原始双分支分类误差
                    loss_cls = loss1(m_l, target) + loss2(m_u, target)
                    # 2. 新增中心聚拢误差
                    loss_cent = center_loss(q_feat, target)
                    # 3. 误差融合 (同样使用 0.1 作为权重，视效果可调)
                    loss = loss_cls + 0.01 * loss_cent
                    #loss = loss_cls

                    loss.backward()
                    running_loss += loss.detach().item()
                    running_loss_1 += loss1(m_l, target).detach().item()
                    running_loss_2 += loss2(m_u, target).detach().item()
                    num_batches += 1

                optimizer.step()
                optimizer_centloss.step()
                optimizer.zero_grad()
                optimizer_centloss.zero_grad()

                t.set_postfix(loss=running_loss / num_batches, loss_1=running_loss_1 / num_batches,
                              loss_2=running_loss_2 / num_batches)

        elapsed_time = time.time() - start_time
        cumulative_time += elapsed_time
        cumulative_minutes = cumulative_time / 60
        print(f"Epoch {epoch}/{num_epochs} completed in {cumulative_minutes:.2f} minutes")

        scheduler.step()

        with torch.no_grad():
            total_loss = running_loss / num_batches
            full_loss.append(total_loss)
            print('------------Testing on the test set-------------')
            acc = cal_accuracy_fewshot_ensemble_5shot(test_loader, net, device)
            full_acc.append(acc)
            print(f'Accuracy on the test set: {acc:.4f}')
            if acc > pred_acc:
                if epoch >= 2:
                    os.remove(path_weight + model_name)
                pred_acc = acc
                model_name = f'{args.model_name}_5shot_{acc:.4f}_{training_samples}samples_{args.dataset}.pth'
                torch.save(net, path_weight + model_name)
                print(f'=> Save the best model with accuracy: {acc:.4f}')
        torch.cuda.empty_cache()

    return full_loss, full_acc


# ----------------------------------------------------Training phase--------------------------------------------------#
seed_func()
net = Ensemble_Net()
net = net.to(args.device)
print('training.........................!!')

if args.dataset == 'CWRU':
    loss_list, acc_list = train_and_test_model_ensemble(net,
                                                        train_dataloader=train_dataloader_CWRU,
                                                        test_loader=test_dataloader_CWRU,
                                                        training_samples=args.training_samples_CWRU,
                                                        way_num=args.way_num_CWRU,  # 传入类别数
                                                        num_epochs=args.num_epochs,
                                                        lr=args.lr,
                                                        loss1=args.loss1,
                                                        loss2=args.loss2,
                                                        path_weight=args.path_weights)
    test_loader_plot = test_dataloader_CWRU
    way_num = args.way_num_CWRU

elif args.dataset == 'PDB':
    loss_list, acc_list = train_and_test_model_ensemble(net,
                                                        train_dataloader=train_dataloader_PDB,
                                                        test_loader=test_dataloader_PDB,
                                                        training_samples=args.training_samples_PDB,
                                                        way_num=args.way_num_PDB,  # 传入类别数
                                                        num_epochs=args.num_epochs,
                                                        lr=args.lr,
                                                        loss1=args.loss1,
                                                        loss2=args.loss2,
                                                        path_weight=args.path_weights)
    test_loader_plot = test_dataloader_PDB
    way_num = args.way_num_PDB

elif args.dataset == 'BJTU':
    loss_list, acc_list = train_and_test_model_ensemble(net,
                                                        train_dataloader=train_dataloader_BJTU,
                                                        test_loader=test_dataloader_BJTU,
                                                        training_samples=args.training_samples_BJTU,
                                                        way_num=args.way_num_BJTU,  # 传入类别数
                                                        num_epochs=args.num_epochs,
                                                        lr=args.lr,
                                                        loss1=args.loss1,
                                                        loss2=args.loss2,
                                                        path_weight=args.path_weights)
    test_loader_plot = test_dataloader_BJTU
    way_num = args.way_num_BJTU

print('end training...................!!')

# ========================== 画图与特征提取模块 ==========================
print("\n" + "=" * 50)
print("开始生成折线图、混淆矩阵和 t-SNE 图...")

# 1. 绘制 Loss 和 Accuracy 折线图
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(loss_list, label='Training Loss', color='blue', linewidth=2)
plt.title(f'Training Loss per Epoch (5-shot, {args.dataset})')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(acc_list, label='Test Accuracy', color='orange', linewidth=2)
plt.title(f'Test Accuracy per Epoch (5-shot, {args.dataset})')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig(f'training_curve_5shot_{args.dataset}.png', dpi=300)
plt.close()
print(f"✅ 折线图已保存为: training_curve_5shot_{args.dataset}.png")

# 2. 提取特征用于可视化
list_of_files = glob.glob(args.path_weights + f'*_5shot_*_{args.dataset}.pth')
if list_of_files:
    best_model_path = max(list_of_files, key=os.path.getctime)
    best_net = torch.load(best_model_path)

    # 保持 train() 状态防止 Batch Size 为 1 时 BatchNorm 失效
    best_net.train()

    all_targets, all_outputs = [], []
    all_features = []

    with torch.no_grad():
        for query_images, query_targets, support_images, support_targets in test_loader_plot:
            q = query_images.permute(1, 0, 2, 3, 4).to(args.device)
            # 5-shot 必须使用 convert_for_5shots 函数来对齐特征
            s = convert_for_5shots(support_images, support_targets, args.device)
            targets = query_targets.to(args.device).permute(1, 0)

            for i in range(len(q)):
                raw_feat = best_net.features(q[i])
                pooled_feat = F.adaptive_avg_pool2d(raw_feat, (1, 1)).view(-1)
                all_features.append(pooled_feat.cpu().numpy())

                _, _, output = best_net(q[i], s)
                all_outputs.append(output.cpu().numpy().flatten())
                all_targets.append(targets[i].cpu().numpy().flatten()[0])

    all_outputs = np.array(all_outputs)
    all_targets = np.array(all_targets)
    all_features = np.array(all_features)
    all_preds = np.argmax(all_outputs, axis=1)

    # 3. 混淆矩阵
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, annot_kws={"size": 12})
    plt.title(f'Confusion Matrix (5-shot, {args.dataset})', fontsize=16)
    plt.ylabel('True Label', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_5shot_{args.dataset}.png', dpi=300)
    plt.close()
    print(f"✅ 混淆矩阵已保存为: confusion_matrix_5shot_{args.dataset}.png")

    # 4. t-SNE
    print("正在计算 t-SNE 降维 (请稍候)...")
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')

    # 使用新增的高维特征进行降维
    tsne_results = tsne.fit_transform(all_features)

    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=tsne_results[:, 0], y=tsne_results[:, 1], hue=all_targets,
                    palette=sns.color_palette("husl", way_num), legend="full", alpha=0.8, s=80, edgecolor=None)
    plt.title(f't-SNE Feature Visualization (5-shot, {args.dataset})', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'tsne_5shot_{args.dataset}.png', dpi=300)
    plt.close()
    print(f"✅ t-SNE 特征分布图已保存为: tsne_5shot_{args.dataset}.png")