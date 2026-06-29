import os
import pandas as pd
import numpy as np
import torch
import librosa
import cv2
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

# 1. 设定参数
dataset_root = "BJTU_RAO_BOGIE_Datasets"
target_classes = [
    "M0_G0_LA0_RA0",  # 0: 正常
    "M0_G0_LA1_RA0",  # 1: 左轴箱-内圈故障
    "M0_G0_LA2_RA0",  # 2: 左轴箱-外圈故障
    "M0_G0_LA3_RA0",  # 3: 左轴箱-滚动体故障
    "M0_G0_LA4_RA0"  # 4: 左轴箱-保持架故障
]

window_size = 2048
overlap = 1024


def to_spectrum(data, h=64, w=64, sigma=0.6):
    """二维时频图转换函数"""
    spectrograms = []
    for i in tqdm(range(data.shape[0]), desc="转换为时频图"):
        # 强制确保输入是 np.float32 类型的纯净数据
        signal = np.array(data[i, :], dtype=np.float32)
        spectrogram = np.abs(librosa.stft(signal, n_fft=512, hop_length=512)) ** 2
        log_spectrogram = librosa.power_to_db(spectrogram)
        log_spectrogram = cv2.resize(log_spectrogram, (h, w))
        spectrograms.append(gaussian_filter(log_spectrogram, sigma=sigma))
    return np.stack(spectrograms).astype(np.float32)


all_data = []
all_labels = []

print("开始读取 BJTU-RAO 数据并执行强制清洗...")

# 2. 遍历读取
for label_idx, class_name in enumerate(target_classes):
    class_dir = os.path.join(dataset_root, class_name)
    if not os.path.exists(class_dir):
        continue

    print(f"提取类别: {class_name} (分配标签: {label_idx})")

    for sample_idx in range(1, 10):
        sample_folder = f"Sample_{sample_idx}"
        sample_path = os.path.join(class_dir, sample_folder)

        if not os.path.isdir(sample_path):
            continue

        csv_files = [f for f in os.listdir(sample_path) if f.startswith('data_leftaxlebox_') and f.endswith('.csv')]
        if not csv_files:
            continue

        csv_path = os.path.join(sample_path, csv_files[0])

        # 禁用 low_memory 避免 dtype 推断警告
        df = pd.read_csv(csv_path, header=None, low_memory=False)

        # --- 核心清洗逻辑开始 ---
        # 提取第3列 (索引2)
        raw_column = df.iloc[:, 2]

        # 强制转换为数字。无法转换的脏数据（如字符串）会变成 NaN
        numeric_column = pd.to_numeric(raw_column, errors='coerce')

        # 删掉所有的 NaN 记录（比如隐藏的表头行）
        clean_signal = numeric_column.dropna().values

        # 强制转换为浮点型数组，满足 librosa 的严苛要求
        signal = clean_signal.astype(np.float32)
        # --- 核心清洗逻辑结束 ---

        # 3. 滑动窗口切片
        for i in range(0, len(signal) - window_size, overlap):
            segment = signal[i: i + window_size]
            if len(segment) == window_size:
                all_data.append(segment)
                all_labels.append(label_idx)

all_data = np.array(all_data)
all_labels = np.array(all_labels)
print(f"\n一维信号提取且清洗完毕！共获得 {len(all_data)} 个纯净切        片。")

# 4. 转换为频谱图并扩展维度 (N, 1, 64, 64)
processed_data = to_spectrum(all_data)
processed_data = torch.from_numpy(processed_data).unsqueeze(dim=1)
processed_labels = torch.from_numpy(all_labels)

# 5. 保存
os.makedirs('BJTU', exist_ok=True)
torch.save(processed_data, 'BJTU/data_segment.pt')
torch.save(processed_labels, 'BJTU/label.pt')

print("\n✅ 数据已经完全净化并保存！可以开始训练了！")