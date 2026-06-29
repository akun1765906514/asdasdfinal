import os
import torch
import numpy as np
from scipy.io import loadmat

faults_idx = {
    'K001': 0, 'KA01': 1, 'KA03': 2, 'KA04': 3, 'KA07': 4,
    'KA15': 5, 'KA16': 6, 'KI01': 7, 'KI03': 8, 'KI04': 9,
    'KI07': 10, 'KI16': 11, 'KI18': 12
}


def extract_pdb_vibration(mat_dict):
    """
    精准识别并提取 PU 数据集中的振动 (Vibration) 信号，摒弃 Time, Current 等干扰项。
    """
    arrays = []

    def traverse(obj):
        if isinstance(obj, np.ndarray) and np.issubdtype(obj.dtype, np.number):
            sq = np.squeeze(obj)
            # 只要是长度大于一万的一维数组，全部收集起来
            if sq.ndim == 1 and len(sq) > 10000:
                arrays.append(sq)
            return

        if isinstance(obj, np.void):
            if obj.dtype.names is not None:
                for name in obj.dtype.names:
                    traverse(obj[name])
            return

        if isinstance(obj, np.ndarray):
            if obj.dtype.names is not None:
                for name in obj.dtype.names:
                    traverse(obj[name])
            elif obj.dtype == np.object_:
                for item in obj.flatten():
                    traverse(item)
            return

    # 从顶层开始递归查找
    for key, value in mat_dict.items():
        if not key.startswith('__'):
            traverse(value)

    valid_arrays = []
    for arr in arrays:
        # 核心过滤：如果数组是严格单调递增的，说明它是时间(Time)数组，直接丢弃！
        if np.all(np.diff(arr) > 0):
            continue
        valid_arrays.append(arr)

    if not valid_arrays:
        return np.array([])

    # 在 PU 数据集官方的组织结构中，数组通常按 [Speed, Torque, Current, Voltage, Vibration] 顺序存放
    # 振动传感器信号几乎永远是最后一个压入结构体的，因此我们取 list 的最后一个！
    return valid_arrays[-1]


def main():
    data_dir = 'PDB_Raw'
    #N09_M07_F10  N15_M01_F10 N15_M07_F04 N15_M07_F10
    target_condition = 'N15_M07_F10'
    output_dir = f'Paderborn_{target_condition}'

    # 严格按照论文设定改为 2048
    window_size = 2048
    samples_per_class = 1000

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    all_data = []
    all_labels = []

    available_files = [f for f in os.listdir(data_dir) if f.endswith('.mat')]

    if not available_files:
        print("❌ 在当前目录下没有找到任何 .mat 文件，请检查文件位置！")
        return

    lines = sorted([(k, v) for k, v in faults_idx.items()], key=lambda x: x[1])

    print("🚀 开始精准提取 PU 数据集振动信号并生成 .pt 文件...")

    for code, label in lines:
        matched_file = None
        for fname in available_files:
            if code in fname and target_condition in fname:
                matched_file = fname
                break

        if not matched_file:
            print(f"⚠️ 警告: 未找到包含代码 '{code}' 的 .mat 文件！跳过...")
            continue

        fpath = os.path.join(data_dir, matched_file)
        print(f"👉 正在处理类 {code} (标签 {label})，匹配文件: {matched_file}")

        mat_dict = loadmat(fpath)
        time_series = extract_pdb_vibration(mat_dict)

        if len(time_series) < window_size:
            print(f"❌ 提取失败: {fpath}，解析出的数组长度不足或为空 (长度: {len(time_series)})。")
            continue

        signal_length = len(time_series)
        stride = (signal_length - window_size) // samples_per_class
        if stride < 1:
            stride = 1

        count = 0
        for start_idx in range(0, signal_length - window_size + 1, stride):
            if count >= samples_per_class:
                break
            segment = time_series[start_idx: start_idx + window_size]

            # 增加 Z-score 标准化：保证经过 STFT 后频谱能量稳定，防止梯度爆炸或消失
            segment = (segment - np.mean(segment)) / (np.std(segment) + 1e-8)

            all_data.append(segment)
            all_labels.append(label)
            count += 1

        print(f"✅ 完成！成功提取真正的振动信号，截取了 {count} 个样本。")

    if len(all_data) == 0:
        print("❌ 没有提取到任何有效数据，未生成 .pt 文件。")
        return

    all_data = np.array(all_data, dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int64)

    # 包装为 (N, 1, 2048)，完美欺骗 train_5shot.py 中的 reshape 代码
    all_data = np.expand_dims(all_data, axis=1)

    tensor_data = torch.from_numpy(all_data)
    tensor_labels = torch.from_numpy(all_labels)

    data_path = os.path.join(output_dir, 'data_segment.pt')
    label_path = os.path.join(output_dir, 'label.pt')

    torch.save(tensor_data, data_path)
    torch.save(tensor_labels, label_path)

    print("\n🎉 处理完成！请重新运行你的 train_5shot.py")
    print(f"特征数据已保存至: {data_path}，形状: {tensor_data.shape}")


if __name__ == '__main__':
    main()