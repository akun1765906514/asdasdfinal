% 1. 加载数据
data = load('N15_M07_F10_K001_1.mat'); % 替换为你的文件名

% 2. 提取出 Y 结构体
Y = data.Y;

% 3. 查看 Y 里面具体有哪些字段（变量名）
disp('Y 结构体包含的字段有：');
disp(fieldnames(Y));