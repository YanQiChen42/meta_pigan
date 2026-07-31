%% 修正版PINN——大论文高强钢定制绘图版
clear; clc; close all;

%% ================== 1. 用户输入接口 (超参数配置区) ==================
% 【数据路径配置】
DATA_PATH = '../../000训练数据集';
DATA_FILE = 'data_lhj_2A12.xlsx';
NUM_SAMPLES = 1188;         % 截取的数据样本量

trainRatio = 0.7;          % 训练集所占样本量比例

% 【学习率与优化器配置】
MAX_EPOCHS = 5000;         % 最大训练轮数
LR_INIT = 0.01;            % 初始学习率
LR_DECAY_RATE = 0.95;      % 学习率衰减率 (Gamma)
LR_DECAY_STEP = 50;        % 学习率衰减步长 (每LR_DECAY_STEP轮衰减一次)

% 【物理约束与预热(Warm-up)机制配置】(对应大论文3.4.2节重点)
LAMBDA_MAX = 1;          % 物理惩罚权重的上限值
WARMUP_EPOCHS = 500;       % 线性预热轮数 (前WARMUP_EPOCHS轮从0升到LAMBDA_MAX)

% 【辅助项配置】
ASSISTOR_INIT = 0.5;       
MIN_ASSISTOR = 0.02;

%% ================== 2. 数据准备与预处理 ==================
addpath(genpath(DATA_PATH));
data_gqg = readtable(DATA_FILE);
rmpath(genpath(DATA_PATH));
data = table2array(data_gqg);

% 随机打乱数据
rowrank = randperm(size(data, 1));
data = data(rowrank,:);

% 输入输出定义
X = data(1:NUM_SAMPLES, 1:3);  % [厚度, 直径, 角度(度)]
Y = data(1:NUM_SAMPLES, 7);    % 极限穿透速度
L_assist = data(1:NUM_SAMPLES, 8); % 数据集中度

% 角度转换为弧度
X(:,3) = deg2rad(X(:,3));

% 数据标准化 (Z-Score)
[X_norm, x_mean, x_std] = zscore(X);
[Y_norm, y_mean, y_std] = zscore(Y);
L_assist = (L_assist - y_mean)./y_std;

% 划分训练测试集 (7:3)
[trainInd, testInd] = dividerand(length(Y), trainRatio, 1-trainRatio);
XTrain = X_norm(trainInd,:);
YTrain = Y_norm(trainInd,:);
L_assist_Train = L_assist(trainInd,:);

XTest = X_norm(testInd,:);
YTest = Y_norm(testInd,:);

% 转换为 dlarray ('CB'格式)
XTrain_dl = dlarray(XTrain', 'CB');  
YTrain_dl = dlarray(YTrain', 'CB');
L_assist_Train = dlarray(L_assist_Train', 'CB');
XTest_dl = dlarray(XTest', 'CB');
YTest_dl = dlarray(YTest', 'CB');

%% ================== 3. PINN网络架构设计 ==================
% 拓扑: 3 -> 32 -> 64 -> 32 -> 1
layers =[
    featureInputLayer(3, 'Name', 'input', 'Normalization', 'none')
    fullyConnectedLayer(32, 'Name', 'fc1')
    tanhLayer('Name', 'tanh1')
    layerNormalizationLayer('Name', 'ln1')
    fullyConnectedLayer(64, 'Name', 'fc2')
    tanhLayer('Name', 'tanh2')
    layerNormalizationLayer('Name', 'ln2')
    fullyConnectedLayer(32, 'Name', 'fc3')
    tanhLayer('Name', 'tanh3')
    layerNormalizationLayer('Name', 'ln3')
    fullyConnectedLayer(1, 'Name', 'output')
];
net = dlnetwork(layers);

%% ================== 4. 训练监控数组初始化 ==================
lossTotalHistory = zeros(MAX_EPOCHS, 1);
lossDataHistory = zeros(MAX_EPOCHS, 1);
lossPhyHistory = zeros(MAX_EPOCHS, 1);
lambdaHistory = zeros(MAX_EPOCHS, 1);

trainMAPEHistory = zeros(MAX_EPOCHS, 1);
testMAPEHistory = zeros(MAX_EPOCHS, 1);

averageGrad = [];
averageSqGrad =[];

%% ================== 5. PINN 训练循环 ==================
fprintf('开始 PINN 模型训练...\n');
for epoch = 1:MAX_EPOCHS
    % 1. 动态学习率调度
    currentLR = LR_INIT * LR_DECAY_RATE^floor(epoch/LR_DECAY_STEP);
    
    % 2. 物理权重线性预热 (Linear Warm-up)
    if epoch <= WARMUP_EPOCHS
        currentLambda = LAMBDA_MAX * (epoch / WARMUP_EPOCHS);
    else
        currentLambda = LAMBDA_MAX;
    end
    lambdaHistory(epoch) = currentLambda;
    
    currentAssistor = max(ASSISTOR_INIT * LR_DECAY_RATE^floor(epoch/LR_DECAY_STEP), MIN_ASSISTOR);
    
    % ================= 【新增核心代码：生成随机配点】 =================
    % 在归一化后的特征空间 [-2, 2] 内随机生成 500 个点，故意去踩网络的物理盲区
    X_colloc_raw = (rand(3, 500, 'single') - 0.5) * 4; 
    X_colloc_dl = dlarray(X_colloc_raw, 'CB');
    % ==============================================================
    
    % 3. 自动微分与计算 (注意：把 X_colloc_dl 传进去！)
    [loss, grads, mse_data_val, phy_loss_val] = dlfeval(@modelLoss, net, XTrain_dl, YTrain_dl, X_colloc_dl, currentLambda);
    
    % 记录当前轮次的Loss
    lossTotalHistory(epoch) = extractdata(loss);
    lossDataHistory(epoch) = extractdata(mse_data_val);
    lossPhyHistory(epoch) = extractdata(phy_loss_val);
    
    % 4. 网络权重更新 (Adam)
    [net, averageGrad, averageSqGrad] = adamupdate(net, grads, averageGrad, averageSqGrad, epoch, currentLR);
    
    % 5. 验证与精度记录 (每一轮都记录，以使曲线更平滑连续)
    YPred_train = predict(net, XTrain_dl);
    denorm_pred_train = extractdata(YPred_train)' * y_std + y_mean;
    denorm_true_train = extractdata(YTrain_dl)' * y_std + y_mean;
    trainMAPE = mean(abs(denorm_pred_train - denorm_true_train) ./ denorm_true_train) * 100;
    
    YPred_test = predict(net, XTest_dl);
    denorm_pred_test = extractdata(YPred_test)' * y_std + y_mean;
    denorm_true_test = extractdata(YTest_dl)' * y_std + y_mean;
    testMAPE = mean(abs(denorm_pred_test - denorm_true_test) ./ denorm_true_test) * 100;
    
    trainMAPEHistory(epoch) = trainMAPE;
    testMAPEHistory(epoch) = testMAPE;
    
    % 控制台输出 (每100轮输出一次以减少刷屏)
    if mod(epoch, 100) == 0 || epoch == 1
        fprintf('Epoch %04d | LR: %.2e | Lambda: %.2f | TotalLoss: %.4f | DataLoss: %.4f | PhyLoss: %.4f | TestMAPE: %.2f%%\n', ...
            epoch, currentLR, currentLambda, lossTotalHistory(epoch), lossDataHistory(epoch), lossPhyHistory(epoch), testMAPE);
    end
end

save('.\模型文件\modelPINNLHJ2A12','net','x_mean','x_std','y_mean','y_std');

%% ================== 6. 大论文高质量绘图产出 ==================
% 设定绘图全局字体，避免中文乱码，增加学术感
set(0, 'DefaultAxesFontName', 'Times New Roman');
set(0, 'DefaultTextFontName', 'Heiti');

epochs_vec = 1:MAX_EPOCHS;

%% ---------------- 图1：物理权重预热与双重Loss博弈演化图 ----------------
figure('Name', '预热机制与Loss博弈', 'Position',[100, 100, 480, 360]);
yyaxis left;
semilogy(epochs_vec, lossDataHistory, 'b-', 'LineWidth', 1); hold on;
semilogy(epochs_vec, lossPhyHistory, 'g-', 'LineWidth', 1);
ylabel('\fontname{Times New Roman}Loss (Log Scale)', 'FontSize', 10.5);
ax = gca; ax.YColor = 'k';

yyaxis right;
plot(epochs_vec, lambdaHistory, 'r--', 'LineWidth', 1);
ylabel('\fontname{宋体}物理惩罚权重\fontname{Times New Roman}{\itw}_{phy}', 'FontSize', 10.5);
ax = gca; ax.YColor = 'r';
ylim([-0.05, LAMBDA_MAX*1.2]);


xlabel('\fontname{宋体}训练轮数 \fontname{Times New Roman}(Epochs)', 'FontSize', 10.5);
legend('\fontname{宋体}数据均方误差\fontname{Times New Roman}{\itL}_{data}', '\fontname{宋体}物理单调性惩罚\fontname{Times New Roman}{\itL}_{phy}', ...
    '\fontname{宋体}动态物理权重\fontname{Times New Roman}{\itw}_{phy}', 'Location', 'northeast', 'FontSize', 9);
grid on; hold off;

%% ---------------- 图2：训练集与测试集 MAPE 演化图 ----------------
figure('Name', 'MAPE 收敛曲线', 'Position', [150, 150, 340, 255]);
plot(epochs_vec, trainMAPEHistory, 'b-', 'LineWidth', 1.5); hold on;
plot(epochs_vec, testMAPEHistory, 'r-', 'LineWidth', 1.5);
xlabel('\fontname{宋体}训练轮数\fontname{Times New Roman}', 'FontSize', 10.5);
ylabel('\fontname{宋体}平均绝对百分比误差\fontname{Times New Roman} / %', 'FontSize',10.5);
legend('\fontname{宋体}训练集\fontname{Times New Roman}MAPE', '\fontname{宋体}验证集\fontname{Times New Roman}MAPE', 'Location', 'northeast', 'FontSize', 9);
% ylim([0, max(max(testMAPEHistory(100:end)), max(trainMAPEHistory(100:end))) * 1.5]);
axis([0 5000 0 10]);
grid on; hold off;

%% ---------------- 图3：预测值 VS 真实值 对角线散点图 ----------------
figure('Name', '预测结果散点', 'Position',[200, 200, 340, 255]);
YPred_all = predict(net, XTest_dl);
YPred_all_denorm = extractdata(YPred_all)' * y_std + y_mean;
% 注意：denorm_true_test 已在训练循环中定义，但此处绘图仍需提取
denorm_true_test = extractdata(YTest_dl)' * y_std + y_mean;
scatter(denorm_true_test, YPred_all_denorm, 20, 'b', 'filled', 'MarkerFaceAlpha', 0.6); hold on;
min_val = min([denorm_true_test; YPred_all_denorm]);
max_val = max([denorm_true_test; YPred_all_denorm]);
plot([min_val, max_val], [min_val, max_val], 'r-', 'LineWidth', 1.5);
xlabel('\fontname{宋体}训练值\fontname{Times New Roman} / m·s^{-1}', 'FontSize', 10.5);
ylabel('\fontname{宋体}预测值\fontname{Times New Roman} / m·s^{-1}', 'FontSize', 10.5);
axis([150 1500 150 1500]); grid on; hold off;axis square;box on;
legend('\fontname{宋体}数据点','{\ity}={\itx}');

%% ================== 7. 最终性能指标打印 ==================
fprintf('\n================ 高强钢子网络最终性能指标 ================\n');
fprintf('预热期结束 Epoch : %d\n', WARMUP_EPOCHS);
fprintf('最终 物理惩罚权重: %.2f\n', lambdaHistory(end));
fprintf('训练集最终 MAPE  : %.2f%%\n', trainMAPEHistory(end));
fprintf('测试集最终 MAPE  : %.2f%%\n', testMAPEHistory(end));
R2 = 1 - sum((denorm_true_test - YPred_all_denorm).^2) / sum((denorm_true_test - mean(denorm_true_test)).^2);
RMSE = sqrt(mean((denorm_true_test - YPred_all_denorm).^2));
fprintf('测试集最终 R²    : %.4f\n', R2);
fprintf('测试集最终 RMSE  : %.4f\n', RMSE);
fprintf('========================================================\n');

%% ================== 8. 自定义损失函数 (引入随机配点) ==================
function[loss, grads, mse_data_out, physics_loss_out] = modelLoss(net, X_data, Y_data, X_colloc, lambda)
    
    % ======== 1. 计算真实数据的数据损失 (Data Loss) ========
    Y_pred_data = forward(net, X_data);
    mse_data = mean((Y_pred_data - Y_data).^2);
    
    % ======== 2. 计算随机配点的物理损失 (Physics Loss) ========
    % 让网络预测盲区点
    Y_pred_colloc = forward(net, X_colloc);
    
    % 使用 sum(Y) 来独立求得每个样本的精确梯度矩阵
    g = dlgradient(sum(Y_pred_colloc), X_colloc, 'EnableHigherDerivatives', true);
    
    % 提取偏导数
    dh = g(1,:);      % 靶板厚度
    dd = g(2,:);      % 破片直径
    dtheta = g(3,:);  % 侵彻角度
    
    % 施加惩罚，去掉缩小系数 0.1，激发出明显的波动曲线
    mono_h = mean(relu(-dh));         % 违背正相关则惩罚
    mono_d = mean(relu(dd));          % 违背负相关则惩罚
    mono_theta = mean(relu(-dtheta)); % 违背正相关则惩罚
    
    physics_loss = mono_h + mono_d + mono_theta;

    % ======== 3. 合并总损失 ========
    % 如果 lambda=0，相当于纯数据驱动；随着预热，物理惩罚逐渐发威
    loss = mse_data + lambda * physics_loss;

    % ======== 4. 提取梯度并输出 ========
    grads = dlgradient(loss, net.Learnables);
    
    mse_data_out = mse_data;
    physics_loss_out = physics_loss;
end
