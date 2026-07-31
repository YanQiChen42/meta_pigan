%% 混合材料PINN训练代码 —— 大论文定制绘图版（支持Mini-Batch + GPU加速）
clear; clc; close all;

%% ================== 1. 用户输入接口 (超参数配置区) ==================
% 【数据路径与子模型路径配置】    
MODEL_PATH = '../001前置子网络训练\模型文件';
MODEL_FILES = {'modelPINNGQG616.mat', 'modelPINNGQGGY5.mat', ...
               'modelPINNDTGQ235A.mat', 'modelPINNDTGQ345E.mat', ...
               'modelPINNLHJ2A12.mat'};
MATERIAL_PROPS = [7.78, 1540.9, 1086.3, 13.8;   % 高强钢 22SiMn2TiB
                  7.85, 1650.0, 1380.0, 10.9;   % 高强钢 GY5
                  7.85, 443.0,  274.0,  33.7;   % 低碳钢 Q235A
                  7.85, 518.0,  413.0,  22.3;   % 低碳钢 Q345E
                  2.78, 467.0,  276.0,  20.75]; % 铝合金 2A12

% 【网格生成参数】
H_RANGE = 4:0.4:15;
D_RANGE = 4:0.4:12;
THETA_RANGE = 0:2:60;

% 【混合数据采样与划分】
NUM_SAMPLES = 30000;
TRAIN_RATIO = 0.6;

% 【批次训练配置】
BATCH_SIZE = 30000;            % 小批量大小（建议 32、64、128）

% 【网络架构】
HIDDEN_LAYERS = [64, 128, 64, 32];
ACTIVATION = 'tanh';
USE_LAYER_NORM = true;

% 【学习率与优化器】
MAX_EPOCHS = 5000;
LR_INIT = 0.01;
LR_DECAY_RATE = 0.95;
LR_DECAY_STEP = 50;

% 【物理约束】
LAMBDA_MAX = 0;
WARMUP_EPOCHS = 500;

NUM_COLLOC_POINTS = 200;
COLLOC_RANGE = 1.5;

% 【数据缓存配置】
FORCE_REGENERATE_DATA = true;   % true = 强制重新生成数据（忽略已有缓存）

% 【输出与保存】
SAVE_MODEL_NAME = '.\模型文件\modelPINN_Fe&Al_Last.mat';
ENABLE_PROGRESS_PRINT = true;
PRINT_INTERVAL = 100;

% 【硬件加速配置】
USE_GPU = false;                 % 若为 true 且 GPU 可用，则使用 GPU 加速
FORCE_CPU = false;              % 若为 true，即使有 GPU 也强制使用 CPU（调试用）

%% ================== 2. 固定随机种子 ==================
rng(2025);

%% ================== 3. 检测并配置 GPU（增强前向兼容性） ==================
if USE_GPU && ~FORCE_CPU
    if gpuDeviceCount > 0
        try
            % 尝试直接选择 GPU
            gpuDevice(1);
            fprintf('✅ GPU 加速已启用，使用设备：%s (计算能力: %s)\n', ...
                gpuDevice().Name, gpuDevice().ComputeCapability);
        catch ME
            % 如果失败，检查是否为计算能力过高导致的不兼容错误
            if contains(ME.message, 'higher compute capability')
                fprintf('⚠️ 检测到 GPU 计算能力过高，尝试启用前向兼容性模式...\n');
                try
                    % 启用前向兼容性
                    parallel.gpu.enableCUDAForwardCompatibility(true);
                    gpuDevice(1);
                    fprintf('✅ 前向兼容性已启用，GPU 加速可用：%s\n', gpuDevice().Name);
                    fprintf('💡 注意：前向兼容性可能导致计算结果微小差异或意外行为。\n');
                catch ME2
                    warning('前向兼容性启用失败，将回退至 CPU 训练。错误信息：%s', ME2.message);
                    USE_GPU = false;
                end
            else
                warning('GPU 初始化失败，将回退至 CPU 训练。错误信息：%s', ME.message);
                USE_GPU = false;
            end
        end
    else
        warning('未检测到可用 GPU，将回退至 CPU 训练。');
        USE_GPU = false;
    end
else
    USE_GPU = false;
    fprintf('训练将在 CPU 上进行。\n');
end

%% ================== 4. 加载子模型并生成混合数据集（带缓存） ==================
% 根据模型列表和网格范围构造唯一缓存文件名
modelListStr = strjoin(strrep(MODEL_FILES, '.mat', ''), '_');
cacheName = '1.xlsx';
DATA_CACHE_FILE = fullfile('.\数据缓存\', cacheName);

if exist(DATA_CACHE_FILE, 'file') && ~FORCE_REGENERATE_DATA
    fprintf('检测到缓存数据文件，直接读取：%s\n', DATA_CACHE_FILE);
    data_table = readtable(DATA_CACHE_FILE);
    data = table2array(data_table);
else
    if FORCE_REGENERATE_DATA
        fprintf('强制重新生成混合材料数据集...\n');
    else
        fprintf('未找到缓存数据，开始生成混合材料数据集...\n');
    end
    data_all = [];
    for k = 1:length(MODEL_FILES)
        load(fullfile(MODEL_PATH, MODEL_FILES{k}), 'net', 'x_mean', 'x_std', 'y_mean', 'y_std');
        props = MATERIAL_PROPS(k, :);
        PP = props(1); ST = props(2); YT = props(3); Delta = props(4);
        for h = H_RANGE
            for d = D_RANGE
                for theta_deg = THETA_RANGE
                    theta_rad = deg2rad(theta_deg);
                    x_input = [h, d, theta_rad];
                    x_norm = (x_input - x_mean(1:3)) ./ x_std(1:3);
                    v50_pred = predict(net, dlarray(x_norm', 'CB'));
                    v50_pred = extractdata(v50_pred) * y_std + y_mean;
                    data_all = [data_all; h, d, theta_rad, PP, ST, YT, Delta, v50_pred];
                end
            end
        end
        fprintf('  子模型 %s 数据生成完毕，累计样本数：%d\n', MODEL_FILES{k}, size(data_all,1));
    end
    
    % 打乱并截取指定样本数
    rowrank = randperm(size(data_all, 1));
    data_all = data_all(rowrank, :);
    if NUM_SAMPLES > size(data_all, 1)
        warning('指定样本数 %d 超过总数据量 %d，将使用全部数据。', NUM_SAMPLES, size(data_all,1));
        NUM_SAMPLES = size(data_all, 1);
    end
    data = data_all(1:NUM_SAMPLES, :);
    
    % 写入 Excel 文件（带列标题）
    colNames = {'Thickness_mm', 'Diameter_mm', 'Angle_rad', 'Density_g/cm3','TensileStrength_MPa', 'YieldStrength_MPa', 'Elongation_percent', 'V50_m_per_s'};
    data_table = array2table(data, 'VariableNames', colNames);
    writetable(data_table, DATA_CACHE_FILE);
    fprintf('数据已缓存至：%s\n', DATA_CACHE_FILE);
end

%% ================== 5. 数据预处理（GPU 转移） ==================
X = data(:, 1:7);
Y = data(:, 8);
[X_norm, x_mean, x_std] = zscore(X);
[Y_norm, y_mean, y_std] = zscore(Y);

[trainInd, testInd] = dividerand(length(Y), TRAIN_RATIO, 1 - TRAIN_RATIO);
XTrain = X_norm(trainInd, :);
YTrain = Y_norm(trainInd, :);
XTest  = X_norm(testInd, :);
YTest  = Y_norm(testInd, :);

% 转换为 dlarray，并根据 USE_GPU 决定是否移至 GPU
if USE_GPU
    XTrain_dl = dlarray(gpuArray(XTrain'), 'CB');
    YTrain_dl = dlarray(gpuArray(YTrain'), 'CB');
    XTest_dl  = dlarray(gpuArray(XTest'),  'CB');
    YTest_dl  = dlarray(gpuArray(YTest'),  'CB');
else
    XTrain_dl = dlarray(XTrain', 'CB');
    YTrain_dl = dlarray(YTrain', 'CB');
    XTest_dl  = dlarray(XTest',  'CB');
    YTest_dl  = dlarray(YTest',  'CB');
end

%% ================== 6. 网络架构构建 ==================
inputSize = 7;
layers = [featureInputLayer(inputSize, 'Name', 'input', 'Normalization', 'none')];
for i = 1:length(HIDDEN_LAYERS)
    layers = [layers
        fullyConnectedLayer(HIDDEN_LAYERS(i), 'Name', sprintf('fc%d', i))
        tanhLayer('Name', sprintf('tanh%d', i))];
    if USE_LAYER_NORM
        layers = [layers
            layerNormalizationLayer('Name', sprintf('ln%d', i))];
    end
end
layers = [layers
    fullyConnectedLayer(1, 'Name', 'output')];
net = dlnetwork(layers);

%% ================== 7. 训练监控数组初始化 ==================
lossTotalHistory = zeros(MAX_EPOCHS, 1);
trainMAPEHistory = zeros(MAX_EPOCHS, 1);
testMAPEHistory  = zeros(MAX_EPOCHS, 1);
averageGrad = [];
averageSqGrad = [];

%% ================== 8. 训练循环（Mini-Batch + GPU） ==================
fprintf('开始混合材料 PINN 模型训练（Batch Size = %d）...\n', BATCH_SIZE);
numSamples = size(XTrain_dl, 2);
numBatches = ceil(numSamples / BATCH_SIZE);

for epoch = 1:MAX_EPOCHS
    currentLR = LR_INIT * LR_DECAY_RATE^floor(epoch / LR_DECAY_STEP);
    currentLambda = LAMBDA_MAX;
    
    idx = randperm(numSamples);
    X_shuffled = XTrain_dl(:, idx);
    Y_shuffled = YTrain_dl(:, idx);
    
    epochLoss = 0;
    for batch = 1:numBatches
        startIdx = (batch-1) * BATCH_SIZE + 1;
        endIdx = min(batch * BATCH_SIZE, numSamples);
        X_batch = X_shuffled(:, startIdx:endIdx);
        Y_batch = Y_shuffled(:, startIdx:endIdx);
        
        % 生成随机配点，同样遵循 GPU 策略
        if USE_GPU
            X_colloc_raw = (rand(inputSize, NUM_COLLOC_POINTS, 'single', 'gpuArray') - 0.5) * COLLOC_RANGE;
        else
            X_colloc_raw = (rand(inputSize, NUM_COLLOC_POINTS, 'single') - 0.5) * COLLOC_RANGE;
        end
        X_colloc_dl = dlarray(X_colloc_raw, 'CB');
        
        [loss, grads] = dlfeval(@modelLoss, net, X_batch, Y_batch, X_colloc_dl, currentLambda);
        
        [net, averageGrad, averageSqGrad] = adamupdate(net, grads, ...
            averageGrad, averageSqGrad, epoch, currentLR);
        
        % loss 是 dlarray，extractdata 会自动收集到 CPU
        epochLoss = epochLoss + extractdata(loss);
    end
    lossTotalHistory(epoch) = epochLoss / numBatches;
    
    % 计算 MAPE（预测结果需收集回 CPU 进行反标准化）
    YPred_train = predict(net, XTrain_dl);
    denorm_pred_train = extractdata(YPred_train)' * y_std + y_mean;
    denorm_true_train = extractdata(YTrain_dl)' * y_std + y_mean;
    trainMAPE = mean(abs(denorm_pred_train - denorm_true_train) ./ denorm_true_train) * 100;
    
    YPred_test = predict(net, XTest_dl);
    denorm_pred_test = extractdata(YPred_test)' * y_std + y_mean;
    denorm_true_test = extractdata(YTest_dl)' * y_std + y_mean;
    testMAPE = mean(abs(denorm_pred_test - denorm_true_test) ./ denorm_true_test) * 100;
    
    trainMAPEHistory(epoch) = trainMAPE;
    testMAPEHistory(epoch)  = testMAPE;
    
    if ENABLE_PROGRESS_PRINT && (mod(epoch, PRINT_INTERVAL) == 0 || epoch == 1)
        fprintf('Epoch %04d | LR: %.2e | Loss: %.4f | TrainMAPE: %.2f%% | TestMAPE: %.2f%%\n', ...
            epoch, currentLR, lossTotalHistory(epoch), trainMAPE, testMAPE);
    end
end

% 保存模型前，将网络参数收集回 CPU（以便后续在无 GPU 环境下加载）
if USE_GPU
    net = dlupdate(@gather, net);
end
save(SAVE_MODEL_NAME, 'net', 'x_mean', 'x_std', 'y_mean', 'y_std');
fprintf('模型已保存至: %s\n', SAVE_MODEL_NAME);

%% ================== 8. 大论文高质量绘图产出 ==================
epochs_vec = 1:MAX_EPOCHS;

%% 图1：SCI 配色损失与 MAPE 双轴图（MAPE 范围 [0,6]）
colorLoss  = [0.00, 0.45, 0.74];
colorTrain = [0.47, 0.67, 0.19];
colorTest  = [0.85, 0.33, 0.10];

figure('Position', [100, 100, 272, 250]);
yyaxis left;
semilogy(epochs_vec, lossTotalHistory, 'Color', 'k', 'LineWidth', 1);
ylabel('\fontname{宋体}模型损失\fontname{Times New Roman}(Log Scale)', 'FontSize', 10.5);
ax = gca; ax.YColor = 'k';
ylim([0.00001, 1000]);


yyaxis right;
plot(epochs_vec, trainMAPEHistory, 'Color', colorTrain, 'LineWidth', 1); hold on;
plot(epochs_vec, testMAPEHistory,  'Color', colorTest,  'LineWidth', 1);
ylabel('\fontname{宋体}平均绝对百分比误差\fontname{Times New Roman} / %)', 'FontSize', 10.5);
ax = gca; ax.YColor = [0.00, 0.45, 0.74];
ylim([0, 10]);

xlabel('\fontname{宋体}训练轮数\fontname{Times New Roman}(Epochs)', 'FontSize', 10.5);
legend('\fontname{宋体}总损失\fontname{Times New Roman}{\itL}_{data}', '\fontname{宋体}训练集\fontname{Times New Roman}MAPE', '\fontname{宋体}测试集\fontname{Times New Roman}MAPE', ...
       'Location', 'northeast', 'FontSize', 9);
grid on; hold off;

%% 图3：预测散点图
YPred_test = predict(net, XTest_dl);
YPred_all_denorm = extractdata(YPred_test)' * y_std + y_mean;
denorm_true_test = extractdata(YTest_dl)' * y_std + y_mean;

figure('Name', '预测结果散点', 'Position', [200, 200, 272, 272]);
scatter(denorm_true_test, YPred_all_denorm, 15, 'b', 'filled', 'MarkerFaceAlpha', 0.6); hold on;
min_val = min([denorm_true_test; YPred_all_denorm]);
max_val = max([denorm_true_test; YPred_all_denorm]);
plot([min_val, max_val], [min_val, max_val], 'r-', 'LineWidth', 1);
set(gca,'Fontname','Times New Roman','FontSize',9)
xlabel('\fontname{宋体}训练值\fontname{Times New Roman} / m·s^{-1}', 'FontSize', 10.5);
ylabel('\fontname{宋体}计算值\fontname{Times New Roman} / m·s^{-1}', 'FontSize', 10.5);
% axis([150 1500 150 1500]);
grid on; hold off;axis square;box on;
legend('\fontname{宋体}数据点','{\ity}={\itx}','Location','northwest');

%% ================== 9. 最终性能指标打印 ==================
fprintf('\n================ 混合材料网络最终性能指标 ================\n');
fprintf('训练集最终 MAPE  : %.2f%%\n', trainMAPEHistory(end));
fprintf('测试集最终 MAPE  : %.2f%%\n', testMAPEHistory(end));
R2 = 1 - sum((denorm_true_test - YPred_all_denorm).^2) / sum((denorm_true_test - mean(denorm_true_test)).^2);
RMSE = sqrt(mean((denorm_true_test - YPred_all_denorm).^2));
MAE = mean(abs(denorm_true_test - YPred_all_denorm));
fprintf('测试集最终 R²    : %.4f\n', R2);
fprintf('测试集最终 RMSE  : %.4f m/s\n', RMSE);
fprintf('测试集最终 MAE   : %.4f m/s\n', MAE);
fprintf('========================================================\n');

%% ================== 10. 损失函数定义 ==================
function [loss, grads] = modelLoss(net, X, Y, X_p, lambda)
    Y_pred = forward(net, X);
    mse_data = mean((Y_pred - Y).^2);
    
    Y_p = forward(net, X_p);
    g = dlgradient(sum(Y_p), X_p, 'EnableHigherDerivatives', true);
    
    dh = g(1, :); dd = g(2, :); dtheta = g(3, :); dsigma_b = g(5, :);
    physics_loss = mean(relu(-dh)) + mean(relu(dd)) + ...
                   mean(relu(-dtheta)) + 10 * mean(relu(-dsigma_b));
    
    loss = mse_data + lambda * physics_loss;
    grads = dlgradient(loss, net.Learnables);
end