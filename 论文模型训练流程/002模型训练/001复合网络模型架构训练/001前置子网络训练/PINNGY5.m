%% 修正版PINN——处理高强钢数据集
clear,clc,close all;

%% 1. 数据准备与预处理
addpath(genpath('../../000训练数据集'));

data_gqg = readtable("data_gqg_GY5.xlsx");

rmpath(genpath('../../000训练数据集'));

data = table2array(data_gqg);

rowrank = randperm(size(data, 1));
data = data(rowrank,:);
% save("data.txt","data","-ascii","-tabs");

NUM = 792;
% 输入输出定义
X = data(1:NUM,1:3);  % [厚度, 直径, 角度(度), 杨氏模量, 强度, 延伸率]
Y = data(1:NUM,7);     % 极限穿透速度
L_assist = data(1:NUM,8);   %生成数据的数据集中度，用于辅助loss训练

% 角度转换为弧度
X(:,3) = deg2rad(X(:,3));

% 数据标准化
[X_norm, x_mean, x_std] = zscore(X);
[Y_norm, y_mean, y_std] = zscore(Y);
L_assist = (L_assist - y_mean)./y_std;

% 划分训练测试集
[trainInd, testInd] = dividerand(length(Y), 0.7, 0.3);
XTrain = X_norm(trainInd,:);
YTrain = Y_norm(trainInd,:);
L_assist_Train =L_assist(trainInd,:);

XTest = X_norm(testInd,:);
YTest = Y_norm(testInd,:);

%% 2. 转换为dlarray（关键修正）
XTrain_dl = dlarray(XTrain', 'CB');  % 注意转置和'CB'格式
YTrain_dl = dlarray(YTrain', 'CB');
L_assist_Train = dlarray(L_assist_Train', 'CB');
XTest_dl = dlarray(XTest', 'CB');
YTest_dl = dlarray(YTest', 'CB');

%% 3. 网络架构
layers = [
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

%% 4. 训练配置
options.maxEpochs = 5000;
options.initialLearnRate = 0.01;
options.decayRate = 0.95;
options.lambdaPhysics = 0;
options.assistor = 0.5;
options.minassistor = 0.02;

% 记录损失历史和MAPE
lossHistory = zeros(options.maxEpochs, 1);
trainMAPEHistory = zeros(floor(options.maxEpochs/10), 1);
testMAPEHistory = zeros(floor(options.maxEpochs/10), 1);
epochRecord = zeros(floor(options.maxEpochs/10), 1);

% Adam优化器初始化
averageGrad = [];
averageSqGrad = [];

%% 5. 训练循环
recordIdx = 1;
for epoch = 1:options.maxEpochs
    currentLR = options.initialLearnRate * options.decayRate^floor(epoch/50);
    currentLambda = min(options.lambdaPhysics * epoch/100, 0.5);
    % currentLambda = options.lambdaPhysics;
    currentAssistor = max(options.assistor * options.decayRate^floor(epoch/50), options.minassistor);
    
    % 关键修改：确保输入是dlarray
    [loss, grads] = dlfeval(@modelLoss, net, XTrain_dl, YTrain_dl, L_assist_Train, currentLambda, currentAssistor);
    lossHistory(epoch) = extractdata(loss);
    
    [net, averageGrad, averageSqGrad] = adamupdate(net, grads, ...
        averageGrad, averageSqGrad, epoch, currentLR);
    
    % 验证和记录MAPE
    if mod(epoch,10)==0
        % 训练集预测
        YPred_train = predict(net, XTrain_dl);
        denorm_pred_train = extractdata(YPred_train)' * y_std + y_mean;
        denorm_true_train = extractdata(YTrain_dl)' * y_std + y_mean;
        
        % 测试集预测
        YPred_test = predict(net, XTest_dl);
        denorm_pred_test = extractdata(YPred_test)' * y_std + y_mean;
        denorm_true_test = extractdata(YTest_dl)' * y_std + y_mean;
        
        % 计算MAPE
        trainMAPE = mean(abs(denorm_pred_train - denorm_true_train) ./ denorm_true_train) * 100;
        testMAPE = mean(abs(denorm_pred_test - denorm_true_test) ./ denorm_true_test) * 100;
        
        trainMAPEHistory(recordIdx) = trainMAPE;
        testMAPEHistory(recordIdx) = testMAPE;
        epochRecord(recordIdx) = epoch;
        
        valRMSE = sqrt(mean((denorm_pred_test - denorm_true_test).^2));
        
        fprintf('Epoch %d | Loss: %.4f | ValRMSE: %.2f | TrainMAPE: %.2f%% | TestMAPE: %.2f%%\n',...
            epoch, lossHistory(epoch), valRMSE, trainMAPE, testMAPE);
        
        recordIdx = recordIdx + 1;
    end
end

% 截断记录数组
trainMAPEHistory = trainMAPEHistory(1:recordIdx-1);
testMAPEHistory = testMAPEHistory(1:recordIdx-1);
epochRecord = epochRecord(1:recordIdx-1);

%% 7. 结果可视化
save('.\模型文件\modelPINNGQGGY5','net','x_mean','x_std','y_mean','y_std');

YPred = predict(net, XTest_dl);
YPred = extractdata(YPred)' * y_std + y_mean;
YTest_denorm = extractdata(YTest_dl)' * y_std + y_mean;

figure;
subplot(2,2,1)
plot(YTest_denorm, YPred, 'b.', [min(YTest_denorm) max(YTest_denorm)],...
    [min(YTest_denorm) max(YTest_denorm)], 'r-')
xlabel('真实值'); ylabel('预测值');
title('高强钢预测结果对比');
grid on;

subplot(2,2,2)
semilogy(lossHistory);
xlabel('Epoch'); ylabel('Loss');
title('训练损失曲线');
grid on;

% 新增：训练集和测试集MAPE变化曲线
subplot(2,2,3)
plot(epochRecord, trainMAPEHistory, 'b-', 'LineWidth', 1.5, 'DisplayName', '训练集MAPE');
hold on;
plot(epochRecord, testMAPEHistory, 'r-', 'LineWidth', 1.5, 'DisplayName', '测试集MAPE');
xlabel('Epoch');
ylabel('MAPE (%)');
title('训练集和测试集MAPE变化');
legend('show');
grid on;

% 新增：双Y轴图显示损失和MAPE
subplot(2,2,4)
yyaxis left
semilogy(lossHistory, 'b-', 'LineWidth', 1);
ylabel('Loss (log scale)');
yyaxis right
plot(epochRecord, testMAPEHistory, 'r-', 'LineWidth', 1.5);
ylabel('Test MAPE (%)');
xlabel('Epoch');
title('损失与测试集MAPE对比');
grid on;

% 单独显示MAPE变化的大图
figure;
plot(epochRecord, trainMAPEHistory, 'b-', 'LineWidth', 2, 'DisplayName', '训练集MAPE');
hold on;
plot(epochRecord, testMAPEHistory, 'r-', 'LineWidth', 2, 'DisplayName', '测试集MAPE');
xlabel('训练轮数 (Epoch)');
ylabel('平均绝对百分比误差 MAPE (%)');
title('高强钢训练过程中训练集和测试集MAPE变化趋势');
legend('show', 'Location', 'best');
grid on;

% 输出最终性能指标
finalTrainMAPE = trainMAPEHistory(end);
finalTestMAPE = testMAPEHistory(end);
fprintf('\n=== 高强钢最终性能指标 ===\n');
fprintf('训练集最终MAPE: %.2f%%\n', finalTrainMAPE);
fprintf('测试集最终MAPE: %.2f%%\n', finalTestMAPE);

% 计算其他评估指标
R2 = 1 - sum((YTest_denorm - YPred).^2) / sum((YTest_denorm - mean(YTest_denorm)).^2);
MAE = mean(abs(YTest_denorm - YPred));
RMSE = sqrt(mean((YTest_denorm - YPred).^2));

fprintf('测试集R²: %.4f\n', R2);
fprintf('测试集MAE: %.4f\n', MAE);
fprintf('测试集RMSE: %.4f\n', RMSE);






%% 6. 修正的损失函数
function [loss, grads] = modelLoss(net, X, Y, L, lambda, assistor)
    % 确保X是dlarray（防御性编程）
    if ~isa(X, 'dlarray')
        X = dlarray(X, 'CB'); 
    end
    
    Y_pred = forward(net, X);
    
    % 数据损失
    mse_data = mean((Y_pred - Y).^2);
    
    % ===== 稳健的物理约束 =====
    % 使用自动微分计算梯度
    h = X(1,:);
    d = X(2,:);
    theta = X(3,:);
    
    % 1. 靶板厚度（正相关）
    dY_dh = dlgradient(mean(Y_pred), h);
    mono_h = mean(relu(-dY_dh * 0.1));
    
    % 2. 破片直径（负相关）
    dY_dd = dlgradient(mean(Y_pred), d);
    mono_d = mean(relu(dY_dd * 0.1));
    
    % 3. 侵彻角度（正相关）
    dY_dtheta = dlgradient(mean(Y_pred), theta);
    mono_theta = mean(relu(-dY_dtheta * 0.1));
    
    % 总物理损失
    physics_loss = mono_h + mono_d + mono_theta;

    % 总辅助损失
    assist_loss = assistor * mean(L.^2);
    
    % 组合损失
    loss = mse_data + lambda * physics_loss + 0*assist_loss;

    % 梯度计算
    grads = dlgradient(loss, net.Learnables);
end