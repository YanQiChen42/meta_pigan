%% 基于物理约束的陈志斌公式优化拟合
clear, clc, close all;

% 1. 读取数据 (保持单位一致性：mm, MPa, g/cm3, m/s)
data = readcell("陈志斌公式拟合用试验数据2π装甲钢.xlsx");
T = cell2mat(data(2:end,4));         % 靶板厚度 (mm)
st = cell2mat(data(2:end,10));       % 靶板极限强度 (MPa)
pt = cell2mat(data(2:end,8));        % 靶板密度 (g/cm3)
dp = cell2mat(data(2:end,2));        % 破片直径 (mm)
pp = cell2mat(data(2:end,7));        % 破片密度 (g/cm3)
theta = cell2mat(data(2:end,5));     % 角度 (deg)
v50 = cell2mat(data(2:end,6));       % 速度 (m/s)

% 2. 定义非线性模型函数
% 这里的 b 是待拟合系数：b(1)=A, b(2)=alpha, b(3)=beta, b(4)=gamma, b(5)=delta, b(6)=epsilon, b(7)=tau
% 公式: v50 = A * (T^alpha * st^beta * pt^gamma) / (dp^delta * pp^epsilon * cos(theta)^tau)
modelfun = @(b, x) b(1) * (x(:,1).^b(2) .* x(:,2).^b(3) .* x(:,3).^b(4)) ./ ...
                          (x(:,4).^b(5) .* x(:,5).^b(6) .* cosd(x(:,6)).^b(7));

% 3. 准备自变量矩阵
X = [T, st, pt, dp, pp, theta];

% 4. 设置合理的初始值 (基于经验公式规律)
% A通常在50-500之间, 幂次通常在0.1-1.2之间
beta0 = [100, 0.8, 0.2, 0.3, 0.8, 0.5, 0.7]; 

% 5. 设置系数上下限 (防止出现33这种离谱数据)
%          A    alpha  beta   gamma  delta  epsilon tau
lower = [0.01,  0.1,   0.01,  0.01,  0.1,   0.01,   0.1];
upper = [5000,  1.5,   1.5,   1.5,   1.5,   1.5,    1.5];

% 6. 执行带约束的拟合
opts = optimoptions('lsqcurvefit', ...
    'MaxFunctionEvaluations', 5000, ... % 从700增加到5000
    'MaxIterations', 1000, ...          % 增加迭代次数
    'Display', 'final', ...             % 只显示最终结果
    'TolFun', 1e-12);                   % 提高精度要求
[beta_fit, resnorm, residual, exitflag, output] = lsqcurvefit(modelfun, beta0, X, v50, lower, upper, opts);

% 7. 输出结果
fprintf('\n--- 拟合结果 (符合物理规律) ---\n');
fprintf('修正系数 A     : %.4f\n', beta_fit(1));
fprintf('厚度幂次 alpha  : %.4f\n', beta_fit(2));
fprintf('强度幂次 beta   : %.4f\n', beta_fit(3));
fprintf('靶密度幂次 gamma : %.4f\n', beta_fit(4));
fprintf('直径幂次 delta  : %.4f\n', beta_fit(5));
fprintf('弹密度幂次 epsilon: %.4f\n', beta_fit(6));
fprintf('角度幂次 tau    : %.4f\n', beta_fit(7));

% 8. 计算 R2
v50_pred = modelfun(beta_fit, X);
fanwei1 = [1:length(v50_pred)];
resid1 = v50(fanwei1) - v50_pred(fanwei1);
SSres1 = sum(resid1.^2);
SStot1 = sum((v50(fanwei1) - mean(v50(fanwei1))).^2);
R2 = 1 - SSres1 / SStot1;
fprintf('相关系数 R2    : %.4f\n', R2);

fanwei = [1:16, 43:length(v50_pred)];
resid = v50(fanwei) - v50_pred(fanwei);
SSres = sum(resid.^2);
SStot = sum((v50(fanwei) - mean(v50(fanwei))).^2);
R2_gqg = 1 - SSres / SStot;
fprintf('对适用材料的相关系数 Rm2    : %.4f\n', R2_gqg);


% 绘图验证
figure;
scatter(v50, v50_pred, 'filled'); hold on;
plot([min(v50) max(v50)], [min(v50) max(v50)], 'r--', 'LineWidth', 2);
xlabel('试验值 v50 (m/s)'); ylabel('预测值 v50 (m/s)');
title(['修正后公式拟合对比 (R^2 = ', num2str(R2,3), ')']);
grid on;

% 绘制原始空间 v50 的实际值 vs 预测值
% figure;
% plot(v50(1:16),v50_pred(1:16), 'ok');
% hold on;
% plot(v50(17:27),v50_pred(17:27), '*r');
% hold on;
% plot(v50(28:42),v50_pred(28:42), '.b',"MarkerSize",15);
% hold on;
% plot(v50(43:end),v50_pred(43:end), '.r',"MarkerSize",15);
% hold on;
% xlabel('试验真实值 m/s');
% ylabel('公式预测值 m/s');
% title('陈志斌公式拟合结果对比');
% grid on;
% hold on;
% plot(v50,v50,"-r")
% legend("22SiMn2TiB","Q345E","2A12","2π装甲钢","y=x");


%% 文件保存
a1 = beta_fit(1);
a2 = beta_fit(2);
a3 = beta_fit(3);
a4 = beta_fit(4);
a5 = -beta_fit(5);
a6 = -beta_fit(6);
a7 = -beta_fit(7);

save("variables_gqg_chenzhibin.mat","a1","a2","a3","a4","a5","a6","a7","R2_gqg");
gqg_chenzhibin_modified(6.23,8,17.7,7.78,1540.9,0)


%% 陈志斌公式调用函数
function v50 = gqg_chenzhibin_modified(h,d,pp,pt,st,theta)
    load("variables_gqg_chenzhibin.mat");
    v50 = a1 * h^a2 * st^a3 * pt^a4 * d^a5 * pp^a6 * cosd(theta)^a7;
end
