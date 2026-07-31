%% 基于物理约束的陈志斌公式优化拟合
clear, clc, close all;

% 1. 读取数据 (保持单位一致性：mm, MPa, g/cm3, m/s)
data = readcell("陈志斌铝合金拟合用试验数据.xlsx");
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

fanwei = [3:31];
resid = v50(fanwei) - v50_pred(fanwei);
SSres = sum(resid.^2);
SStot = sum((v50(fanwei) - mean(v50(fanwei))).^2);
R2_lhj = 1 - SSres / SStot;
fprintf('对适用材料的相关系数 Rm2    : %.4f\n', R2_lhj);


% 绘图验证
figure;
scatter(v50, v50_pred, 'filled'); hold on;
plot([min(v50) max(v50)], [min(v50) max(v50)], 'r--', 'LineWidth', 2);
xlabel('试验值 v50 (m/s)'); ylabel('预测值 v50 (m/s)');
title(['修正后公式拟合对比 (R^2 = ', num2str(R2,3), ')']);
grid on;

% % 绘制原始空间 v50 的实际值 vs 预测值
% figure;
% plot(v50(1:34),v50_pred(1:34), 'ok');
% hold on;
% plot(v50(35:56),v50_pred(35:56), '*r');
% hold on;
% plot(v50(57:64),v50_pred(57:64), '.b',"MarkerSize",15);
% hold on;
% xlabel('试验真实值 m/s');
% ylabel('公式预测值 m/s');
% title('陈志斌公式拟合结果对比');
% grid on;
% hold on;
% plot(v50,v50,"-r")
% legend("2A12","22SiMn2TiB","Q345E","y=x");%,"2π装甲钢"

% 重新绘制（SCI 风格）
figure('Units', 'pixels', 'Color', 'w', 'Position', [1200, 350, 320, 240]);
box on;
% --- 1. SCI 常用配色（蓝、橙、绿、紫，色盲友好） ---
colors = [0.0000 0.4470 0.7410;   % 蓝色  -> 22SiMn2TiB
          0.8500 0.3250 0.0980;   % 橙色  -> Q345E
          0.4660 0.6740 0.1880;   % 绿色  -> 2A12
          0.4940 0.1840 0.5560];  % 紫色  -> 2π 装甲钢

% --- 2. 不同形状的填充标记 ---
% 'o' 圆, 's' 方, 'd' 菱形, '^' 上三角，内部填充，边缘细黑线
hold on;
h1 = scatter(v50(1:34),  v50_pred(1:34),  10, colors(1,:), 'o', 'filled', ...
    'MarkerEdgeColor', "k", 'LineWidth', 0.5);
h2 = scatter(v50(35:56), v50_pred(35:56), 10, colors(2,:), 's', 'filled', ...
    'MarkerEdgeColor', "k", 'LineWidth', 0.5);
h3 = scatter(v50(57:64), v50_pred(57:64), 10, colors(3,:), 'd', 'filled', ...  % 稍大一点突出
    'MarkerEdgeColor', "k", 'LineWidth', 0.5);

% --- 3. y=x 参考线（浅灰色虚线，不抢眼） ---
x_lim = [min(v50) max(v50)];
plot(x_lim, x_lim, '--', 'Color', [0.6 0.6 0.6], 'LineWidth', 1.5);

% --- 4. 坐标轴美化 ---
set(gca, 'FontSize', 9, 'FontName', 'Times New Roman');
grid on;
set(gca, 'GridAlpha', 0.15, 'GridLineStyle', '-');
box on;

% --- 5. 图例（去边框，统一字体） ---
legend([h1, h2, h3], ...
       {"2A12","22SiMn2TiB","Q345E"}, ...
       'Location', 'northwest', 'FontSize', 9, 'Box', 'off');

% --- 6. 轴标签（中文用宋体，英文/数字自动用 Times New Roman） ---
set(gca, 'FontSize', 9, 'FontName', 'Times New Roman');
legend("2A12","22SiMn2TiB","Q345E","{\ity}={\itx}",'fontsize',9);
xlabel('\fontname{宋体}试验真实值\fontname{Times New Roman} / m·s^{-1}','fontsize',10.5);
ylabel('\fontname{宋体}公式计算值\fontname{Times New Roman} / m·s^{-1}','fontsize',10.5);
axis([200 1200 200 1200]);

%% 文件保存
a1 = beta_fit(1);
a2 = beta_fit(2);
a3 = beta_fit(3);
a4 = beta_fit(4);
a5 = -beta_fit(5);
a6 = -beta_fit(6);
a7 = -beta_fit(7);

save("variables_lhj_chenzhibin.mat","a1","a2","a3","a4","a5","a6","a7","R2_lhj");
lhj_chenzhibin_modified(10,10,17.7,2.78,420,50)


%% 陈志斌公式调用函数
function v50 = lhj_chenzhibin_modified(h,d,pp,pt,st,theta)
    load("variables_lhj_chenzhibin.mat");
    v50 = a1 * h^a2 * st^a3 * pt^a4 * d^a5 * pp^a6 * cosd(theta)^a7;
end
