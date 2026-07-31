%% 本脚本用于拟合高强钢德马尔公式
clear,clc,close all;


data = readcell("德马尔铝合金拟合用试验数据.xlsx");

Newdata.d = cell2mat(data(2:end,2));         %'破片直径'
Newdata.h = cell2mat(data(2:end,4));         %'靶板厚度'
Newdata.theta = cell2mat(data(2:end,5));     %'侵彻角度'
Newdata.v50 = cell2mat(data(2:end,6));       %'极限穿透速度'
Newdata.pp = cell2mat(data(2:end,7));        %'破片密度'
Newdata.pt = cell2mat(data(2:end,8));        %'靶板密度'
Newdata.sp = cell2mat(data(2:end,9));        %'破片极限强度'
Newdata.st = cell2mat(data(2:end,10));       %'靶板极限强度'

M = ((Newdata.d/10).^3 .*Newdata.pp * pi / 6) /1000;
D = Newdata.d / 100;
T = Newdata.h / 100;

x = D.^0.75 .* T.^0.7 .* M.^-0.5 .* secd(Newdata.theta);
y = Newdata.v50;

% 构造数据表（Table）
tbl = table(x, y, 'VariableNames', {'x','y'});
mdl = fitlm(tbl, 'y ~ x - 1');

% 提取系数
beta = mdl.Coefficients.Estimate;
a1 = beta;

disp(mdl); % 显示回归统计信息
disp(['拟合结果: a1 = ', num2str(beta)]);


% 预测值
y_pred = x * beta;

% 绘制实际值 vs 预测值（对数空间）
figure;
plot(y, y_pred, 'o');
xlabel('Actual log(v_{50})');
ylabel('Predicted log(v_{50})');
title('Log-Space Fit');
grid on;

% 绘制原始空间 v50 的实际值 vs 预测值
% figure;
% plot(Newdata.v50, y_pred, 'o');
% xlabel('Actual v_{50}');
% ylabel('Predicted v_{50}');
% title('德马尔公式拟合结果对比');
% grid on;
% hold on;
% plot(Newdata.v50,Newdata.v50,'-r');
% legend("616");

% 计算 R² %https://blog.csdn.net/qq_45355712/article/details/129195716
% R2 = 1 - mdl.SSE/mdl.SST;
R2 = 1 - sum((Newdata.v50-y_pred).^2)/sum((Newdata.v50-mean(Newdata.v50)).^2);
disp(['R² (无截距) = ', num2str(R2)]);


for i = 1:length(Newdata.h)
    y_pred_gongshi(i) = lhj_demaer_modified(Newdata.h(i),Newdata.d(i),Newdata.pp(i),Newdata.theta(i));
end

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
% --- 2. 不同形状的填充标记 ---
% 'o' 圆, 's' 方, 'd' 菱形, '^' 上三角，内部填充，边缘细黑线
hold on;
h1 = scatter(Newdata.v50(1:end),  y_pred_gongshi(1:end),  10, colors(1,:), 'o', 'filled', ...
    'MarkerEdgeColor', "k", 'LineWidth', 0.5);
% --- 3. y=x 参考线（浅灰色虚线，不抢眼） ---
x_lim = [min(Newdata.v50) max(Newdata.v50)];
plot(x_lim, x_lim, '--', 'Color', [0.6 0.6 0.6], 'LineWidth', 1.5);

% --- 4. 坐标轴美化 ---
set(gca, 'FontSize', 9, 'FontName', 'Times New Roman');
grid on;
set(gca, 'GridAlpha', 0.15, 'GridLineStyle', '-');
box on;

% --- 5. 图例（去边框，统一字体） ---
set(gca, 'FontSize', 9, 'FontName', 'Times New Roman');
legend([h1], ...
       {'2A12'}, ...
       'Location', 'northwest', 'FontSize', 9, 'Box', 'off');

% --- 6. 轴标签（中文用宋体，英文/数字自动用 Times New Roman） ---
legend("2A12","{\ity}={\itx}",'fontsize',9);
xlabel('\fontname{宋体}试验真实值\fontname{Times New Roman} / m·s^{-1}','fontsize',10.5);
ylabel('\fontname{宋体}公式计算值\fontname{Times New Roman} / m·s^{-1}','fontsize',10.5);
% axis([300 1200 300 1200]);

%计算针对高强钢的R2_lhj
y_gqg = Newdata.v50(1:end);
y_pred_gqg = y_pred_gongshi(1:end)';
SSE = sum((y_pred_gqg - y_gqg).^2);
SST = sum((y_gqg - mean(y_gqg)).^2);
R2_lhj = 1 - SSE/SST;
disp(['R2_lhj = ',num2str(R2_lhj)]);


save("variables_lhj_demaer.mat","a1","R2_lhj");


function v50 = lhj_demaer_modified(h,d,pp,theta)
    load("variables_lhj_demaer.mat");
    h = h/100;  %单位，mm->dm
    d = d/100;  %单位，mm->dm
    mp = pi * (d/10)^3 * pp * 1000 / 6;  %单位，kg
    v50 = a1 * d^0.75 * h^0.7 / (mp^0.5 * cosd(theta));
end







