%% 本脚本用于拟合高强钢黄长强公式
clear,clc,close all;


data = readcell("黄长强铝合金拟合用试验数据.xlsx");

Newdata.d = cell2mat(data(2:end,2));         %'破片直径'
Newdata.h = cell2mat(data(2:end,4));         %'靶板厚度'
Newdata.theta = cell2mat(data(2:end,5));     %'侵彻角度'
Newdata.v50 = cell2mat(data(2:end,6));       %'极限穿透速度'
Newdata.pp = cell2mat(data(2:end,7));        %'破片密度'
Newdata.pt = cell2mat(data(2:end,8));        %'靶板密度'
Newdata.sp = cell2mat(data(2:end,9));        %'破片极限强度'
Newdata.st = cell2mat(data(2:end,10));       %'靶板极限强度'

log_x1 = log(Newdata.h./Newdata.d);
log_x2 = log(secd(Newdata.theta));
xdata = [ones(size(log_x1)), log_x1, log_x2];
ydata = log(Newdata.v50);
ydata_modified = ydata - (0.3*log(1000*Newdata.pt) + 0.5*log(1000000*Newdata.st) - 0.8*log(1000*Newdata.pp));

% 构造数据表（Table）
tbl = table(log_x1, log_x2, ydata_modified, 'VariableNames', {'log_x1', 'log_x2', 'ydata_modified'});

% 拟合线性模型（ydata_modified ~ 1 + log_x1 + log_x2）
mdl = fitlm(tbl, 'ydata_modified ~ 1 + log_x1 + log_x2');

% 提取系数
beta = mdl.Coefficients.Estimate;

% 计算 a1, a2, a3
a1 = exp(beta(1));
a2 = beta(2);
a3 = beta(3);

disp(mdl); % 显示回归统计信息
disp(['拟合结果: a1 = ', num2str(a1), ', a2 = ', num2str(a2), ', a3 = ', num2str(a3)]);




% 预测值
y_pred = xdata * beta + 0.3*log(1000*Newdata.pt) + 0.5*log(1000000*Newdata.st) - 0.8*log(1000*Newdata.pp);

% 绘制实际值 vs 预测值（对数空间）
figure;
plot(ydata, y_pred, 'o');
xlabel('Actual log(v_{50})');
ylabel('Predicted log(v_{50})');
title('Log-Space Fit');
grid on;

% 绘制原始空间 v50 的实际值 vs 预测值
figure;
plot(Newdata.v50, exp(y_pred), 'ok');
xlabel('Actual v_{50}');
ylabel('Predicted v_{50}');
title('Original-Space Fit');

grid on;


for i = 1:length(Newdata.h)
    y_pred_gongshi(i) = lhj_huangchangqiang_modified(Newdata.h(i),Newdata.d(i),1000*Newdata.pp(i),1000*Newdata.pt(i),1000000*Newdata.st(i),Newdata.theta(i));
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


%计算针对铝合金的R2_lhj
y_gqg = Newdata.v50;
y_pred_gqg = y_pred_gongshi';
SSE = sum((y_pred_gqg - y_gqg).^2);
SST = sum((y_gqg-mean(y_gqg)).^2);
R2_lhj = 1-SSE/SST;
disp(['R2_lhj = ',num2str(R2_lhj)]);

save("variabes_lhj_huangchangqiang.mat","a1","a2","a3","R2_lhj");



function v50 = lhj_huangchangqiang_modified(h,d,pp,pt,st,theta)
    load("variabes_lhj_huangchangqiang.mat");
    v50 = a1 * (h/d)^a2 * pt^0.3 * pp^-0.8 * st^0.5 * secd(theta)^a3;
end


