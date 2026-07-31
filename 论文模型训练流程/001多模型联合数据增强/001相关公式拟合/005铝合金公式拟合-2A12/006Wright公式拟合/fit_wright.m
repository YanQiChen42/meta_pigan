% 本脚本用于拟合低碳钢wright公式
clear,clc,close all;

data = readcell("Wright铝合金拟合用试验数据.xlsx");

Newdata.d = cell2mat(data(2:end,2));         %'破片直径'
Newdata.h = cell2mat(data(2:end,4));         %'靶板厚度'
Newdata.theta = cell2mat(data(2:end,5));     %'侵彻角度'
Newdata.v50 = cell2mat(data(2:end,6));       %'极限穿透速度'
Newdata.pp = cell2mat(data(2:end,7));        %'破片密度'
Newdata.pt = cell2mat(data(2:end,8));        %'靶板密度'
Newdata.sp = cell2mat(data(2:end,9));        %'破片极限强度'
Newdata.st = cell2mat(data(2:end,10));       %'靶板极限强度'

Newdata.yp = cell2mat(data(2:end,12));        %'破片极限强度'
Newdata.yt = cell2mat(data(2:end,13));       %'靶板极限强度'


Newdata.hd = Newdata.h ./ Newdata.d;        %'弹靶厚度比'
Newdata.length = length(Newdata.d);

Ep = (Newdata.sp + Newdata.yp) * 1000000./2;
Et = (Newdata.st + Newdata.yt) * 1000000./2;

xdata = [];
xdata(:,1) = Newdata.h .* secd(Newdata.theta) ./ Newdata.d;
xdata(:,2) = Ep ./ Et;
xdata(:,3) = Newdata.pp ./ Newdata.pt;

log_x1 = log(xdata(:,1));
log_x2 = log(xdata(:,2));
log_x3 = log(xdata(:,3));
log_y = log(Newdata.pp * 1000) + 2*log(Newdata.v50) - log(Ep);

X = [ones(Newdata.length,1), log_x1, log_x2, log_x3];
y = log_y;


tbl = table(log_x1, log_x2, log_x3, log_y, 'VariableNames', {'log_x1', 'log_x2', 'log_x3', 'log_y'});
mdl1 = fitlm(tbl, ['log_y ~ 1 + log_x1 + log_x2 + log_x3']);
beta = mdl1.Coefficients.Estimate;

k1 = exp(beta(1));
k2 = beta(2);
k3 = beta(3);
k4 = beta(4);

disp(mdl1); % 显示回归统计信息
disp(['拟合结果: k1 = ', num2str(k1), ', k2 = ', num2str(k2), ', k3 = ', num2str(k3), ', k4 = ', num2str(k4)]);
save("variables_dtg_wright.mat","k1","k2","k3","k4");

y_pred = X * beta;

% 绘制实际值 vs 预测值（对数空间）
figure(1);
plot(y, y_pred, 'o');
xlabel('Actual log(v_{50})');
ylabel('Predicted log(v_{50})');
title(['Log-Space Fit']);
grid on;


y_pred_origin = (y_pred + log(Ep) - log(Newdata.pp * 1000))./2;

figure(2);
plot(Newdata.v50, exp(y_pred_origin), 'o');
xlabel('Actual v_{50}');
ylabel('Predicted v_{50}');
title(['Original-Space Fit']);
grid on;

for i = 1:Newdata.length
    y_pred_gongshi(i) = lhj_wright_modified(Newdata.h(i),Newdata.d(i),Newdata.pp(i)*1000,Newdata.pt(i)*1000,Newdata.sp(i),Newdata.st(i),Newdata.yp(i),Newdata.yt(i),Newdata.theta(i));
end

figure(3);
plot(Newdata.v50, y_pred_gongshi, 'o');
xlabel('Actual v_{50}');
ylabel('Predicted v_{50}');
title('Original-Space Fit');
hold on;
plot(Newdata.v50,Newdata.v50,'-r');
grid on;


% % 绘制原始空间 v50 的实际值 vs 预测值
% figure;
% plot(Newdata.v50(1:26),y_pred_gongshi(1:26), 'ok');
% hold on;
% plot(Newdata.v50(27:44),y_pred_gongshi(27:44), '*r');
% hold on;
% plot(Newdata.v50(45:end),y_pred_gongshi(45:end), 'xg');
% hold on;
% xlabel('试验真实值 m/s');
% ylabel('公式预测值 m/s');
% grid on;
% hold on;
% plot(Newdata.v50,Newdata.v50,"-r")
% legend("2A12","22SiMn2TiB","Q345E","y=x");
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
h1 = scatter(Newdata.v50(1:26),  y_pred_gongshi(1:26),  10, colors(1,:), 'o', 'filled', ...
    'MarkerEdgeColor', "k", 'LineWidth', 0.5);
h2 = scatter(Newdata.v50(27:44), y_pred_gongshi(27:44), 10, colors(2,:), 's', 'filled', ...
    'MarkerEdgeColor', "k", 'LineWidth', 0.5);
h3 = scatter(Newdata.v50(45:end), y_pred_gongshi(45:end), 10, colors(3,:), 'd', 'filled', ...  % 稍大一点突出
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
legend([h1, h2, h3], ...
       {"2A12","22SiMn2TiB","Q345E"}, ...
       'Location', 'northwest', 'FontSize', 9, 'Box', 'off');

% --- 6. 轴标签（中文用宋体，英文/数字自动用 Times New Roman） ---
legend("2A12","22SiMn2TiB","Q345E","{\ity}={\itx}",'fontsize',9);
xlabel('\fontname{宋体}试验真实值\fontname{Times New Roman} / m·s^{-1}','fontsize',10.5);
ylabel('\fontname{宋体}公式计算值\fontname{Times New Roman} / m·s^{-1}','fontsize',10.5);
axis([200 1200 200 1200]);

%计算针对铝合金的R2_lhj
range = [1:26];


y_lhj= Newdata.v50(range);
y_pred_dtg = y_pred_gongshi(range)';
SSE = sum((y_pred_dtg - y_lhj).^2);
SST = sum((y_lhj-mean(y_lhj)).^2);
R2_lhj = 1-SSE/SST;
disp(['R2_dtg = ',num2str(R2_lhj)]);
save("variables_lhj_wright.mat","k1","k2","k3","k4","R2_lhj");

function v50 = lhj_wright_modified(h,d,pp,pt,sp,st,yp,yt,theta)
    load("variables_lhj_wright.mat");
    v50 = sqrt(0.5 *(sp+yp)*1000000 * k1 * (h*secd(theta)/d)^k2 * ((sp+yp)/(st+yt))^k3 * (pp/pt)^k4 / pp);
end


