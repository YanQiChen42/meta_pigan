%% 本脚本用于拟合低碳钢德马尔公式
clear,clc,close all;


data = readcell("德马尔公式拟合用试验数据Q345E.xlsx");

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
save("variables_dtg_demaer.mat","a1");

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
figure;
plot(Newdata.v50, y_pred, 'o');
xlabel('Actual v_{50}');
ylabel('Predicted v_{50}');
title('德马尔公式拟合结果对比');
grid on;
hold on;
plot(Newdata.v50,Newdata.v50,'-r');
legend("Q235A","y=x");

% 计算 R² %https://blog.csdn.net/qq_45355712/article/details/129195716
% R2 = 1 - mdl.SSE/mdl.SST;
R2 = 1 - sum((Newdata.v50-y_pred).^2)/sum((Newdata.v50-mean(Newdata.v50)).^2);
disp(['R² (无截距) = ', num2str(R2)]);


for i = 1:length(Newdata.h)
    y_pred_gongshi(i) = dtg_demaer_modified(Newdata.h(i),Newdata.d(i),Newdata.pp(i),Newdata.theta(i));
end

% 绘制原始空间 v50 的实际值 vs 预测值
figure;
plot(Newdata.v50, y_pred_gongshi, 'o');
xlabel('试验真实值 m/s');
ylabel('公式预测值 m/s');
% title('德马尔公式拟合结果对比');
grid on;
hold on;
plot(Newdata.v50,Newdata.v50,'-r');
legend("Q235A","y=x");

%计算针对高强钢的R2_gqg
y_gqg = Newdata.v50(1:end);
y_pred_gqg = y_pred_gongshi(1:end)';
SSE = sum((y_pred_gqg - y_gqg).^2);
SST = sum((y_gqg - mean(y_gqg)).^2);
R2_dtg = 1 - SSE/SST;
disp(['R2_dtg = ',num2str(R2_dtg)]);

save("variables_dtg_demaer.mat","a1","R2_dtg");


function v50 = dtg_demaer_modified(h,d,pp,theta)
    load("variables_dtg_demaer.mat");
    h = h/100;  %单位，mm->dm
    d = d/100;  %单位，mm->dm
    mp = pi * (d/10)^3 * pp * 1000 / 6;  %单位，kg
    v50 = a1 * d^0.75 * h^0.7 / (mp^0.5 * cosd(theta));
end







