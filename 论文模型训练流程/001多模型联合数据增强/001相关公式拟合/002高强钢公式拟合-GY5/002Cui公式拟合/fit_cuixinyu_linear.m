%% 本脚本用于拟合高强钢崔欣雨公式
clear,clc,close all;


data = readcell("崔欣雨公式拟合用试验数据2π装甲钢.xlsx");

Newdata.d = cell2mat(data(2:end,2));         %'破片直径'
Newdata.h = cell2mat(data(2:end,4));         %'靶板厚度'
Newdata.theta = cell2mat(data(2:end,5));     %'侵彻角度'
Newdata.v50 = cell2mat(data(2:end,6));       %'极限穿透速度'
Newdata.pp = cell2mat(data(2:end,7));        %'破片密度'
Newdata.pt = cell2mat(data(2:end,8));        %'靶板密度'
Newdata.sp = cell2mat(data(2:end,9));        %'破片极限强度'
Newdata.st = cell2mat(data(2:end,10));       %'靶板极限强度'

A1 = Newdata.pp./Newdata.pt
A2 = Newdata.sp./Newdata.st;
M = ((Newdata.d/10).^3 .*Newdata.pp * 3.1415926536 / 6) /1000;
D = Newdata.d / 100;
T = Newdata.h / 100;

xdata = [];
xdata(:,1) = A1;
xdata(:,2) = A2;
xdata(:,3) = D;
xdata(:,4) = T;
xdata(:,5) = M;
xdata(:,6) = cosd(Newdata.theta);

log_x1 = log(xdata(:,1));    % log(ρ_t/ρ_p)
log_x2 = log(xdata(:,2));    % log(σ_t/σ_p)
log_x3 = log(xdata(:,3));    % log(d), 已转换单位为dm
log_x4 = log(xdata(:,4));    % log(h), 已转换单位为dm
log_x5 = log(xdata(:,5));    % log(m)
log_x6 = log(xdata(:,6));    % log(cosθ)
ydata = log(Newdata.v50);

X = [ones(size(log_x1)), log_x1, log_x2];
y_modified = log(Newdata.v50)-(0.75*log_x3+0.7*log_x4-0.5*log_x5-log_x6);

% beta = X \ y_modified;
% 
% % 提取参数
% a1 = exp(beta(1)); % a1 = exp(β0)
% a2 = beta(2);      % a2 = β1
% a3 = beta(3);      % a3 = β2
% 
% disp(['拟合参数: a1 = ', num2str(a1), ', a2 = ', num2str(a2), ', a3 = ', num2str(a3)]);

% 构造数据表（Table）
tbl = table(log_x1, log_x2, y_modified, 'VariableNames', {'log_x1', 'log_x2', 'y'});

% 拟合线性模型（y ~ 1 + log_x1 + log_x2）
mdl = fitlm(tbl, 'y ~ 1 + log_x1 + log_x2');

% 提取系数
beta = mdl.Coefficients.Estimate;

% 计算 a1, a2, a3
a1 = exp(beta(1));
a2 = beta(2);
a3 = beta(3);

disp(mdl); % 显示回归统计信息
disp(['拟合结果: a1 = ', num2str(a1), ', a2 = ', num2str(a2), ', a3 = ', num2str(a3)]);


% 预测值
y_pred = X * beta + 0.75*log_x3+0.7*log_x4-0.5*log_x5-log_x6;

% % 绘制实际值 vs 预测值（对数空间）
% figure;
% plot(ydata, y_pred, 'o');
% xlabel('Actual log(v_{50})');
% ylabel('Predicted log(v_{50})');
% title('Log-Space Fit');
% grid on;
% 
% % 绘制原始空间 v50 的实际值 vs 预测值
% figure;
% plot(Newdata.v50, exp(y_pred), 'o');
% xlabel('Actual v_{50}');
% ylabel('Predicted v_{50}');
% title('Original-Space Fit');
% grid on;



for i = 1:length(Newdata.h)
    y_pred_gongshi(i) = gqg_cuixinyu_modified(Newdata.h(i),Newdata.d(i),Newdata.pp(i),Newdata.pt(i),Newdata.sp(i),Newdata.st(i),Newdata.theta(i));
end

% % 绘制原始空间 v50 的实际值 vs 预测值
% figure;
% plot(Newdata.v50,y_pred_gongshi, 'o');
% xlabel('Actual v_{50}');
% ylabel('Predicted v_{50}');
% title('Original-Space Fit');
% grid on;
% hold on;
% plot(exp(ydata),exp(ydata),"-r")

% 按照靶板材料绘制
% figure;
% plot(Newdata.v50(1:16), y_pred_gongshi(1:16), 'ok');
% hold on;
% plot(Newdata.v50(17:27), y_pred_gongshi(17:27), 'or');
% hold on;
% plot(Newdata.v50(28:46), y_pred_gongshi(28:46),'*b');
% hold on;
% % plot(Newdata.v50(47:end), y_pred_gongshi(47:end),'+g');
% % hold on;
% % plot(Newdata.v50(23:33), y_pred_gongshi(23:33),'*b');
% % hold on;
% % plot(Newdata.v50(34:end), y_pred_gongshi(34:end),'+g');
% % hold on;
% plot(Newdata.v50,Newdata.v50,'-r');
% legend("22SiMn2TiB","Q345E","铝合金","y=x");%,"2π装甲钢"
% xlabel('试验真实值 m/s');
% ylabel('公式预测值 m/s');
% title('崔欣雨公式拟合结果对比');
% grid on;


% % 计算残差
% residuals = exp(ydata) - exp(y_pred); % y_pred 为模型预测值
% 
% % 绘制残差图
% figure;
% subplot(1,2,1);
% plot(exp(y_pred), residuals, 'o');
% xlabel('预测值');
% ylabel('残差');
% title('残差 vs 预测值');
% 
% subplot(1,2,2);
% histogram(residuals, 20);
% title('残差分布');


%计算针对高强钢的R2_gqg
fanwei = [1:21];%数据
% fanwei = [1:16,47:79];%数据2
% fanwei = [1:41];%数据3
y_gqg = Newdata.v50(fanwei);
y_pred_gqg = y_pred_gongshi(fanwei)';
SSE = sum((y_pred_gqg - y_gqg).^2);
SST = sum((y_gqg-mean(y_gqg)).^2);
R2_gqg = 1-SSE/SST;
disp(['R2_gqg = ',num2str(R2_gqg)]);

save("variables_gqg_cuixinyu.mat","a1","a2","a3","R2_gqg");

%% 模块：显示预测偏离较大的数据点
% 计算最终公式预测值与实际值的残差
residuals_gongshi = Newdata.v50 - y_pred_gongshi';  % 原始空间残差
abs_res = abs(residuals_gongshi);

% 设定偏离阈值：残差绝对值大于 2 倍标准差
threshold = 2 * std(abs_res);
large_dev_idx = find(abs_res > threshold);  % 偏离较大的索引

% 输出偏离较大的数据点信息
if ~isempty(large_dev_idx)
    fprintf('\n=== 预测偏离较大的数据点（残差绝对值 > %.2f） ===\n', threshold);
    % 创建一个表格，包含索引、实际值、预测值、残差及主要原始参数
    T_large = table(large_dev_idx, ...
                    Newdata.v50(large_dev_idx), ...
                    y_pred_gongshi(large_dev_idx)', ...
                    residuals_gongshi(large_dev_idx), ...
                    Newdata.h(large_dev_idx), ...
                    Newdata.d(large_dev_idx), ...
                    Newdata.theta(large_dev_idx), ...
                    Newdata.pp(large_dev_idx), ...
                    Newdata.pt(large_dev_idx), ...
                    Newdata.sp(large_dev_idx), ...
                    Newdata.st(large_dev_idx), ...
                    'VariableNames', {'Index', 'Actual_v50', 'Pred_v50', ...
                                      'Residual', 'h_mm', 'd_mm', 'theta_deg', ...
                                      'rho_p', 'rho_t', 'sigma_p', 'sigma_t'});
    disp(T_large);
else
    disp('未发现预测偏离较大的数据点');
end

% 在原始空间对比图上突出显示这些点
figure;  % 创建新图，或使用已存在的图
plot(Newdata.v50, y_pred_gongshi, 'o', 'MarkerFaceColor', [0.5 0.5 0.5], ...
     'MarkerEdgeColor', 'k', 'DisplayName', '全部数据');
hold on;
plot(Newdata.v50(large_dev_idx), y_pred_gongshi(large_dev_idx), 'ro', ...
     'MarkerSize', 8, 'LineWidth', 1.5, 'DisplayName', '偏离较大点');
plot(Newdata.v50, Newdata.v50, '-r', 'DisplayName', 'y=x');
xlabel('试验真实值 m/s');
ylabel('公式预测值 m/s');
title('崔欣雨公式拟合结果对比（突出偏离较大点）');
legend('Location', 'best');
grid on;
hold off;





function v50 = gqg_cuixinyu_modified(h,d,pp,pt,sp,st,theta)
    load("variables_gqg_cuixinyu.mat");
    h = h/100;  %单位，mm->dm
    d = d/100;  %单位，mm->dm    
    mp = pi * (d/10)^3 * pp * 1000 / 6;  %单位，kg
    v50 =  a1* (pp/pt)^a2 * (sp/st)^a3 * d^0.75 * h^0.7 / (mp^0.5 * cosd(theta));
end







