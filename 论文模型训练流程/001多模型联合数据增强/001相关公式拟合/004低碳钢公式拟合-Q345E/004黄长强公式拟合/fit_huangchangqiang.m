%% 本脚本用于拟合低碳钢黄长强公式
clear,clc,close all;


data = readcell("黄长强公式拟合用试验数据Q345E.xlsx");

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
save("variabes_dtg_huangchangqiang.mat","a1","a2","a3");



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


% figure;
% plot(Newdata.v50(1:22), exp(y_pred(1:22)), 'ok');
% hold on;
% plot(Newdata.v50(23:52), exp(y_pred(23:52)), 'or');
% hold on;
% plot(Newdata.v50(53:63), exp(y_pred(53:63)),'*b');
% hold on;
% plot(Newdata.v50(64:end), exp(y_pred(64:end)),'+g');
% hold on;
% plot(Newdata.v50,Newdata.v50,'-r');
% legend("616","装甲钢","低碳钢","铝合金");
% xlabel('Actual v_{50}');
% ylabel('Predicted v_{50}');
% title('Original-Space Fit');
% grid on;



for i = 1:length(Newdata.h)
    y_pred_gongshi(i) = dtg_huangchangqiang_modified(Newdata.h(i),Newdata.d(i),1000*Newdata.pp(i),1000*Newdata.pt(i),1000000*Newdata.st(i),Newdata.theta(i));
end
% 绘制原始空间 v50 的实际值 vs 预测值
figure;
plot(Newdata.v50(1:end),y_pred_gongshi(1:end), 'o');
hold on;
% plot(Newdata.v50(19:end),y_pred_gongshi(19:end), 'o');
% hold on;
xlabel('试验真实值 m/s');
ylabel('公式预测值 m/s');
% title('黄长强公式预测对比结果');
grid on;
hold on;
plot(exp(ydata),exp(ydata),"-r");
legend("Q235A",'y=x');

%计算针对高强钢的R2_gqg
y_gqg = Newdata.v50;
y_pred_gqg = y_pred_gongshi';
SSE = sum((y_pred_gqg - y_gqg).^2);
SST = sum((y_gqg-mean(y_gqg)).^2);
R2_dtg = 1-SSE/SST;
disp(['R2_dtg = ',num2str(R2_dtg)]);

save("variabes_dtg_huangchangqiang.mat","a1","a2","a3","R2_dtg");


function v50 = dtg_huangchangqiang_modified(h,d,pp,pt,st,theta)
    load("variabes_dtg_huangchangqiang.mat");
    v50 = a1 * (h/d)^a2 * pt^0.3 * pp^-0.8 * st^0.5 * secd(theta)^a3;
end


