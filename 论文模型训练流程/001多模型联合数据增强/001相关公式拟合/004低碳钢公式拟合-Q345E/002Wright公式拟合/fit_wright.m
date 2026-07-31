% 本脚本用于拟合低碳钢wright公式
clear,clc,close all;

data = readcell("wright公式拟合用试验数据Q345E.xlsx");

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
    y_pred_gongshi(i) = dtg_wright_modified(Newdata.h(i),Newdata.d(i),Newdata.pp(i)*1000,Newdata.pt(i)*1000,Newdata.sp(i),Newdata.st(i),Newdata.yp(i),Newdata.yt(i),Newdata.theta(i));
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
% plot(Newdata.v50(1:22),y_pred_gongshi(1:22), 'ok');
% hold on;
% plot(Newdata.v50(23:30),y_pred_gongshi(23:30), '*r');
% hold on;
% plot(Newdata.v50(31:40),y_pred_gongshi(31:40), '.b',"MarkerSize",15);
% hold on;
% plot(Newdata.v50(41:75),y_pred_gongshi(41:75), '+m');
% hold on;
% % plot(Newdata.v50(76:end),y_pred_gongshi(76:end), 'xg');
% % hold on;
% xlabel('试验真实值 m/s');
% ylabel('公式预测值 m/s');
% % title(['wright公式拟合结果对比']);
% grid on;
% hold on;
% plot(Newdata.v50,Newdata.v50,"-r")
% legend("22SiMn2TiB","Q345E","铝合金","Q235A","y=x");%,"2π装甲钢"


%计算针对低碳钢的R2_dtg
% range = [23:30, 41:75];%适用于数据2
range = [1:8];%适用于数据Q345E


y_dtg = Newdata.v50(range);
y_pred_dtg = y_pred_gongshi(range)';
SSE = sum((y_pred_dtg - y_dtg).^2);
SST = sum((y_dtg-mean(y_dtg)).^2);
R2_dtg = 1-SSE/SST;
disp(['R2_dtg = ',num2str(R2_dtg)]);
save("variables_dtg_wright.mat","k1","k2","k3","k4","R2_dtg");

function v50 = dtg_wright_modified(h,d,pp,pt,sp,st,yp,yt,theta)
    load("variables_dtg_wright.mat");
    v50 = sqrt(0.5 *(sp+yp)*1000000 * k1 * (h*secd(theta)/d)^k2 * ((sp+yp)/(st+yt))^k3 * (pp/pt)^k4 / pp);
end


