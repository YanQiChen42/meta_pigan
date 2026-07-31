clear,clc,close all;


data = readcell("刘铁磊公式验证用试验数据.xlsx");

Newdata.d = cell2mat(data(2:end,2));         %'破片直径'
Newdata.h = cell2mat(data(2:end,4));         %'靶板厚度'
Newdata.theta = cell2mat(data(2:end,5));     %'侵彻角度'
Newdata.v50 = cell2mat(data(2:end,6));       %'极限穿透速度'
Newdata.pp = cell2mat(data(2:end,7));        %'破片密度'
Newdata.pt = cell2mat(data(2:end,8));        %'靶板密度'
Newdata.sp = cell2mat(data(2:end,9));        %'破片极限强度'
Newdata.st = cell2mat(data(2:end,10));       %'靶板极限强度'

y_dtg = Newdata.v50(1:end);

yp = 731;
Et = 203000000000;  %单位,Pa
Ct = sqrt(Et/(7.85*1000));    %单位,m/s
deltaT = 0.337;
deltaP = 0.133;
for i = 1:length(Newdata.h)
    liutieleiYC(i) = dtg_liutielei(Newdata.h(i),Newdata.d(i),1000*Newdata.pp(i),1000*Newdata.pt(i),yp,Newdata.st(i),Ct,deltaT,deltaP,Newdata.theta(i));
end
SSEll = sum((liutieleiYC' - y_dtg).^2);
SSTll = sum((y_dtg - mean(y_dtg)).^2);
R2_dtgll = 1 - SSEll/SSTll

% 绘图模块：真实值与预测值对比
figure
% 散点图：真实值 vs 预测值
plot(y_dtg, liutieleiYC', '.b',"MarkerSize",10);
hold on;

% 添加 y = x 参考线（理想预测线）
min_val = min([y_dtg; liutieleiYC']);
max_val = max([y_dtg; liutieleiYC']);
plot([min_val, max_val], [min_val, max_val], 'r--', 'LineWidth', 1);

% 设置坐标轴与标签
xlabel('试验真实值 m/s');
ylabel('公式预测值 m/s');
% title('德马尔公式预测值与真实值对比');
legend('数据点', 'y=x', 'Location', 'best');
grid on;
axis equal;   % 使坐标轴比例一致，便于观察偏离程度

% 在图上添加 R² 数值
% text(min_val + 0.05*(max_val-min_val), max_val - 0.05*(max_val-min_val), ...
%     sprintf('R² = %.4f', R2_dtgll), 'FontSize', 10, 'BackgroundColor', 'w');