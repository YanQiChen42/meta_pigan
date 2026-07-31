% 本脚本用于拟合低碳钢张健公式
clear,clc,close all;

data = readcell("张健公式拟合用试验数据.xlsx");

Newdata.d = cell2mat(data(2:end,2));         %'破片直径'
Newdata.h = cell2mat(data(2:end,4));         %'靶板厚度'
Newdata.theta = cell2mat(data(2:end,5));     %'侵彻角度'
Newdata.v50 = cell2mat(data(2:end,6));       %'极限穿透速度'
Newdata.pp = cell2mat(data(2:end,7));        %'破片密度'
Newdata.pt = cell2mat(data(2:end,8));        %'靶板密度'
Newdata.sp = cell2mat(data(2:end,9));        %'破片极限强度'
Newdata.st = cell2mat(data(2:end,10));       %'靶板极限强度'

Newdata.hd = Newdata.h ./ Newdata.d;        %'弹靶厚度比'
Newdata.length = length(Newdata.d);

xdata = [];
xdata(:,1) = Newdata.h ./ Newdata.d;
xdata(:,2) = Newdata.pt ./ Newdata.pp;
xdata(:,3) = Newdata.st ./ Newdata.sp;
xdata(:,4) = secd(Newdata.theta);
y = log(Newdata.v50);

alpha_1 = 1.0

f1 = find(Newdata.hd<alpha_1);

log_x1_1 = log(xdata(f1,1));    % log(h/d)
log_x2_1 = log(xdata(f1,2));    % log(ρ_t/ρ_p)
log_x3_1 = log(xdata(f1,3));    % log(σ_st/σ_sp)
log_x4_1 = log(xdata(f1,4));    % log(sec(theta))
y1 = y(f1);

f2 = find(Newdata.hd>=alpha_1);

log_x1_2 = log(xdata(f2,1));    % log(h/d)
log_x2_2 = log(xdata(f2,2));    % log(ρ_t/ρ_p)
log_x3_2 = log(xdata(f2,3));    % log(σ_st/σ_sp)
log_x4_2 = log(xdata(f2,4));    % log(sec(theta))
y2 = y(f2);



% 构造数据表（Table）
tbl = table(log_x1_1, log_x2_1, log_x3_1, log_x4_1, y1, 'VariableNames', {'log_x1_1', 'log_x2_1', 'log_x3_1', 'log_x4_1', 'y1'});
mdl1 = fitlm(tbl, ['y1 ~ 1 + log_x1_1 + log_x2_1 + log_x3_1 + log_x4_1']);
beta1 = mdl1.Coefficients.Estimate;

% 计算 a1, a2, a3, a4, a5
a1_1 = exp(beta1(1));
a2_1 = beta1(2);
a3_1 = beta1(3);
a4_1 = beta1(4);
a5_1 = beta1(5);

disp(mdl1); % 显示回归统计信息
disp(['拟合结果: a1_1 = ', num2str(a1_1), ', a2_1 = ', num2str(a2_1), ', a3_1 = ', num2str(a3_1), ', a4_1 = ', num2str(a4_1), ', a5_1 = ', num2str(a5_1)]);

% 构造数据表（Table）
tbl = table(log_x1_2, log_x2_2, log_x3_2, log_x4_2, y2, 'VariableNames', {'log_x1_2', 'log_x2_2', 'log_x3_2', 'log_x4_2', 'y2'});
mdl2 = fitlm(tbl, ['y2 ~ 1 + log_x1_2 + log_x2_2 + log_x3_2 + log_x4_2']);
beta2 = mdl2.Coefficients.Estimate;

% 计算 a1, a2, a3, a4, a5
a1_2 = exp(beta2(1));
a2_2 = beta2(2);
a3_2 = beta2(3);
a4_2 = beta2(4);
a5_2 = beta2(5);

disp(mdl2); % 显示回归统计信息
disp(['拟合结果: a1_2 = ', num2str(a1_2), ', a2_2 = ', num2str(a2_2), ', a3_2 = ', num2str(a3_2), ', a4_2 = ', num2str(a4_2), ', a5_2 = ', num2str(a5_2)]);
save("variables_dtg_zhangjian.mat","a1_1","a2_1","a3_1","a4_1","a5_1","a1_2","a2_2","a3_2","a4_2","a5_2","alpha_1");

y_pred_1 =[ones(length(f1),1), log_x1_1, log_x2_1, log_x3_1, log_x4_1] * beta1;
y_pred_2 =[ones(length(f2),1), log_x1_2, log_x2_2, log_x3_2, log_x4_2] * beta2;


% 绘制实际值 vs 预测值（对数空间）
% figure(1);
% plot(y1, y_pred_1, 'o');
% xlabel('Actual log(v_{50})');
% ylabel('Predicted log(v_{50})');
% title(['Log-Space Fit (h/d<',num2str(alpha_1), ')']);
% grid on;
% 
% figure(2);
% plot(y2, y_pred_2, 'o');
% xlabel('Actual log(v_{50})');
% ylabel('Predicted log(v_{50})');
% title(['Log-Space Fit (h/d>=',num2str(alpha_1),')']);
% grid on;


% 绘制原始空间 v50 的实际值 vs 预测值
% figure(3);
% plot(Newdata.v50(f1), exp(y_pred_1), 'o');
% xlabel('Actual v_{50}');
% ylabel('Predicted v_{50}');
% title(['Original-Space Fit (h/d<',num2str(alpha_1), ')']);
% grid on;
% 
% figure(4);
% plot(Newdata.v50(f2), exp(y_pred_2), 'o');
% xlabel('Actual v_{50}');
% ylabel('Predicted v_{50}');
% title(['Original-Space Fit (h/d>=',num2str(alpha_1),')']);
% grid on;


% 绘制原始空间 v50 的实际值 vs 公式预测值
for i = 1:Newdata.length
    y_pred_gongshi(i) = dtg_zhangjian_modified(Newdata.h(i),Newdata.d(i),Newdata.pp(i)*1000,Newdata.pt(i)*1000,Newdata.sp(i),Newdata.st(i),Newdata.theta(i));
end

% figure(5);
% plot(Newdata.v50, y_pred_gongshi, 'o');
% xlabel('Actual v_{50}');
% ylabel('Predicted v_{50}');
% title('Original-Space Fit');
% grid on;

%按照靶板材料进行拟合
figure;
plot(Newdata.v50(1:22), y_pred_gongshi(1:22), 'ok');
hold on;
plot(Newdata.v50(23:33), y_pred_gongshi(23:33), 'or');
hold on;
plot(Newdata.v50(34:52), y_pred_gongshi(34:52),'*b');
hold on;
plot(Newdata.v50(53:end), y_pred_gongshi(53:end),'+g');
hold on;
plot(Newdata.v50,Newdata.v50,'-r');
legend("22SiMn2TiB","Q345E","铝合金","Q235A","y=x");
xlabel('试验真实值 m/s');
ylabel('公式预测值 m/s');
% title('张健公式拟合结果对比');
grid on;

%% 探究弹靶厚度比对拟合结果的影响
figure;
for i = 1:length(Newdata.v50)
    if Newdata.h(i) / Newdata.d(i) < alpha_1
        plot(Newdata.v50(i), y_pred_gongshi(i), 'ok');
        hold on;
    end
    if Newdata.h(i) / Newdata.d(i) >=alpha_1
        plot(Newdata.v50(i), y_pred_gongshi(i), '*b');
        hold on;
    end
end


% 计算 R² %https://blog.csdn.net/qq_45355712/article/details/129195716
SSE = sum((Newdata.v50 - y_pred_gongshi').^2);
SST = sum((Newdata.v50- mean(Newdata.v50)).^2);
R2 = 1 - SSE / SST;

disp(['R² = ', num2str(R2)]);

%计算针对高强钢的R2_dtg
y_dtg = Newdata.v50(53:end);
y_pred_dtg = y_pred_gongshi(53:end)';
SSE = sum((y_pred_dtg - y_dtg).^2);
SST = sum((y_dtg-mean(y_dtg)).^2);
R2_dtg = 1-SSE/SST;
disp(['R2_dtg = ',num2str(R2_dtg)]);


save("variables_dtg_zhangjian.mat","a1_1","a2_1","a3_1","a4_1","a5_1","a1_2","a2_2","a3_2","a4_2","a5_2","alpha_1","R2_dtg");


function v50 = dtg_zhangjian_modified(h,d,pp,pt,sp,st,theta)
    load("variables_dtg_zhangjian.mat");
    if h/d < alpha_1
        v50 = a1_1 * (h/d)^a2_1 * (pt/pp)^a3_1 * (st/sp)^a4_1 * secd(theta)^a5_1;
    else
        v50 = a1_2 * (h/d)^a2_2 * (pt/pp)^a3_2 * (st/sp)^a4_2 * secd(theta)^a5_2;
    end
end









