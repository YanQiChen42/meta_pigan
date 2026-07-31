%联合数据生成
clear,clc,close all;
pp = 17.7;
pt = 7.78;
sp = 980;
st = 451.7;
yp = 731;
yt = 274;

Et = 203000000000;  %单位,Pa
Ct = sqrt(Et/(pt*1000));    %单位,m/s

deltaT = 0.337;
deltaP = 0.215;

addpath(genpath('../../001相关公式拟合\003低碳钢公式拟合-Q235A'));

var_demaer = load("variables_dtg_demaer.mat");
var_zhangjian = load("variables_dtg_zhangjian.mat");
var_chenzhibin = load("variables_dtg_chenzhibin.mat");
var_huangchangqiang = load("variabes_dtg_huangchangqiang.mat");
var_wright = load("variables_dtg_wright.mat");

Data = [];
i = 1;
for h = 4:1:12
    for d = 4:1:11
        for theta = 0:5:50
            Data.h(i) = h;
            Data.d(i) = d;
            Data.theta(i) = theta;
            
            Data.chenzhibin(i) = dtg_chenzhibin_modified(h,d,pp,pt,st,theta,var_chenzhibin);
            
            Data.demaer(i) = dtg_demaer_modified(h,d,pp,theta,var_demaer);
            
            Data.wright(i) = dtg_wright_modified(h,d,1000*pp,1000*pt,sp,st,yp,yt,theta,var_wright);
            
            Data.huangchangqiang(i) = dtg_huangchangqiang_modified(h,d,1000*pp,1000*pt,1000000*st,theta,var_huangchangqiang);
            
            Data.wuxinmin(i) = dtg_zhangjian_modified(h,d,pp,pt,sp,st,theta,var_zhangjian);
            
            Data.liutielei(i) = dtg_liutielei(h,d,1000*pp,1000*pt,yp,st,Ct,deltaT,deltaP,theta);
            i = i+1;
        end
    end
end

Data.chenzhibin = Data.chenzhibin';
Data.wright = Data.wright';
Data.demaer = Data.demaer';
Data.huangchangqiang = Data.huangchangqiang';
Data.wuxinmin = Data.wuxinmin';
Data.liutielei = Data.liutielei';

% 计算模型加权平均值
% (1)计算各模型权重
M_R2 = [var_demaer.R2_dtg; var_huangchangqiang.R2_dtg; var_chenzhibin.R2_dtg; var_zhangjian.R2_dtg; var_wright.R2_dtg; 0.9525];
weights = M_R2 .^2 / sum(M_R2.^2);
% (2)计算纯加权平均模型预测值
Data.Mean = [Data.demaer, Data.huangchangqiang, Data.chenzhibin, Data.wuxinmin, Data.wright, Data.liutielei] * weights;
% (3)计算IQR方法预测值
predictions = [Data.demaer, Data.huangchangqiang, Data.chenzhibin, Data.wuxinmin, Data.wright, Data.liutielei];
Data.IQR = iqr_weighted_mean(predictions, weights');
% (4)计算固定阈值筛选后模型预测值
Data.RTMean = weighted_fixed_threshold_filter(predictions, weights', 15);
% (5)计算各模型预测值之间的标准差
Data.std = sqrt((predictions - Data.RTMean).^2 * weights);


% 简单有效的方案
output_dtg = [Data.h(:), Data.d(:), Data.theta(:), ...
              repmat([st, yt, deltaT*100], length(Data.h), 1), ...
              Data.RTMean(:), Data.std(:)];

% save("data_dtg.xls","output_dtg",'-ascii','-tabs');
% 保存为CSV（最兼容）
writematrix(output_dtg, 'data_dtg_Q235A.csv');

% % 或者保存为带标题的Excel文件
% headers = {'h', 'd', 'theta', 'param1', 'param2', 'param3', 'relative_threshold', 'std'};
% T = array2table(output_dtg, 'VariableNames', headers);
% writetable(T, 'data_dtg_Q235A.xlsx');

% 或者保存为带标题的Excel文件
headers = {'h', 'd', 'theta', '靶板抗拉强度', '靶板屈服响度', '靶板材料延伸率', '弹道极限速度', '标准差'};
T = array2table(output_dtg, 'VariableNames', headers);
writetable(T, 'data_dtg_Q235A.xlsx');

rmpath(genpath('../../001相关公式拟合\003低碳钢公式拟合-Q235A'));


%% 低碳钢公式修改
function filtered_mean = iqr_weighted_mean(predictions, weights)
    % predictions: n×5 矩阵，每列代表一个模型的预测值
    % weights: 1×5 向量，代表每个模型的权重（如 R² 权重）
    
    [n, num_models] = size(predictions);
    filtered_mean = zeros(n, 1);
    
    for i = 1:n
        current_preds = predictions(i, :);
        
        % 计算 IQR 范围
        Q1 = quantile(current_preds, 0.25);
        Q3 = quantile(current_preds, 0.75);
        IQR = Q3 - Q1;
        
        lower_bound = Q1 - 1.5 * IQR;
        upper_bound = Q3 + 1.5 * IQR;
        
        % 获取有效预测及其权重
        valid_mask = (current_preds >= lower_bound) & (current_preds <= upper_bound);
        valid_preds = current_preds(valid_mask);
        valid_weights = weights(valid_mask);
        
        % 加权平均
        if ~isempty(valid_preds)
            filtered_mean(i) = sum(valid_preds .* valid_weights) / sum(valid_weights);
        else
            % 如果所有数据都被剔除，则返回加权中位数（更鲁棒）
            filtered_mean(i) = weightedMedian(current_preds, weights);
        end
    end
end

function filtered_mean = weighted_fixed_threshold_filter(predictions, weights, percent_threshold)
    % weights: 1×5 向量，代表各模型权重
    
    [n, num_models] = size(predictions);
    filtered_mean = zeros(n, 1);
    
    for i = 1:n
        current_preds = predictions(i, :);
        weighted_mean = sum(current_preds .* weights) / sum(weights); % 加权均值作为基准
        median_val = median(current_preds);
        % 计算相对偏差
        rel_dev = abs(current_preds - median_val) / median_val * 100;
        
        % 剔除异常值，但保留高权重模型（即使略超阈值）
        valid_mask = (rel_dev <= percent_threshold) | (weights > 1.02/(length(weights))); % 假设权重1.02/(length(weights)为高权重
        valid_preds = current_preds(valid_mask);
        valid_weights = weights(valid_mask);
        
        if ~isempty(valid_preds)
            filtered_mean(i) = sum(valid_preds .* valid_weights) / sum(valid_weights);
        else
            filtered_mean(i) = weighted_mean; % 回退到全局加权均值
        end
    end
end

function v50 = dtg_demaer_modified(h,d,pp,theta,demaer)
    h = h/100;  %单位，mm->dm
    d = d/100;  %单位，mm->dm
    mp = pi * (d/10)^3 * pp * 1000 / 6;  %单位，kg
    v50 = demaer.a1 * d^0.75 * h^0.7 / (mp^0.5 * cosd(theta));
end

function v50 = dtg_wright_modified(h,d,pp,pt,sp,st,yp,yt,theta,wright)
    v50 = sqrt(0.5 *(sp+yp)*1000000 * wright.k1 * (h*secd(theta)/d)^wright.k2 * ((sp+yp)/(st+yt))^wright.k3 * (pp/pt)^wright.k4 / pp);
end


function v50 = dtg_zhangjian_modified(h,d,pp,pt,sp,st,theta,zhangjian)
    if h/d < zhangjian.alpha_1
        v50 = zhangjian.a1_1 * (h/d)^zhangjian.a2_1 * (pt/pp)^zhangjian.a3_1 * (st/sp)^zhangjian.a4_1 * secd(theta)^zhangjian.a5_1;
    else
        v50 = zhangjian.a1_2 * (h/d)^zhangjian.a2_2 * (pt/pp)^zhangjian.a3_2 * (st/sp)^zhangjian.a4_2 * secd(theta)^zhangjian.a5_2;
    end
end

function v50 = dtg_chenzhibin_modified(h,d,pp,pt,st,theta,chenzhibin)
    v50 = chenzhibin.a1 * h^chenzhibin.a2 * st^chenzhibin.a3 * pt^chenzhibin.a4 * d^chenzhibin.a5 * pp^chenzhibin.a6 * cosd(theta)^chenzhibin.a7;
end

function v50 = dtg_huangchangqiang_modified(h,d,pp,pt,st,theta,huangchangqiang)
    v50 = huangchangqiang.a1 * (h/d)^huangchangqiang.a2 * pt^0.3 * pp^-0.8 * st^0.5 * secd(theta)^huangchangqiang.a3;
end