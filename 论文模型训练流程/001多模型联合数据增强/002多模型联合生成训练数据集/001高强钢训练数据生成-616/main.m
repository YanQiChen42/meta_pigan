%联合数据生成
clear,clc,close all;
pp = 17.7;
pt = 7.78;
sp = 980;
st = 1540.4;

% 高强钢拟合系数导入
addpath(genpath('../../001相关公式拟合\001高强钢公式拟合-616\'));
var_demaer = load("variables_gqg_demaer.mat");
var_cuixinyu = load("variables_gqg_cuixinyu.mat");
var_zhangjian = load("variables_gqg_zhangjian.mat");
var_chenzhibin = load("variables_gqg_chenzhibin.mat");
var_huangchangqiang = load("variabes_gqg_huangchangqiang.mat");
rmpath(genpath('../../001相关公式拟合\001高强钢公式拟合-616\'));

Data = [];
i = 1;
for h = 4:1:12
    for d = 4:1:11
        for theta = 0:5:50
            Data.h(i) = h;
            Data.d(i) = d;
            Data.theta(i) = theta;
            Data.chenzhibin(i) = gqg_chenzhibin_modified(h,d,pp,pt,st,theta,var_chenzhibin);
            Data.demaer(i) = gqg_demaer_modified(h,d,pp,theta,var_demaer);
            Data.cuixinyu(i) = gqg_cuixinyu_modified(h,d,pp,pt,sp,st,theta,var_cuixinyu);
            Data.huangchangqiang(i) = gqg_huangchangqiang_modified(h,d,1000*pp,1000*pt,1000000*st,theta,var_huangchangqiang);
            Data.zhangjian(i) = gqg_zhangjian_modified(h,d,pp,pt,sp,st,theta,var_zhangjian);
            i = i+1;
        end
    end
end

Data.chenzhibin = Data.chenzhibin';
Data.cuixinyu = Data.cuixinyu';
Data.demaer =   Data.demaer';
Data.huangchangqiang = Data.huangchangqiang';
Data.zhangjian = Data.zhangjian';

% 计算模型加权平均值
% (1)计算各模型权重
M_R2 = [var_chenzhibin.R2_gqg; var_demaer.R2_gqg; var_huangchangqiang.R2_gqg; var_zhangjian.R2_gqg; var_cuixinyu.R2_gqg];
weights = M_R2 .^2 / sum(M_R2.^2);
% (2)计算纯加权平均模型预测值
Data.Mean = [Data.chenzhibin, Data.demaer, Data.huangchangqiang, Data.zhangjian, Data.cuixinyu] * weights;
% (3)计算IQR方法预测值
predictions = [Data.chenzhibin, Data.demaer, Data.huangchangqiang, Data.zhangjian, Data.cuixinyu];
Data.IQR = iqr_weighted_mean(predictions, weights');
% (4)计算固定阈值筛选后模型预测值
Data.RTMean = weighted_fixed_threshold_filter(predictions, weights', 45);
% (5)计算各模型预测值之间的标准差
Data.std = sqrt((predictions - Data.RTMean).^2 * weights);



% 简单有效的方案
output_gqg = [Data.h(:), Data.d(:), Data.theta(:), ...
              repmat([1540.9, 1086.3, 13.8], length(Data.h), 1), ...
              Data.RTMean(:), Data.std(:)];

% 保存为CSV（最兼容）
writematrix(output_gqg, 'data_gqg_616.csv');

% 或者保存为带标题的Excel文件
headers = {'h', 'd', 'theta', 'param1', 'param2', 'param3', 'relative_threshold', 'std'};
T = array2table(output_gqg, 'VariableNames', headers);
writetable(T, 'data_gqg_616.xlsx');

% % 或者保存为带标题的Excel文件
% headers = {'h', 'd', 'theta', '靶板抗拉强度', '靶板屈服响度', '靶板材料延伸率', '弹道极限速度', '标准差'};
% T = array2table(output_gqg, 'VariableNames', headers);
% writetable(T, '93W侵彻22SiMn2TiB.xlsx');
% rmpath(genpath('E:\武嘉轩\2025\004弹道极限拟合\001Matlab模型公式合集'));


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


function v50 = gqg_demaer_modified(h,d,pp,theta,demaer)
    h = h/100;  %单位，mm->dm
    d = d/100;  %单位，mm->dm
    mp = pi * (d/10)^3 * pp * 1000 / 6;  %单位，kg
    v50 = demaer.a1 * d^0.75 * h^0.7 / (mp^0.5 * cosd(theta));
end

function v50 = gqg_cuixinyu_modified(h,d,pp,pt,sp,st,theta,cuixinyu)
    h = h/100;  %单位，mm->dm
    d = d/100;  %单位，mm->dm    
    mp = pi * (d/10)^3 * pp * 1000 / 6;  %单位，kg
    v50 =  cuixinyu.a1* (pp/pt)^cuixinyu.a2 * (sp/st)^cuixinyu.a3 * d^0.75 * h^0.7 / (mp^0.5 * cosd(theta));
end

function v50 = gqg_zhangjian_modified(h,d,pp,pt,sp,st,theta,zhangjian)
    if h/d < 1
        v50 = zhangjian.a1_1 * (h/d)^zhangjian.a2_1 * (pt/pp)^zhangjian.a3_1 * (st/sp)^zhangjian.a4_1 * secd(theta)^zhangjian.a5_1;
    else
        v50 = zhangjian.a1_2 * (h/d)^zhangjian.a2_2 * (pt/pp)^zhangjian.a3_2 * (st/sp)^zhangjian.a4_2 * secd(theta)^zhangjian.a5_2;
    end
end

function v50 = gqg_chenzhibin_modified(h,d,pp,pt,st,theta,chenzhibin)

    v50 = chenzhibin.a1 * h^chenzhibin.a2 * st^chenzhibin.a3 * pt^chenzhibin.a4 * d^chenzhibin.a5 * pp^chenzhibin.a6 * cosd(theta)^chenzhibin.a7;
end

function v50 = gqg_huangchangqiang_modified(h,d,pp,pt,st,theta,huangchangqiang)
    v50 = huangchangqiang.a1 * (h/d)^huangchangqiang.a2 * pt^0.3 * pp^-0.8 * st^0.5 * secd(theta)^huangchangqiang.a3;
end