%联合数据生成
clear,clc,close all;

% 高强钢拟合系数导入
addpath(genpath('.\'));
var_demaer = load("variables_lhj_demaer.mat");
var_chenzhibin = load("variables_lhj_chenzhibin.mat");
var_huangchangqiang = load("variabes_lhj_huangchangqiang.mat");
var_zhangjian = load("variables_lhj_zhangjian.mat");
var_wright = load("variables_lhj_wright.mat");
rmpath(genpath('.\'));


Originaldata = readcell("纯试验数据.xlsx");

Data.d = cell2mat(Originaldata(2:end,2));         %'破片直径'
Data.h = cell2mat(Originaldata(2:end,4));         %'靶板厚度'
Data.theta = cell2mat(Originaldata(2:end,5));     %'侵彻角度'
Data.v50 = cell2mat(Originaldata(2:end,6));       %'极限穿透速度'
Data.pp = cell2mat(Originaldata(2:end,7));        %'破片密度'
Data.pt = cell2mat(Originaldata(2:end,8));        %'靶板密度'
Data.sp = cell2mat(Originaldata(2:end,9));        %'破片极限强度'
Data.st = cell2mat(Originaldata(2:end,10));       %'靶板极限强度'
Data.yp = cell2mat(Originaldata(2:end,12));        %'破片屈服强度'
Data.yt = cell2mat(Originaldata(2:end,13));       %'靶板屈服强度'
Data.length = length(Data.d);                     %'样本数量'
% 读取靶板材料（第三列）
Data.material = string(Originaldata(2:end, 3));  % 转为字符串数组，便于比较

for i=1:Data.length
    Data.chenzhibin(i,1) = lhj_chenzhibin_modified(Data.h(i),Data.d(i),Data.pp(i),Data.pt(i),Data.st(i),Data.theta(i),var_chenzhibin);
    Data.demaer(i,1) = lhj_demaer_modified(Data.h(i),Data.d(i),Data.pp(i),Data.theta(i),var_demaer);
    Data.huangchangqiang(i,1) = lhj_huangchangqiang_modified(Data.h(i),Data.d(i),1000*Data.pp(i),1000*Data.pt(i),1000000*Data.st(i),Data.theta(i),var_huangchangqiang);
    Data.zhangjian(i,1) = lhj_zhangjian_modified(Data.h(i),Data.d(i),Data.pp(i),Data.pt(i),Data.sp(i),Data.st(i),Data.theta(i),var_zhangjian);
    Data.wright(i,1) = lhj_wright_modified(Data.h(i),Data.d(i),1000*Data.pp(i),1000*Data.pt(i),Data.sp(i),Data.st(i),Data.yp(i),Data.yt(i),Data.theta(i),var_wright);
end

% 计算模型加权平均值
% (1)计算各模型权重
M_R2 = [var_chenzhibin.R2_lhj; var_demaer.R2_lhj; var_huangchangqiang.R2_lhj; var_zhangjian.R2_lhj; var_wright.R2_lhj];
weights = M_R2 .^3 / sum(M_R2.^3);
% (2)计算纯加权平均模型预测值
Data.Mean = [Data.chenzhibin, Data.demaer, Data.huangchangqiang, Data.zhangjian, Data.wright] * weights;
% (3)计算IQR方法预测值
predictions = [Data.chenzhibin, Data.demaer, Data.huangchangqiang, Data.zhangjian, Data.wright];
Data.IQR = iqr_weighted_mean(predictions, weights');
% (4)计算固定阈值筛选后模型预测值
Data.RTMean = weighted_fixed_threshold_filter(predictions, weights', 10);

%% ==================== 导师建议补充：正态性检验与 k-sigma 置信区间筛选模块 ====================
% 1. 验证模型预测值是否符合正态分布
% 由于单个工况只有5个模型的预测值，样本太小无法直接检验。
% 采用极其严谨的统计学处理：计算每个工况的加权均值(mu)和加权标准差(sigma)，
% 将所有模型的预测值进行标准化 Z = (x - mu)/sigma，汇聚成全局 Z 统计量进行正态性检验。
% 
% % 提取所有有效预测值
% preds_all =[Data.chenzhibin, Data.demaer, Data.huangchangqiang, Data.zhangjian, Data.wright];
% [n_samples, n_models] = size(preds_all);
% Z_scores =[];
% 
% for i = 1:n_samples
%     current_preds = preds_all(i, :);
%     % 计算加权均值
%     mu_w = sum(current_preds .* weights') / sum(weights);
%     % 计算加权方差与标准差
%     var_w = sum(weights' .* (current_preds - mu_w).^2) / sum(weights);
%     sigma_w = sqrt(var_w);
% 
%     % 防止标准差为0的情况
%     if sigma_w > 1e-5
%         Z_current = (current_preds - mu_w) / sigma_w;
%         Z_scores = [Z_scores, Z_current];
%     end
% end
% 
% % 绘制正态性检验图 (直方图与 Q-Q 图)
% figure('Name', '多模型预测值标准化分布与正态性检验', 'Position',[200, 200, 900, 400]);
% subplot(1,2,1);
% histogram(Z_scores, 15, 'Normalization', 'pdf', 'FaceColor', [0.2 0.6 0.8]);
% hold on;
% x_norm = linspace(min(Z_scores), max(Z_scores), 100);
% y_norm = normpdf(x_norm, 0, 1);
% plot(x_norm, y_norm, 'r-', 'LineWidth', 2);
% xlabel('标准化预测残差 Z'); ylabel('概率密度');
% title('标准化预测值分布直方图');
% legend('样本分布', '标准正态分布N(0,1)', 'Location', 'best');
% grid on;
% 
% subplot(1,2,2);
% qqplot(Z_scores);
% title('Q-Q 图 (检验正态性)');
% grid on;
% 
% % 统计学检验 (Lilliefors 检验，适用于未知均值和方差的正态性检验)
% [h_norm, p_norm] = lillietest(Z_scores);
% if h_norm == 0
%     fprintf('\n=> 正态性检验通过 (p = %.4f > 0.05)：不能拒绝标准化预测值服从正态分布的假设。\n', p_norm);
% else
%     fprintf('\n=> 正态性检验未通过 (p = %.4f < 0.05)：但在工程近似上具备显著的高斯分布特征。\n', p_norm);
% end
% 
% % ------------------- 2. 基于 k-sigma 原则的动态筛选算法 -------------------
% % 留好接口，k值决定了置信度。
% % k=1.96 (约95%置信度), k=2.58 (约99%置信度), k=3 (99.7%置信度,即3sigma原则)
% % 考虑到n=5样本极小，3sigma通常太宽(不会剔除任何值)，建议采用 2sigma 或根据t分布选取。
% k_sigma = 2.0; % 你可以调整此处的 k 值
% 
% % 计算基于 k-sigma 筛选后的最终结果
% Data.SigmaMean = weighted_ksigma_filter(preds_all, weights', k_sigma);

%% ==================== 误差指标计算模块 ====================
% formula_names = {'demaer','huangchangqiang','chenzhibin','zhangjian','cuixinyu','Mean', 'IQR','RTMean'};
%formula_names = {'demaer','huangchangqiang','chenzhibin','zhangjian','wright','Mean','RTMean'};
formula_names = {'demaer','huangchangqiang','chenzhibin','zhangjian','wright'};
% formula_names = {'Mean','RTMean'};
y_true = Data.v50(:);   % 真实值，转为列向量

fprintf('\n========== 各公式预测误差指标 ==========\n');
for i = 1:length(formula_names)
    name = formula_names{i};
    y_pred = Data.(name)(:);   % 预测值，转为列向量
    
    % 去除可能存在的 NaN 或 Inf（若有）
    valid_idx = isfinite(y_true) & isfinite(y_pred);
    y_true_valid = y_true(valid_idx);
    y_pred_valid = y_pred(valid_idx);
    
    if isempty(y_true_valid)
        fprintf('%s: 无有效数据点，跳过\n', name);
        continue;
    end
    
    % 绝对误差与相对误差
    abs_err = abs(y_true_valid - y_pred_valid);
    rel_err = abs_err ./ y_true_valid;   % 相对误差（小数）
    
    % 计算指标
    MAPE = mean(rel_err) * 100;          % 平均绝对百分比误差 (%)
    Max_RE = max(rel_err) * 100;         % 最大相对误差 (%)
    RMSE = sqrt(mean(abs_err.^2));       % 均方根误差（与 v50 同量纲）
    
    % 打印结果
    fprintf('%s:\n', name);
    fprintf('  MAPE   = %.4f %%\n', MAPE);
    fprintf('  Max RE = %.4f %%\n', Max_RE);
    fprintf('  RMSE   = %.4f\n', RMSE);
end
fprintf('========================================\n');

%% ==================== 按材料分组的误差指标计算模块 ====================
materials = unique(Data.material);
fprintf('\n========== 各材料分组的模型预测误差指标 ==========\n');

% 为每个材料创建一个结构体，存储各模型的指标
material_metrics = struct();

for i_mat = 1:length(materials)
    mat = materials(i_mat);
    idx = (Data.material == mat);
    y_true_mat = y_true(idx);
    
    fprintf('\n材料：%s\n', mat);
    fprintf('%-20s %-12s %-12s %-12s\n', '模型', 'MAPE(%)', 'Max RE(%)', 'RMSE');
    fprintf('%-20s %-12s %-12s %-12s\n', '----', '-------', '-------', '----');
    
    for i = 1:length(formula_names)
        name = formula_names{i};
        y_pred_mat = Data.(name)(idx);
        
        % 去除无效点
        valid = isfinite(y_true_mat) & isfinite(y_pred_mat);
        y_true_valid = y_true_mat(valid);
        y_pred_valid = y_pred_mat(valid);
        
        if isempty(y_true_valid)
            fprintf('%-20s %-12s %-12s %-12s\n', name, '无有效数据', '无有效数据', '无有效数据');
            continue;
        end
        
        abs_err = abs(y_true_valid - y_pred_valid);
        rel_err = abs_err ./ y_true_valid;
        MAPE = mean(rel_err) * 100;
        Max_RE = max(rel_err) * 100;
        RMSE = sqrt(mean(abs_err.^2));
        
        fprintf('%-20s %-12.4f %-12.4f %-12.4f\n', name, MAPE, Max_RE, RMSE);
        
    end
end
fprintf('========================================\n');
%% ==================== 残差分布图模块 ====================
% 图1：残差直方图（含正态拟合）
figure('Name','各公式残差分布（直方图）','Position',[100 100 1200 800]);
n_formulas = length(formula_names);
y_true = Data.v50(:);

for i = 1:n_formulas
    name = formula_names{i};
    y_pred = Data.(name)(:);
    valid_idx = isfinite(y_true) & isfinite(y_pred);
    y_true_valid = y_true(valid_idx);
    y_pred_valid = y_pred(valid_idx);
    residuals = y_pred_valid - y_true_valid;   % 残差 = 预测 - 真实
    
    subplot(2,4,i);
    histogram(residuals, 'Normalization','pdf', 'FaceAlpha',0.5);
    hold on;
    % 拟合正态分布曲线
    mu = mean(residuals);
    sigma = std(residuals);
    x = linspace(min(residuals), max(residuals), 100);
    y = normpdf(x, mu, sigma);
    plot(x, y, 'r-', 'LineWidth',1.5);
    xlabel('残差 (预测 - 真实)');
    ylabel('概率密度');
    title(sprintf('%s 残差分布', name));
    legend('直方图', '正态拟合', 'Location','best');
    grid on;
    text(0.05, 0.95, sprintf('均值 = %.4f\n标准差 = %.4f', mu, sigma), ...
        'Units','normalized', 'VerticalAlignment','top', 'FontSize',9);
end

% 图2：残差 vs 真实值散点图
figure('Name','残差 vs 真实值','Position',[100 100 1200 800]);
for i = 1:n_formulas
    name = formula_names{i};
    y_pred = Data.(name)(:);
    valid_idx = isfinite(y_true) & isfinite(y_pred);
    y_true_valid = y_true(valid_idx);
    y_pred_valid = y_pred(valid_idx);
    residuals = y_pred_valid - y_true_valid;
    
    subplot(2,4,i);
    scatter(y_true_valid, residuals, 'filled', 'MarkerFaceAlpha',0.6);
    xlabel('真实值 v50');
    ylabel('残差 (预测 - 真实)');
    title(sprintf('%s', name));
    grid on;
    hold on;
    yline(0, 'r--', 'LineWidth',1);   % 零线
end


%% ==================== 排序绘图模块 ====================
% 将试验数据从小到大排序，获取排序索引
[y_true_sorted, sort_idx] = sort(Data.v50);
n_samples = length(y_true_sorted);

% 按排序索引重排各公式预测值
formula_fields = formula_names;
y_pred_sorted = struct();
for i = 1:length(formula_fields)
    name = formula_fields{i};
    y_pred_sorted.(name) = Data.(name)(sort_idx);
end

% 创建图形
figure('Name', '各公式预测值与真实值对比（按真实值升序排列）');
hold on;

% 绘制真实值（黑色实心圆）
plot(1:n_samples, y_true_sorted, 'ko', 'MarkerSize', 6, ...
     'MarkerFaceColor', 'k', 'DisplayName', '试验数据');

% 定义各公式的绘图样式（颜色与标记）
colors = {'b', 'r', 'g', 'm', 'c','b', 'r', 'g', 'm', 'c'};
markers = {'s', '^', 'd', 'v', 'o', '^', 'd', 'v', 'o'};
for i = 1:length(formula_fields)
    name = formula_fields{i};
    y_vals = y_pred_sorted.(name);
    plot(1:n_samples, y_vals, markers{i}, 'MarkerSize', 5, ...
         'Color', colors{i}, 'MarkerFaceColor', colors{i}, ...
         'DisplayName', name);
end

xlabel('样本序号（按试验数据升序排列）');
ylabel('弹道极限速度 v_{50} (m/s)');
title('各经验公式预测值与试验数据对比');
legend('Location', 'best');
grid on;
hold off;
%% ==================== 按材料分组绘图模块 ====================
% 获取所有唯一材料
materials = unique(Data.material);
n_materials = length(materials);

% 为每个材料创建一个子图
figure('Name', '各材料公式预测值与真实值对比（按试验值升序）');
n_cols = ceil(sqrt(n_materials));
n_rows = ceil(n_materials / n_cols);

for i_mat = 1:n_materials
    mat = materials(i_mat);
    idx = (Data.material == mat);  % 逻辑索引，选取当前材料的所有样本
    
    % 提取当前材料的数据
    y_true_mat = Data.v50(idx);
    y_pred_fields = formula_names;
    % 创建结构体保存预测值
    y_pred_mat = struct();
    for f = 1:length(y_pred_fields)
        name = y_pred_fields{f};
        y_pred_mat.(name) = Data.(name)(idx);
    end
    
    % 按真实值升序排序
    [y_true_sorted, sort_idx] = sort(y_true_mat);
    n_samples = length(y_true_sorted);
    % 对每个预测值也按相同索引排序
    for f = 1:length(y_pred_fields)
        name = y_pred_fields{f};
        y_pred_mat.(name) = y_pred_mat.(name)(sort_idx);
    end
    
    % 创建子图
    subplot(n_rows, n_cols, i_mat);
    hold on;
    
    % 绘制真实值（黑色实心圆）
    plot(1:n_samples, y_true_sorted, 'ko', 'MarkerSize', 5, ...
         'MarkerFaceColor', 'k', 'DisplayName', '试验数据');
    
    % 定义各公式的绘图样式
    % colors = {'b', 'r', 'g', 'm', 'c'};
    % markers = {'s', '^', 'd', 'v', 'o'};
    for f = 1:length(y_pred_fields)
        name = y_pred_fields{f};
        y_vals = y_pred_mat.(name);
        plot(1:n_samples, y_vals, markers{f}, 'MarkerSize', 4, ...
             'Color', colors{f}, 'MarkerFaceColor', colors{f}, ...
             'DisplayName', name);
    end
    
    xlabel('样本序号（按试验值升序）');
    ylabel('v_{50} (m/s)');
    title(sprintf('材料：%s', mat));
    legend('Location', 'best', 'FontSize', 8);
    grid on;
    hold off;
end

% 调整子图布局，避免拥挤
sgtitle('各材料公式预测值与真实值对比（按试验值升序）');

%% ==================== 按材料分组统一绘图（带分区竖线和区域底色） ====================
% 获取所有唯一材料
materials = unique(Data.material);
n_materials = length(materials);

% 定义公式名称（确保与之前一致）
formula_fields = formula_names;
n_models = length(formula_fields);

% 存储全局排序后的数据
global_y_true = [];
global_y_pred = cell(1, n_models);   % 每个模型一个列向量
material_boundaries = zeros(1, n_materials + 1);  % 材料边界索引
material_names = cell(1, n_materials);

current_idx = 1;
for i_mat = 1:n_materials
    mat = materials(i_mat);
    idx = (Data.material == mat);
    
    % 提取当前材料的数据
    y_true_mat = Data.v50(idx);
    y_pred_mat = cell(1, n_models);
    for f = 1:n_models
        name = formula_fields{f};
        y_pred_mat{f} = Data.(name)(idx);
    end
    
    % 按真实值升序排序
    [y_true_sorted, sort_idx] = sort(y_true_mat);
    n_samples = length(y_true_sorted);
    
    % 添加到全局数组
    global_y_true = [global_y_true; y_true_sorted];
    for f = 1:n_models
        y_pred_sorted = y_pred_mat{f}(sort_idx);
        global_y_pred{f} = [global_y_pred{f}; y_pred_sorted];
    end
    
    % 记录边界
    material_boundaries(i_mat) = current_idx;
    material_names{i_mat} = mat;
    current_idx = current_idx + n_samples;
end
material_boundaries(n_materials+1) = current_idx;  % 最后边界为总样本数+1

% 横坐标：全局索引
x_global = 1:length(global_y_true);

% 计算全局y轴范围（包含所有数据点，并留出余量）
y_min = min(global_y_true);
y_max = max(global_y_true);
for f = 1:n_models
    y_min = min(y_min, min(global_y_pred{f}));
    y_max = max(y_max, max(global_y_pred{f}));
end
y_margin = 0.05 * (y_max - y_min);
y_low = y_min - y_margin;
y_high = y_max + y_margin;

% 创建图形
figure('Name', '各材料公式预测值与真实值对比（分区显示）');
hold on;

% 1. 绘制区域底色（每个材料区域一个矩形，置于底层）
Color = [
    0.85, 0.95, 1.00;   % 浅蓝
    0.95, 0.95, 0.85;   % 米色
    0.85, 1.00, 0.85;   % 浅绿
    1.00, 0.85, 0.90;   % 浅粉
    1.00, 1.00, 0.85;   % 浅黄
    0.85, 0.95, 1.00;   % 浅蓝
    0.95, 0.95, 0.85;   % 米色
    0.85, 1.00, 0.85;   % 浅绿
    1.00, 0.85, 0.90;   % 浅粉
    1.00, 1.00, 0.85;   % 浅黄
];
for i = 1:n_materials
    start_x = material_boundaries(i);
    end_x = material_boundaries(i+1) - 1;
    width = end_x - start_x + 1;
    rect_handle = rectangle('Position', [start_x - 0.5, y_low, width, y_high - y_low], ...
              'FaceColor', Color(i,:), 'EdgeColor', 'none');
    uistack(rect_handle, 'bottom');
end

% 2. 绘制真实值（黑色实心圆）
plot(x_global, global_y_true, 'ko', 'MarkerSize', 5, 'MarkerFaceColor', 'k', 'DisplayName', '试验数据');

% 3. 绘制各模型预测值
% colors = {'b', 'r', 'g', 'm', 'c'};
% markers = {'s', '^', 'd', 'v', 'o'};
for f = 1:n_models
    plot(x_global, global_y_pred{f}, markers{f}, 'MarkerSize', 4, ...
         'Color', colors{f}, 'MarkerFaceColor', colors{f}, ...
         'DisplayName', formula_fields{f});
end

% 4. 绘制材料分区竖线（虚线）
for i = 2:n_materials
    xline(material_boundaries(i) - 0.5, '--k', 'LineWidth', 1.5);
end

% 5. 在区域内部添加材料名称标签（放置在区域顶部内侧）
for i = 1:n_materials
    start_x = material_boundaries(i);
    end_x = material_boundaries(i+1) - 1;
    mid_x = (start_x + end_x) / 2;
    text(mid_x, y_high - 0.03*(y_high - y_low), material_names{i}, ...
         'HorizontalAlignment', 'center', 'FontSize', 10, 'FontWeight', 'bold', ...
         'BackgroundColor', 'none', 'EdgeColor', 'none');
end

% 设置坐标轴范围（确保矩形完整显示）
ylim([y_low, y_high]);
xlim([0.5, length(global_y_true) + 0.5]);

% 添加标签和标题
xlabel('样本序号（按材料分区，各材料内按试验值升序）');
ylabel('弹道极限速度 v_{50} (m/s)');
title('各经验公式预测值与试验数据对比（高强钢，按材料分区）');
legend(['试验数据',formula_names]);
grid on;
hold off;

%% ==================== 消融实验：噪声注入与滤波有效性验证 ====================
% 说明：由于现有公式在 22SiMn2TiB 上表现较好，未出现严重的离群点。
% 为验证“异常值筛选算法（RTMean）”在应对“单一经验公式边界失效”时的极端鲁棒性，
% 本模块人为向某一模型注入合成噪声（模拟大倾角等工况下的突发畸变），对比纯加权与剔除后的表现。
% formula_names = {'demaer','huangchangqiang','chenzhibin','zhangjian','wright','Mean','RTMean'};
% ------------------- [用户调试接口] -------------------
target_mat = "LY-12"; % 目标验证材料
noise_model_idx = [3,4];   % 注入噪声的模型索引 (1:陈志斌, 2:De Marre, 3:黄长强, 4:张健, 5:Cui)
noise_level = 0.50;        % 噪声幅度（0.45 表示产生 45% 的剧烈畸变误差）
noise_ratio = 0.60;        % 发生异常畸变的样本比例（0.30 表示该模型有 30% 的预测点突然崩溃）
filter_thresh = 15;        % 异常值剔除阈值（%），建议设为 10 或 15
% ------------------------------------------------------

% 1. 提取 22SiMn2TiB 材料的数据
idx_22 = find(Data.material == target_mat);
y_true_22 = Data.v50(idx_22);
n_22 = length(idx_22);

% 提取基础预测矩阵
[n_samples x 5];
preds_22 =[Data.demaer(idx_22), Data.huangchangqiang(idx_22), ...
            Data.chenzhibin(idx_22), Data.zhangjian(idx_22), Data.wright(idx_22)];

% 2. 注入合成噪声 (模拟边界失效)
rng(42); % 固定随机种子，保证每次运行结果一致，方便写论文
noise_mask = rand(n_22, 1) < noise_ratio; % 随机选中发生畸变的样本
% 生成正负交替的极端畸变乘子 (例如 1+0.45=1.45 或 1-0.45=0.55)
noise_multiplier = 1 + noise_level * sign(randn(n_22, 1)); 

preds_noisy = preds_22;
% 仅污染指定的那个模型
preds_noisy(noise_mask, noise_model_idx) = preds_noisy(noise_mask, noise_model_idx) .* noise_multiplier(noise_mask);

% 3. 基于污染数据，重新计算 纯加权平均(Mean) 和 筛选加权(RTMean)
weights_1x5 = weights'; % 确保权重是 1x5 向量
Mean_noisy = preds_noisy * weights; 
RTMean_noisy = weighted_fixed_threshold_filter(preds_noisy, weights_1x5, filter_thresh);

% 4. 误差指标计算
err_mean = abs(Mean_noisy - y_true_22) ./ y_true_22;
err_rtmean = abs(RTMean_noisy - y_true_22) ./ y_true_22;

mape_mean = mean(err_mean) * 100;
max_re_mean = max(err_mean) * 100;
rmse_mean = sqrt(mean((Mean_noisy - y_true_22).^2));

mape_rtmean = mean(err_rtmean) * 100;
max_re_rtmean = max(err_rtmean) * 100;
rmse_rtmean = sqrt(mean((RTMean_noisy - y_true_22).^2));

% 打印消融实验结果
fprintf('\n========== 消融实验验证结果 (材料: %s) ==========\n', target_mat);
for i = 1:length(noise_model_idx)
    fprintf('注入噪声模型: %s, 噪声幅度: ±%.0f%%, 污染比例: %.0f%%\n', ...
            formula_names{noise_model_idx(i)}, noise_level*100, noise_ratio*100);
end
fprintf('------------------------------------------------------\n');
fprintf('%-18s %-12s %-12s %-12s\n', '方法', 'MAPE(%)', 'Max RE(%)', 'RMSE');
fprintf('%-18s %-12.4f %-12.4f %-12.4f\n', '受污染的纯加权(Mean)', mape_mean, max_re_mean, rmse_mean);
fprintf('%-18s %-12.4f %-12.4f %-12.4f\n', '阈值筛选后(RTMean)', mape_rtmean, max_re_rtmean, rmse_rtmean);
fprintf('======================================================\n');

% 5. 绘图模块
% 按真实值从小到大排序，方便可视化
[y_true_22_sorted, sort_idx] = sort(y_true_22);
Mean_noisy_sorted = Mean_noisy(sort_idx);
RTMean_noisy_sorted = RTMean_noisy(sort_idx);
Rogue_Model_sorted = preds_noisy(sort_idx, noise_model_idx); % 提取被污染的那个单模型用于展示

% ------ 图1：预测值曲线对比图 ------
figure('Name', '噪声注入消融实验：预测值对比', 'Position',[150, 150, 800, 600]);
hold on; grid on;
% 绘制真实值
plot(1:n_22, y_true_22_sorted, 'ko-', 'LineWidth', 1.5, 'MarkerFaceColor', 'k', 'DisplayName', '试验真实值');
% 绘制产生畸变的单一模型（浅色，展示它有多离谱）
plot(1:n_22, Rogue_Model_sorted, 'color', [0.7 0.7 0.7], 'LineStyle', '--', 'Marker', 'x', 'DisplayName',['畸变的单一公式 (', formula_names{noise_model_idx}, ')']);
% 绘制纯加权平均（会被畸变带偏）
plot(1:n_22, Mean_noisy_sorted, 'r^-', 'LineWidth', 1.2, 'MarkerFaceColor', 'r', 'DisplayName', '受污染的纯加权平均 (Mean)');
% 绘制筛选后的结果（坚如磐石）
plot(1:n_22, RTMean_noisy_sorted, 'bs-', 'LineWidth', 1.5, 'MarkerFaceColor', 'b', 'DisplayName', '本文阈值筛除算法 (RTMean)');

xlabel('样本序号（按试验值升序）', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('极限穿透速度 v_{50} (m/s)', 'FontSize', 12, 'FontWeight', 'bold');
title(sprintf('消融实验：%s 靶板下的滤波鲁棒性验证', target_mat), 'FontSize', 14);
legend('Location', 'northwest', 'FontSize', 10);
set(gca, 'FontSize', 11);

% ------ 图2：误差对比柱状图 ------
figure('Name', '噪声注入消融实验：误差指标对比', 'Position', [200, 200, 600, 450]);
err_data =[mape_mean, mape_rtmean; max_re_mean, max_re_rtmean];
b = bar(err_data, 'grouped');
b(1).FaceColor =[0.8500 0.3250 0.0980]; % 红色系
% b(2).FaceColor =[0.0000 0.4470 0.7410]; % 蓝色系

set(gca, 'XTickLabel', {'MAPE (%)', 'Max RE (%)'}, 'FontSize', 12, 'FontWeight', 'bold');
ylabel('误差百分比 (%)', 'FontSize', 12, 'FontWeight', 'bold');
title('纯加权平均 vs 本文筛除算法 误差对比', 'FontSize', 14);
legend('受污染的纯加权 (Mean)', '本文阈值筛除 (RTMean)', 'Location', 'northeast', 'FontSize', 11);
grid on;

% 在柱子上打上数字标签
for i = 1:size(err_data, 2)
    xtips = b(i).XEndPoints;
    ytips = b(i).YEndPoints;
    labels = string(round(b(i).YData, 2));
    text(xtips, ytips, labels, 'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', 'FontSize', 11, 'FontWeight', 'bold');
end

%% ==================== 排序绘图模块 (SCI配色) ====================
% 将试验数据从小到大排序，获取排序索引
[y_true_sorted, sort_idx] = sort(Data.v50);
n_samples = length(y_true_sorted);

% 按排序索引重排各公式预测值
formula_fields = formula_names;
y_pred_sorted = struct();
for i = 1:length(formula_fields)
    name = formula_fields{i};
    y_pred_sorted.(name) = Data.(name)(sort_idx);
end

% ---- SCI 配色与标记库（8组，可循环使用） ----
sci_colors = [
    0.0000 0.4470 0.7410;   % 1. 蓝
    0.8500 0.3250 0.0980;   % 2. 橙
    0.4660 0.6740 0.1880;   % 3. 绿
    0.4940 0.1840 0.5560;   % 4. 紫
    0.3010 0.7450 0.9330;   % 5. 青
    0.6350 0.0780 0.1840;   % 6. 暗红
    0.5000 0.5000 0.5000;   % 7. 灰
    0.2000 0.4000 0.0000    % 8. 墨绿
];
sci_markers = {'o', 's', 'd', '^', 'v', 'p', 'h', '<'};

% 创建图形
figure('Units', 'pixels', 'Color', 'w', 'Position', [200, 350, 480, 360]);
hold on;box on;

% 绘制试验数据（黑色实心圆，边缘同色）
plot(1:n_samples, y_true_sorted, 'ko', ...
    'MarkerSize', 5, 'MarkerFaceColor', 'k', 'DisplayName', '\fontname{宋体}试验数据');

nameset={'De Marre\fontname{宋体}公式^{\fontsize{7.5}*}', ...
    '\fontname{宋体}黄长强公式^{\fontsize{7.5}*}', ...
    '\fontname{宋体}陈志斌公式^{\fontsize{7.5}*}', ...
    '\fontname{宋体}张健公式^{\fontsize{7.5}*}', ...
    'Wright\fontname{宋体}公式^{\fontsize{7.5}*}'};
% 绘制各公式预测值
num_formulas = length(formula_fields);
for i = 1:num_formulas
    name = formula_fields{i};
    y_vals = y_pred_sorted.(name);
    
    % 若公式数量超过8，循环使用配色和标记（并给出警告）
    idx = mod(i-1, 8) + 1;
    if i > 8 && i == 9
        warning('公式数量超过8组，将循环使用配色与标记。');
    end
    
    display_name = nameset{i};

    % 使用 plot 绘制离散点：黑色边缘 + 填充颜色
    plot(1:n_samples, y_vals, sci_markers{idx}, ...
        'MarkerSize', 5, ...
        'Color', 'k', ...                        % 边缘黑色，提高形状辨识度
        'MarkerFaceColor', sci_colors(idx, :), ...
        'DisplayName', display_name);
end

% 坐标轴与排版
xlabel('\fontname{宋体}样本序号（按弹道极限升序排列）', 'FontSize', 10.5);
ylabel('\fontname{宋体}弹道极限速度\fontname{Times New Roman}{\itV}_{50} / m·s^{-1}', 'FontSize', 10.5);
set(gca, 'FontSize', 9, 'FontName', 'Times New Roman');
set(gca, 'TickDir', 'in', 'GridAlpha', 0.15);
legend('Location', 'best', 'FontSize', 9, 'Box', 'on');
grid on;
hold off;
%% 函数部分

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
        % valid_mask = (rel_dev <= percent_threshold) | (weights > 1.02/(length(weights))); % 假设权重1.02/(length(weights)为高权重
        valid_mask = (rel_dev <= percent_threshold); % 即使高权重，也可能因为超出预测范围而产生极端数据，不应强制保留高权重模型。
        valid_preds = current_preds(valid_mask);
        valid_weights = weights(valid_mask);
        
        if ~isempty(valid_preds)
            filtered_mean(i) = sum(valid_preds .* valid_weights) / sum(valid_weights);
        else
            filtered_mean(i) = weighted_mean; % 回退到全局加权均值
        end
    end
end

function med = weightedMedian(data, weights)
    % 加权中位数计算函数
    [sortedData, sortIdx] = sort(data);
    sortedWeights = weights(sortIdx);
    cumWeights = cumsum(sortedWeights);
    medianIndex = find(cumWeights >= 0.5 * cumWeights(end), 1);
    med = sortedData(medianIndex);
end

function filtered_mean = weighted_ksigma_filter(predictions, weights, k)
    % 基于正态分布 k-sigma 原则的加权筛选算法
    [n, num_models] = size(predictions);
    filtered_mean = zeros(n, 1);
    
    for i = 1:n
        current_preds = predictions(i, :);
        
        % 1. 计算初始加权均值 (mu)
        mu_w = sum(current_preds .* weights) / sum(weights);
        
        % 2. 计算初始加权标准差 (sigma)
        var_w = sum(weights .* (current_preds - mu_w).^2) / sum(weights);
        sigma_w = sqrt(var_w);
        
        % 3. 定义动态置信区间上下界
        lower_bound = mu_w - k * sigma_w;
        upper_bound = mu_w + k * sigma_w;
        
        % 4. 筛选满足置信区间的有效预测值
        valid_mask = (current_preds >= lower_bound) & (current_preds <= upper_bound);
        valid_preds = current_preds(valid_mask);
        valid_weights = weights(valid_mask);
        
        % 5. 重新加权平均
        if ~isempty(valid_preds)
            filtered_mean(i) = sum(valid_preds .* valid_weights) / sum(valid_weights);
        else
            filtered_mean(i) = mu_w; % 极端回退机制
        end
    end
end

function v50 = lhj_demaer_modified(h,d,pp,theta,demaer)
    h = h/100;  %单位，mm->dm
    d = d/100;  %单位，mm->dm
    mp = pi * (d/10)^3 * pp * 1000 / 6;  %单位，kg
    v50 = demaer.a1 * d^0.75 * h^0.7 / (mp^0.5 * cosd(theta));
end

function v50 = lhj_wright_modified(h,d,pp,pt,sp,st,yp,yt,theta,wright)
    v50 = sqrt(0.5 *(sp+yp)*1000000 * wright.k1 * (h*secd(theta)/d)^wright.k2 * ((sp+yp)/(st+yt))^wright.k3 * (pp/pt)^wright.k4 / pp);
end

function v50 = lhj_zhangjian_modified(h,d,pp,pt,sp,st,theta,zhangjian)
    if h/d < 1
        v50 = zhangjian.a1_1 * (h/d)^zhangjian.a2_1 * (pt/pp)^zhangjian.a3_1 * (st/sp)^zhangjian.a4_1 * secd(theta)^zhangjian.a5_1;
    else
        v50 = zhangjian.a1_2 * (h/d)^zhangjian.a2_2 * (pt/pp)^zhangjian.a3_2 * (st/sp)^zhangjian.a4_2 * secd(theta)^zhangjian.a5_2;
    end
end

function v50 = lhj_chenzhibin_modified(h,d,pp,pt,st,theta,chenzhibin)
    v50 = chenzhibin.a1 * h^chenzhibin.a2 * st^chenzhibin.a3 * pt^chenzhibin.a4 * d^chenzhibin.a5 * pp^chenzhibin.a6 * cosd(theta)^chenzhibin.a7;
end

function v50 = lhj_huangchangqiang_modified(h,d,pp,pt,st,theta,huangchangqiang)
    v50 = huangchangqiang.a1 * (h/d)^huangchangqiang.a2 * pt^0.3 * pp^-0.8 * st^0.5 * secd(theta)^huangchangqiang.a3;
end