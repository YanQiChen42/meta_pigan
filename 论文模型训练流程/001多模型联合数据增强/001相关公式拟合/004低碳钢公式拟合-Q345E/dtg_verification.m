%联合数据生成
clear,clc,close all;

%% 低碳钢公式参数读入
addpath(genpath('E:\code\2023级硕士研究生-武嘉轩-毕业论文归档\论文主题模型、计算程序\论文模型训练流程\001多模型联合数据增强\001相关公式拟合\004低碳钢公式拟合-Q345E\007低碳钢公式参数拟合后'));
var_demaer = load("variables_dtg_demaer.mat");
var_zhangjian = load("variables_dtg_zhangjian.mat");
var_chenzhibin = load("variables_dtg_chenzhibin.mat");
var_huangchangqiang = load("variabes_dtg_huangchangqiang.mat");
var_wright = load("variables_dtg_wright.mat");
%var_chenzhibin_subsection = load("variables_dtg_chenzhibin_subsection.mat");

%% 试验数据读入
Originaldata = readcell("低碳钢公式精度验证用数据集.xlsx");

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

%刘铁磊公式所需参数计算
Et = 203000000000;
Data.Ct = sqrt(Et./(Data.pt*1000));
Data.deltaT = 0.337;
Data.deltaP = 0.215;

for i=1:Data.length
    Data.chenzhibin(i,1) = dtg_chenzhibin_modified(Data.h(i),Data.d(i),Data.pp(i),Data.pt(i),Data.st(i),Data.theta(i),var_chenzhibin);
    Data.demaer(i,1) = dtg_demaer_modified(Data.h(i),Data.d(i),Data.pp(i),Data.theta(i),var_demaer);
    Data.huangchangqiang(i,1) = dtg_huangchangqiang_modified(Data.h(i),Data.d(i),1000*Data.pp(i),1000*Data.pt(i),1000000*Data.st(i),Data.theta(i),var_huangchangqiang);
    Data.wuxinmin(i,1) = dtg_zhangjian_modified(Data.h(i),Data.d(i),Data.pp(i),Data.pt(i),Data.sp(i),Data.st(i),Data.theta(i),var_zhangjian);
    Data.wright(i,1) = dtg_wright_modified(Data.h(i),Data.d(i),1000*Data.pp(i),1000*Data.pt(i),Data.sp(i),Data.st(i),Data.yp(i),Data.yt(i),Data.theta(i),var_wright);
    Data.liutielei(i,1) = dtg_liutielei(Data.h(i),Data.d(i),1000*Data.pp(i),1000*Data.pt(i),Data.yp(i),Data.st(i),Data.Ct(i),Data.deltaT,Data.deltaP,Data.theta(i));
end
rmpath('E:\武嘉轩\2025\004弹道极限拟合\006标准训练流程整理\001相关公式拟合\002低碳钢公式拟合');

%% ==================== 误差指标计算模块 ====================
formula_names = {'demaer','huangchangqiang','chenzhibin','wuxinmin','wright','liutielei'};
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

%% ==================== 排序绘图模块 ====================
% 将试验数据从小到大排序，获取排序索引
[y_true_sorted, sort_idx] = sort(Data.v50);
n_samples = length(y_true_sorted);

% 按排序索引重排各公式预测值
formula_fields = {'demaer','huangchangqiang','chenzhibin','wuxinmin','wright','liutielei'};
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
colors = {'b', 'r', 'g', 'm', 'c', [0.635, 0.078, 0.184]};
% colors = {
%     [0.000, 0.447, 0.741];  % 深蓝
%     [0.850, 0.325, 0.098];  % 橙红
%     [0.466, 0.674, 0.188];  % 深绿
%     [0.494, 0.184, 0.556];  % 紫色
%     [0.301, 0.745, 0.933];  % 天蓝（比默认c更深）
%     [0.635, 0.078, 0.184];  % 深红
% };
markers = {'s', '^', 'd', 'v', 'o', 'p'};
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

%% ==================== 按材料分组统一绘图（带分区竖线和区域底色） ====================
% 获取所有唯一材料
materials = unique(Data.material);
n_materials = length(materials);

% 定义公式名称（确保与之前一致）
formula_fields = {'demaer','huangchangqiang','chenzhibin','wuxinmin','wright','liutielei'};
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
title('各经验公式预测值与试验数据对比（低碳钢，按材料分区）');
legend('试验数据','demaer','huangchangqiang','chenzhibin','wuxinmin','wright','liutielei');
grid on;
hold off;

%% 低碳钢公式修改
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

function v50 = dtg_chenzhibin_modified_subsection(h, d, pp, pt, st, theta, var_chenzhibin_subsection)
    r = h/d;
    % 基础幂律计算
    calc = @(b, h_, st_, pt_, d_, pp_, th_) b(1) * (h_^b(2) * st_^b(3) * pt_^b(4)) / ...
                                            (d_^b(5) * pp_^b(6) * cosd(th_)^b(7));
    v_thin = calc(var_chenzhibin_subsection.beta_thin, h, st, pt, d, pp, theta);
    v_thick = calc(var_chenzhibin_subsection.beta_thick, h, st, pt, d, pp, theta);
    
    % 连续权重切换 (Sigmoid)
    w_thin = 1 / (1 + exp(var_chenzhibin_subsection.k_smooth * (r - var_chenzhibin_subsection.sectionpoint)));
    v50 = w_thin * v_thin + (1 - w_thin) * v_thick;
end