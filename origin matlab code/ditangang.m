clc; clear;
%师姐论文公式参考：https://www.tandfonline.com/doi/full/10.1080/15397730903415892
%% ===============================
% 1. 几何参数
a = 3e-3;        % m, 弹丸半径
H = 8e-3;          % m, 靶板厚度
d = 2*a;

%% ===============================
% 2. 材料参数（22SiMn2TiB 合理量级）
tau0 = 4.87e8;      % Pa, 静态剪切强度  参数不对
n = 0.18;           % 应变硬化指数

rho_p = 17500;     % kg/m^3, 钨合金
rho_t = 7830;      % kg/m^3, 钢

Cv = 452;          % J/(kg·K)
alpha = 6.8e-4;    % 1/K, 热软化系数
beta = 0.9;        % Taylor-Quinney 实验出来的

%% ===============================
% 3. Cowper–Symonds 参数
D = 4.6e7;           % s^-1
q = 7.33;             %指数

%% ===============================
% 4. 质量
M = 4/3*pi*a^3*rho_p;      % 弹丸质量
m = rho_t*pi*a^2*(0.5*H); % plug 质量 (Pm = 0.5H)

%% ===============================
% 5. 极限剪切应变
gamma_f = (1-n)/n * H/d;

%% ===============================
% 6. 剪切耗能函数（V0 → E）
E_shear = @(V0) ...
    (2*pi*n*tau0*a^2*H/(1-n)) .* ...
    integral(@(gamma) shear_integrand(gamma, V0), ...
             0, gamma_f, 'RelTol',1e-6,'AbsTol',1e-9);

%% ===============================
% 7. 能量平衡函数
energy_balance = @(V0) 0.5*M*V0.^2 - E_shear(V0);

%% ===============================
% 8. 求解 V50
V50 = fzero(energy_balance, [100 1500]);

fprintf('V50 = %.1f m/s\n', V50);


%% ===============================
% ---- 局部函数：积分核 ----
function val = shear_integrand(gamma, V0)

    % ---- 参数同步 ----
a = 3e-3;        % m, 弹丸半径
H = 8e-3;          % m, 靶板厚度

%% ===============================
% 2. 材料参数（22SiMn2TiB 合理量级）
tau0 = 4.87e8;      % Pa, 静态剪切强度  参数不对
n = 0.18;           % 应变硬化指数

rho_p = 17500;     % kg/m^3, 钨合金
rho_t = 7830;      % kg/m^3, 钢

Cv = 452;          % J/(kg·K)
alpha = 6.8e-4;    % 1/K, 热软化系数
beta = 0.9;        % Taylor-Quinney 实验出来的

%% ===============================
% 3. Cowper–Symonds 参数
D = 4.6e7;           % s^-1
q = 7.33;             %指数

%% ===============================
% 4. 质量
M = 4/3*pi*a^3*rho_p;      % 弹丸质量
m = rho_t*pi*a^2*(0.5*H); % plug 质量 (Pm = 0.5H)

    % ---- 平均剪切应变率 ----
    gamma_dot_m = (1-n)/n * (M/(M+m)) * V0 / a;

    rate_factor = 1 + (gamma_dot_m/D)^(1/q);

    % ---- 热软化指数项 ----
    C = alpha*beta/(rho_t*Cv) * rate_factor * tau0/(n+1);

    % ---- 积分核 ----
    val = gamma.^n .* rate_factor .* exp(-C .* gamma.^(n+1));
end




V0_list = linspace(200,1500,60);
Vr = zeros(size(V0_list));

for i = 1:length(V0_list)
    V0 = V0_list(i);
    E = E_shear(V0);
    KE0 = 0.5*M*V0^2;

    if KE0 > E
        Vr(i) = sqrt(2*(KE0 - E)/M);
    else
        Vr(i) = 0;
    end
end

figure;
plot(V0_list, Vr,'LineWidth',1.8);
xlabel('Impact velocity V_0 (m/s)');
ylabel('Residual velocity V_r (m/s)');
grid on;
