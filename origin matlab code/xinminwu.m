% 几何与材料参数
d = 11e-3;          % m
T = 8e-3;          % 靶板m
rho_t = 7850;      %靶板密度
rho_p = 17600;     %钨球密度
E = 207e9; %杨氏模量
v = 0.28;  %泊松比
sigma_st = 450e6;  %拉伸极限
sigma_yp = 731e6;  
sigma_sp = 955e6;
theta = deg2rad(75);


A = [1022,2];
a = [1.23 0.7 0.15 0.85];
C_t = sqrt(E/(3 * (1-2 * v) * rho_t)); %塑性波速

v_bl = A(1) .* ...
    (T./d).^a(1) .* ...
    (rho_t./rho_p).^a(2) .* ...
    (sigma_st./sigma_sp).^a(3) .* ...
    sec(theta).^a(4)














