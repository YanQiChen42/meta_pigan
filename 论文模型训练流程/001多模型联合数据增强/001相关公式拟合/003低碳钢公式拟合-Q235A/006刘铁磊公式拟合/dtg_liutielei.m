function v50 = dtg_liutielei(h,d,pp,pt,yp,st,Ct,deltaT,deltaP,theta)
%% 函数注释
    %(1)本函数用于利用刘铁磊公式返回特定工况下破片对靶板的极限穿透速度
    %(2)函数输入参量
    % h       靶板厚度（mm）
    % d       破片直径（mm）
    % pp      破片密度（kg/m^3）
    % pt      靶板密度（kg/m^3）
    % yp      破片屈服强度(MPa)
    % st      靶板极限强度(MPa)
    % Ct      靶板塑性波速度(m/s)
    % deltaT  靶板延伸率
    % deltaP  破片延伸率
    % theta   破片侵彻角度(°)

%% 判断是否在适用范围
    if h <= 0
        v50 = -1;
        return;
    end
    if d <= 0
        v50 = -1;
        return;
    end
    if d*cosd(theta)/h <= 0.33 || d*cosd(theta)/h>2.7
        v50 = -1;
        return;
    end
    if pp <= 0
        v50 = -1;
        return;
    end
    if pt <= 0
        v50 = -1;
        return;
    end
    if yp <= 0
        v50 = -1;
        return;
    end
    if st <= 0
        v50 = -1;
        return;
    end
    if Ct < 0
        v50 = -1;
        return;
    end
    if theta<0 | theta>60
        v50 = -1;
        return;
    end
    %% 单位换算成国际单位
    h = h / 1000;
    d = d / 1000;
    yp = yp * 10^6;
    st = st * 10^6;
    
    
    %% 计算极限穿透速度
if d*cosd(theta)/h > 2.7
    V50 = -1;
else if d*cosd(theta)/h > 1
    v50 = (h/(d*cosd(theta)))^0.6 * (pt/pp)^2.43 * (st/yp)^0.37 * Ct;
else if d*cosd(theta)/h > 0.52
    v50 = (h/(d*cosd(theta))) * (pt/pp)^2.74 * (st/yp)^0.26 * (deltaT/deltaP)^0.23 * Ct;
else if d*cosd(theta)/h > 0.42
    v50 = (h/(d*cosd(theta))) * (pt/pp)^1.93 * (st/yp)^0.73 * Ct;
else if d*cosd(theta)/h > 0.33
    v50 = sqrt(50 * st * (h/((d*cosd(theta))))^0.9197 / pp);
else
    v50 = -1;
end
end
end
end
end
















