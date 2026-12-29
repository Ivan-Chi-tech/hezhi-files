%% 单组缓发中子反应堆：模型分析与 PID 控制设计
% 需要 Control System Toolbox。
% 输入：反应性扰动 delta_rho
% 输出：相对功率扰动 delta_n/n0
% 模型在临界工作点附近线性化。
%
% 注意：本脚本将 nr0 = 0.2、0.5、0.9 视为归一化功率扰动的阶跃幅值。
% 对线性模型而言，改变阶跃幅值只会按比例缩放响应，归一化性能指标相同。
% 如果 nr0 表示不同绝对功率工作点，应使用非线性模型或分别线性化。

clear;
clc;
close all;

%% 1. 参数与状态空间模型
beta = 0.007;       % 缓发中子份额
lambda_d = 0.08;    % 缓发中子先驱核衰变常数，1/s
Lambda_n = 1e-4;    % 瞬发中子代时间，s

% 状态变量 x = [delta_n/n0; delta_C/n0]
A = [-beta/Lambda_n,  lambda_d;
      beta/Lambda_n, -lambda_d];

B = [1/Lambda_n; 0];
C = [1, 0];
D = 0;

Gss = ss(A, B, C, D);

%% 2. 传递函数
% G(s) = (s + lambda_d) / ...
%        (Lambda_n*s*(s + lambda_d + beta/Lambda_n))
%
% 直接输入分子、分母系数，避免 tf('s') 符号运算兼容问题。
numG = [1, lambda_d];
denG = [Lambda_n, Lambda_n*lambda_d + beta, 0];

G = tf(numG, denG);

fprintf('\n=== 反应堆线性化模型 ===\n');
fprintf('A =\n');
disp(A);
fprintf('B =\n');
disp(B);
fprintf('C =\n');
disp(C);
fprintf('D =\n');
disp(D);

fprintf('传递函数 G(s) =\n');
disp(G);

fprintf('状态空间模型转换得到的传递函数 =\n');
disp(tf(Gss));

fprintf('传递函数极点 =\n');
disp(pole(G));

fprintf('传递函数零点 =\n');
disp(zero(G));

%% 3. 开环时域与频域分析
% 开环模型含有原点极点，因此开环阶跃响应不会稳定到有限值，这是模型特性。
figure('Name', '开环阶跃响应');
step(G);
grid on;
title('反应堆开环阶跃响应');

figure('Name', '开环冲激响应');
impulse(G);
grid on;
title('反应堆开环冲激响应');

figure('Name', '开环 Bode 图');
bode(G);
grid on;
title('反应堆开环 Bode 图');

figure('Name', '开环稳定裕度');
margin(G);
grid on;
title('反应堆开环增益裕度与相位裕度');

figure('Name', '开环极点零点图');
pzmap(G);
grid on;
title('反应堆开环极点零点图');

%% 4. 分别设计 P、PI 和 PID 控制器

% 为避免 pidtune 把 PI 和 PID 都退化成纯积分控制器，
% 这里采用明确且互不相同的控制器参数。
%
% 可以根据阶跃响应继续微调，但三种控制器必须保持结构不同。

% P 控制器
Kp_P = 0.007;
C_P = pid(Kp_P, 0, 0);

% PI 控制器
Kp_PI = 0.003;
Ki_PI = 0.004;
C_PI = pid(Kp_PI, Ki_PI);

% 带微分滤波的 PID 控制器
Kp_PID = 0.003;
Ki_PID = 0.004;
Kd_PID = 0.0002;

% 微分滤波时间常数
Tf_PID = 0.002;

C_PID = pid(Kp_PID, Ki_PID, Kd_PID, Tf_PID);

%% 构造三个单位负反馈闭环系统

T_P = feedback(C_P * G, 1);
T_PI = feedback(C_PI * G, 1);
T_PID = feedback(C_PID * G, 1);

fprintf('\n=== P 控制器 ===\n');
disp(C_P);

fprintf('\n=== PI 控制器 ===\n');
disp(C_PI);

fprintf('\n=== PID 控制器 ===\n');
disp(C_PID);

fprintf('\n=== 闭环稳定性 ===\n');
fprintf('P 闭环稳定：%d\n', isstable(T_P));
fprintf('PI 闭环稳定：%d\n', isstable(T_PI));
fprintf('PID 闭环稳定：%d\n', isstable(T_PID));

%% 计算性能指标

settlingBand = 0.02;

infoP = stepinfo(T_P, ...
    'SettlingTimeThreshold', settlingBand);

infoPI = stepinfo(T_PI, ...
    'SettlingTimeThreshold', settlingBand);

infoPID = stepinfo(T_PID, ...
    'SettlingTimeThreshold', settlingBand);

riseTime = [
    infoP.RiseTime
    infoPI.RiseTime
    infoPID.RiseTime
];

settlingTime = [
    infoP.SettlingTime
    infoPI.SettlingTime
    infoPID.SettlingTime
];

overshoot = [
    infoP.Overshoot
    infoPI.Overshoot
    infoPID.Overshoot
];

steadyStateError = [
    abs(1 - dcgain(T_P)) * 100
    abs(1 - dcgain(T_PI)) * 100
    abs(1 - dcgain(T_PID)) * 100
];

controllerNames = {'P'; 'PI'; 'PID'};

controllerSummary = table( ...
    controllerNames, ...
    riseTime, ...
    settlingTime, ...
    overshoot, ...
    steadyStateError, ...
    'VariableNames', { ...
    'Controller', ...
    'RiseTime_s', ...
    'SettlingTime_s', ...
    'Overshoot_pct', ...
    'SteadyStateError_pct'});

fprintf('\n=== P、PI、PID 性能比较 ===\n');
disp(controllerSummary);

%% 绘制三种控制器的闭环阶跃响应

figure('Name', 'P、PI、PID 闭环响应比较');

step(T_P, T_PI, T_PID);

grid on;
legend('P', 'PI', 'PID', 'Location', 'best');
title('P、PI、PID 闭环单位阶跃响应比较');
xlabel('时间 (s)');
ylabel('归一化功率');

%% 绘制三种闭环系统的极点

figure('Name', 'P、PI、PID 闭环极点');

subplot(1, 3, 1);
pzmap(T_P);
grid on;
title('P 闭环极点');

subplot(1, 3, 2);
pzmap(T_PI);
grid on;
title('PI 闭环极点');

subplot(1, 3, 3);
pzmap(T_PID);
grid on;
title('PID 闭环极点');

%% 5. 选择 PID 控制器进行三个参考功率的仿真

C_selected = C_PID;
T_selected = T_PID;

fprintf('\n=== 三工况仿真所选控制器：PID ===\n');
disp(C_selected);

nr0 = [0.2, 0.5, 0.9];

% 为三个参考值使用统一时间序列
t = 0:0.01:100;

[yUnit, t] = step(T_selected, t);
yUnit = squeeze(yUnit);

y02 = nr0(1) * yUnit;
y05 = nr0(2) * yUnit;
y09 = nr0(3) * yUnit;

figure('Name', '三个参考功率下的 PID 闭环响应');

plot(t, y02, 'LineWidth', 1.5);
hold on;

plot(t, y05, 'LineWidth', 1.5);
plot(t, y09, 'LineWidth', 1.5);

plot(t, 0.2 * ones(size(t)), '--', 'LineWidth', 1);
plot(t, 0.5 * ones(size(t)), '--', 'LineWidth', 1);
plot(t, 0.9 * ones(size(t)), '--', 'LineWidth', 1);

grid on;
hold off;

xlabel('时间 (s)');
ylabel('归一化功率');
title('PID 控制器在三个参考功率下的响应');

legend( ...
    'n_{r0}=0.2', ...
    'n_{r0}=0.5', ...
    'n_{r0}=0.9', ...
    '参考值 0.2', ...
    '参考值 0.5', ...
    '参考值 0.9', ...
    'Location', 'best');

%% 6. 计算三个参考功率下的性能指标

finalGain = dcgain(T_selected);

info02 = stepinfo( ...
    y02, t, nr0(1) * finalGain, ...
    'SettlingTimeThreshold', settlingBand);

info05 = stepinfo( ...
    y05, t, nr0(2) * finalGain, ...
    'SettlingTimeThreshold', settlingBand);

info09 = stepinfo( ...
    y09, t, nr0(3) * finalGain, ...
    'SettlingTimeThreshold', settlingBand);

caseRiseTime = [
    info02.RiseTime
    info05.RiseTime
    info09.RiseTime
];

caseSettlingTime = [
    info02.SettlingTime
    info05.SettlingTime
    info09.SettlingTime
];

caseOvershoot = [
    info02.Overshoot
    info05.Overshoot
    info09.Overshoot
];

caseSteadyStateError = [
    abs(nr0(1) - nr0(1) * finalGain) / nr0(1) * 100
    abs(nr0(2) - nr0(2) * finalGain) / nr0(2) * 100
    abs(nr0(3) - nr0(3) * finalGain) / nr0(3) * 100
];

caseSummary = table( ...
    nr0(:), ...
    caseRiseTime, ...
    caseSettlingTime, ...
    caseOvershoot, ...
    caseSteadyStateError, ...
    'VariableNames', { ...
    'nr0', ...
    'RiseTime_s', ...
    'SettlingTime_s', ...
    'Overshoot_pct', ...
    'SteadyStateError_pct'});

fprintf('\n=== 三个参考功率工况的性能指标 ===\n');
disp(caseSummary);