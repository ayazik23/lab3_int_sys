clear; clc; close all;

%% 1. Samples
x = 0.1:1/22:1;
d = (1 + 0.6*sin(2*pi*x/0.7) + 0.3*sin(2*pi*x))/2;

%% 2. RBF centers
c1 = 0.20;
r1 = 0.20;
c2 = 0.90;
r2 = 0.22;

%% 3. w and b
w1 = 0;
w2 = 0;
b = 0;

eta = 0.02;         
maxEpochs = 5000;
loss = zeros(1, maxEpochs);

%% 4. training
for epoch = 1:maxEpochs
    for i = 1:length(x)
        % activations 
        phi1 = exp(-(x(i) - c1)^2 / (2*r1^2));
        phi2 = exp(-(x(i) - c2)^2 / (2*r2^2));

        % output neuron
        y = w1*phi1 + w2*phi2 + b;
        e = d(i) - y;

        % update
        w1 = w1 + eta*e*phi1;
        w2 = w2 + eta*e*phi2;
        b = b + eta*e;
    end

    % evaluation
    f1 = exp(-(x - c1).^2 / (2*r1^2));
    f2 = exp(-(x - c2).^2 / (2*r2^2));
    yTrain = w1*f1 + w2*f2 + b;
    loss(epoch) = mean((d - yTrain).^2);
end

%% 5. final resuts
trainMSE = loss(end);

% Testing
xTest = linspace(0.1, 1, 200);
dTest = (1 + 0.6*sin(2*pi*xTest/0.7) + 0.3*sin(2*pi*xTest))/2;
phi1Test = exp(-(xTest - c1).^2 / (2*r1^2));
phi2Test = exp(-(xTest - c2).^2 / (2*r2^2));
yTest = w1*phi1Test + w2*phi2Test + b;
testMSE = mean((dTest - yTest).^2);

fprintf('MAIN TASK - fixed Gaussian RBF network\n');
fprintf('Training examples: %d\n', length(x));
fprintf('c1 = %.4f, r1 = %.4f\n', c1, r1);
fprintf('c2 = %.4f, r2 = %.4f\n', c2, r2);
fprintf('w1 = %.6f, w2 = %.6f, b = %.6f\n', w1, w2, b);
fprintf('Training MSE = %.8f\n', trainMSE);
fprintf('Dense-grid MSE = %.8f\n', testMSE);

%% 6. Figures
figure('Name', 'Lab 3: Main RBF approximation');
subplot(2,1,1);
plot(x, d, 'ko', 'MarkerFaceColor', 'k'); hold on;
plot(xTest, dTest, 'b-', 'LineWidth', 1.5);
plot(xTest, yTest, 'r--', 'LineWidth', 1.5);
legend('20 training samples', 'Desired function', 'RBF output', 'Location', 'best');
xlabel('x'); ylabel('Output');
title(sprintf('Fixed RBF approximation (MSE = %.6f)', trainMSE));
grid on;

subplot(2,1,2);
plot(xTest, phi1Test, 'm-', 'LineWidth', 1.5); hold on;
plot(xTest, phi2Test, 'g-', 'LineWidth', 1.5);
legend('Gaussian RBF 1', 'Gaussian RBF 2', 'Location', 'best');
xlabel('x'); ylabel('Gaussian activation');
title('Two manually chosen Gaussian RBF functions');
grid on;

figure('Name', 'Lab 3: Main training loss');
semilogy(1:maxEpochs, loss, 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Training MSE');
title('Training error - output weights only');
grid on;
