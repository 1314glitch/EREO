function [BestF,BestX,curve,time] = EREO(N,T,lb,ub,dim,fobj)
% DCFAPO: Dynamically Opposition-Driven Arctic Puffin Optimization
%  - DDOL: Dynamic Distribution-Aware Opposition Learning
%  - CEFP: Coordinated Energy Field Perturbation
%  - FAFM: Frequency Adaptive Feedback Modulation (无拍脑袋常数)
%

starttime = cputime;

if numel(lb) == 1
    lb = lb*ones(1,dim);
end
if numel(ub) == 1
    ub = ub*ones(1,dim);
end

PopPos = rand(N,dim).*(ub-lb) + lb;
PopFit = zeros(N,1);
for i = 1:N
    PopFit(i) = fobj(PopPos(i,:));
end

[BestF, idxBest] = min(PopFit);
BestX = PopPos(idxBest,:);

[H0, binK] = computeEntropy(PopPos,lb,ub);  
eps_small   = 1e-12;


pMem = max(1, round(N / max(1,binK)));
[~, sortIdx] = sort(PopFit);
Mem = PopPos(sortIdx(1:pMem),:);

E_vec = mean(abs(PopPos - BestX),2);
E_t   = mean(E_vec);
E0    = max(E_t, eps_small);   
E_min = E_t;
E_max = E_t;
tau   = rand;                 


bestF_history        = NaN(T+1,1);
bestF_history(1)     = BestF;

curve = zeros(T,1);
for It = 1:T 
    F_base = 0.5*(1 + sin(pi*It/T));
    centroid  = mean(PopPos,1);
    dist_to_c = sqrt(sum((PopPos - centroid).^2,2));
    avg_dist  = mean(dist_to_c);
    denom     = sum(ub - lb);
    if denom < eps_small
        alpha_t = 0;
    else
        alpha_t = avg_dist/(denom + eps_small);
        alpha_t = min(max(alpha_t,0),1);
    end

  
    if It == 1
        beta_t = 1;  
    else
        delta_g = bestF_history(It) - bestF_history(It-1);
        beta_t  = abs(delta_g) / (abs(bestF_history(It-1)) + eps_small);
        beta_t  = min(max(beta_t,0),1);
    end


    F_eff = F_base * (1 + alpha_t - beta_t);
    F_eff = min(max(F_eff,0),1);

    
    for i = 1:N

        theta1 = (1 - It/T);
        B      = 2*log(1/rand)*theta1;  

      
        if B > 1  

            while true
                K       = [1:i-1, i+1:N];
                RandInd = K(randi([1, N-1]));
                step1   = PopPos(i,:) - PopPos(RandInd,:);
                if norm(step1) ~= 0 && ~isequal(PopPos(i,:), PopPos(RandInd,:))
                    break;
                end
            end
            Y = PopPos(i,:) + Levy(dim).*step1 + round(0.5*(0.05+rand))*randn(1,dim);     
            R     = rand(1,dim);
            step2 = (R-0.5)*pi;
            S     = tan(step2);
            Z     = Y.*S;

            Y = SpaceBound(Y,ub,lb);
            Z = SpaceBound(Z,ub,lb);

            NewPop    = [Y; Z];
            NewPopFit = [fobj(Y); fobj(Z)];
            [~, idx_s] = sort(NewPopFit);
            newPopPos = NewPop(idx_s(1),:);
        else
            F = F_eff;   
            K = [1:i-1, i+1:N];
            f = (0.1*(rand-1)*(T-It))/T; 
            while true
                RandInd = K(randi([1, N-1],1,3));
                step1   = PopPos(RandInd(2),:) - PopPos(RandInd(3),:);
                if norm(step1) ~= 0 && RandInd(2) ~= RandInd(3)
                    break;
                end
            end    
            if rand < 0.5
                W = PopPos(RandInd(1),:) + F.*step1;
            else
                W = PopPos(RandInd(1),:) + F.*Levy(dim).*step1;
            end
            Y = (1+f).*W;
            while true
                rand_leader_index1 = floor(N*rand() + 1);
                rand_leader_index2 = floor(N*rand() + 1);
                X_rand1 = PopPos(rand_leader_index1,:);
                X_rand2 = PopPos(rand_leader_index2,:);
                step2   = X_rand1 - X_rand2;
                if norm(step2) ~= 0 && ~isequal(X_rand1,X_rand2)
                    break;
                end
            end

            Epsilon = rand;
            if rand < 0.5
                Z = PopPos(i,:) + Epsilon.*step2;
            else
                Z = PopPos(i,:) + F.*Levy(dim).*step2;
            end

            W = SpaceBound(W,ub,lb);
            Y = SpaceBound(Y,ub,lb);
            Z = SpaceBound(Z,ub,lb);

            NewPop    = [W; Y; Z];
            NewPopFit = [fobj(W); fobj(Y); fobj(Z)];
            [~, idx_s] = sort(NewPopFit);
            newPopPos = NewPop(idx_s(1),:);
        end

        newPopPos = SpaceBound(newPopPos,ub,lb);
        newPopFit = fobj(newPopPos);

        if newPopFit < PopFit(i)
            PopFit(i)   = newPopFit;
            PopPos(i,:) = newPopPos;
        end
    end

    [BestF, idxBest] = min(PopFit);
    BestX = PopPos(idxBest,:);
    bestF_history(It+1) = BestF;
    [H_t, ~] = computeEntropy(PopPos,lb,ub);
    w_H      = max(0, (H0 - H_t) / max(H0, eps_small)); 
    [PopPos, PopFit, Mem] = DDOL_update(PopPos,PopFit,Mem,lb,ub,w_H,fobj);

    [BestF, idxBest] = min(PopFit);
    BestX = PopPos(idxBest,:);
    [PopPos,PopFit,BestX,BestF,E_min,E_max,E0,tau] = ...
        CEFP_update(PopPos,PopFit,BestX,BestF, ...
                    E_min,E_max,E0,tau, ...
                    lb,ub,dim,It,T,fobj);

    curve(It) = BestF;
end

time = cputime - starttime;
end
function X = SpaceBound(X,ub,lb)
X = min(X,ub);
X = max(X,lb);
end
function o = Levy(Dim)
beta  = 1.5;
sigma = (gamma(1+beta)*sin(pi*beta/2) / ...
        (gamma((1+beta)/2)*beta*2^((beta-1)/2)))^(1/beta);
u = randn(1,Dim)*sigma;
v = randn(1,Dim);
step = u ./ abs(v).^(1/beta);
o = step;
end

function y = cauchyRand(n,m)
u = rand(n,m) - 0.5;
y = tan(pi*u);
end

function [H,k] = computeEntropy(PopPos,lb,ub)
[N,dim] = size(PopPos);
k = max(2, ceil(log2(N)));  
H = 0;
for j = 1:dim
    edges  = linspace(lb(j),ub(j),k+1);
    counts = histcounts(PopPos(:,j),edges);
    p = counts / max(sum(counts),1);
    p = p(p>0);
    H = H - sum(p.*log(p));
end
end

function [X,Fit,Mem] = DDOL_update(X,Fit,Mem,lb,ub,w_H,fobj)
[N,dim] = size(X);
Xbar = mean(X,1);
if isempty(Mem)
    Mbar = Xbar;
else
    Mbar = mean(Mem,1);
end
lambda = 0.5*(1 + w_H);    
C = lambda*Xbar + (1-lambda)*Mbar;

sigma   = std(X,0,1);
sigma(isnan(sigma)) = 0;
sigma_med = median(sigma);
if sigma_med <= 0
    sigma_th = ones(1,dim);
else
    sigma_th = sigma_med * ones(1,dim);
end

OppX   = zeros(N,dim);
OppFit = zeros(N,1);

for i = 1:N
    eta = rand(1,dim);
    xop = C + eta.*(C - X(i,:));
    step = zeros(1,dim);
    for j = 1:dim
        if sigma(j) > sigma_th(j)
            step(j) = w_H * randn * max(sigma(j),1e-12);
        else
            step(j) = w_H * cauchyRand(1,1);
        end
    end
    xamol = xop + step;
    xamol = SpaceBound(xamol,ub,lb);
    OppX(i,:)   = xamol;
    OppFit(i,1) = fobj(xamol);
end
AllX   = [X; OppX];
AllFit = [Fit; OppFit];
[AllFit, idx] = sort(AllFit);
X   = AllX(idx(1:N),:);
Fit = AllFit(1:N);
pMem = size(Mem,1);
pMem = min(pMem, N);
Mem  = X(1:pMem,:);
end
function [X,Fit,BestX,BestF,E_min,E_max,E0,tau] = ...
    CEFP_update(X,Fit,BestX,BestF,E_min,E_max,E0,tau, ...
                lb,ub,dim,It,T,fobj)
[N,~] = size(X);

E_vec = mean(abs(X - BestX),2);
E_t   = mean(E_vec);

if E0 <= 0
    E0 = max(E_t,1e-12);
end

E_min = min(E_min,E_t);
E_max = max(E_max,E_t);

normE = (E_t - E_min) / (E_max - E_min + 1e-12); 
Phi_t = normE * (1 - It/T);
r = rand(N,dim);
f = (1 - normE)*tan(pi*(r - 0.5)) + normE*sin(2*pi*r);
f(~isfinite(f)) = 0;
Z = X .* (1 + Phi_t.*f);
tau = 4*tau*(1 - tau);          p
tau = tau + normE*sin(pi*tau);     
tau = tau - floor(tau);             
Z   = Z + tau*Phi_t;

Z = SpaceBound(Z,ub,lb);

for i = 1:N
    zfit = fobj(Z(i,:));
    if zfit < Fit(i)
        Fit(i) = zfit;
        X(i,:) = Z(i,:);
    end
end

[BestF, idxBest] = min(Fit);
BestX = X(idxBest,:);
end
