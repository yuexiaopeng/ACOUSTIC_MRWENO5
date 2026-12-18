function acoustic_mrweno5(testName,nGrid)
%ACOUSTIC_MRWENO5 2-D acoustic solver: characteristic MR-WENO5/WENO5 FD
%
% Governing equations (first-order velocity-pressure conservation form):
%   U_t + F(U)_x + G(U)_y = S
%   U = [p;u;v],  F = [K*u; p/rho; 0],  G = [K*v; 0; p/rho]
%
% Numerical method:
%   1. Local characteristic decomposition at each interface (Roe-type
%      average);
%   2. Fifth-order multi-resolution WENO (MR-WENO5, Zhu & Shu 2018)
%      reconstruction in characteristic space:
%      nested central stencils T1={i}, T2={i-1,i,i+1}, T3={i-2,...,i+2};
%      modified polynomials p1=q1, p2=(q2-g12*p1)/g22,
%      p3=(q3-g13*p1-g23*p2)/g33; linear weights (1,10,100)/111;
%      smoothness indicators beta2/beta3 from the generalized derivative
%      integrals, beta1 from the cell-jump weighting of Zhu-Shu
%      eqs. (2.16)-(2.20) (kappa=2); WENO-Z-type nonlinear weights:
%      tau3=((|b3-b1|+|b3-b2|)/2)^2,
%      w_l ~ gamma_l*(1+tau3/(eps+beta_l)), eps=1e-10.
%      The right state is the mirror image of the left state.
%      Set par.scheme='weno5' to switch back to classical WENO5-JS.
%   3. Local Lax-Friedrichs flux, alpha = max(cL,cR);
%   4. Third-order TVD Runge-Kutta time integration;
%   5. Exponentially decaying sponge layer
%      eta = exp(-alphaA*dt*(d/delta)^2), including the dt factor
%      (guaranteeing convergence as dt->0), applied after each RK substep.
%
% Source/initial data (dimensionless units c=1, rho=1, domain [-1,1]^2):
%   Wave-propagation tests use a SPATIAL Ricker initial condition with
%   dimensionless dominant frequency f0=6.25, dominant wavelength
%   lambda0 = c/f0 = 0.16 (16 grid points per wavelength at 200x200).
%   Physical equivalence: c=4000 m/s and length unit L0=1000 m correspond
%   to 25 Hz (time unit 0.25 s).
%   The analytical-solution validation uses a TEMPORAL Ricker point source
%   (f0=6.25, t0=1/f0).
%
% Notes (relative to ACOUSTIC_WENO5_ALL4_fixed):
%   1. The MR-WENO5 reconstruction is added (default par.scheme='mrweno5');
%      every test is run with both WENO5-JS and MR-WENO5 for comparison;
%   2. The convergence test uses the phase-shifted standing wave
%      sin(2pi*(x-0.37))*sin(2pi*(y-0.13)) to avoid the measure-zero
%      degenerate case of wave-field extrema exactly aligned with cell
%      boundaries;
%   3. All other tests (homogeneous-medium snapshots, temporal point
%      source vs analytical solution, oblique-incidence absorption,
%      layered-medium reflection coefficient, energy, CFL, Marmousi2) are
%      identical to the original code.
%
% Usage:
%   acoustic_mrweno5                    % self tests
%   acoustic_mrweno5('homogeneous')     % homogeneous snapshots + scheme comparison
%   acoustic_mrweno5('analytic')        % temporal point source vs analytical solution
%   acoustic_mrweno5('convergence')     % fifth-order accuracy test (MR vs JS)
%   acoustic_mrweno5('absorption')      % oblique-incidence absorbing-boundary test
%   acoustic_mrweno5('layered')         % layered-medium reflection coefficient (difference method)
%   acoustic_mrweno5('energy')          % energy evolution test
%   acoustic_mrweno5('cfl')             % CFL sensitivity
%   acoustic_mrweno5('marmousi')        % Marmousi2 case study (needs marm2vp.mat)
%   acoustic_mrweno5('drp')             % dispersion-dissipation analysis
%
% Note: the reconstruction operators are loop-based for ease of checking;
% long-time runs on a 200x200 grid take a while.

if nargin < 1 || isempty(testName)
    testName = 'selftest';
end
if nargin < 2
    nGrid = [];
end

close all; clc;

fprintf('\n======================================================\n');
fprintf(' 2-D acoustic: characteristic MR-WENO5/WENO5 + LLF flux + TVD-RK3\n');
fprintf(' dimensionless f0=6.25 (physical 25 Hz), spatial Ricker initial pulse\n');
fprintf(' test case: %s\n',testName);
fprintf('======================================================\n');

switch lower(testName)
    case 'selftest'
        run_self_tests();
    case 'drp'
        run_self_tests();
        plot_drp_analysis();
    case 'homogeneous'
        if isempty(nGrid), nGrid = 200; end
        run_self_tests();
        run_homogeneous(nGrid);
    case 'analytic'
        if isempty(nGrid), nGrid = 200; end
        run_self_tests();
        run_analytic_check(nGrid);
    case 'convergence'
        run_self_tests();
        run_convergence_test();
    case 'absorption'
        run_self_tests();
        run_absorption_test();
    case 'layered'
        if isempty(nGrid), nGrid = 200; end
        run_self_tests();
        run_layered_medium(nGrid);
    case 'energy'
        run_self_tests();
        run_energy_test();
    case 'cfl'
        run_self_tests();
        run_cfl_test();
    case 'marmousi'
        run_marmousi();
    otherwise
        error('unknown test case: %s',testName);
end

fprintf('\nAll done.\n');
end


%% ========================================================================
%  Ricker wavelets (temporal and spatial)
%  ========================================================================
function r = ricker_wavelet(t,f0,t0)
%RICKER_WAVELET Ricker wavelet with dominant frequency f0 (dimensionless default f0=6.25)
if nargin < 2 || isempty(f0), f0 = 6.25; end
if nargin < 3 || isempty(t0), t0 = 1/f0; end
tau = pi*f0*(t-t0);
r = (1-2*tau.^2).*exp(-tau.^2);
end


function p0 = ricker_spatial(X,Y,xs,ys,lam0)
%RICKER_SPATIAL spatial Ricker initial pressure field, dominant wavelength lam0=c/f0
r2 = (X-xs).^2 + (Y-ys).^2;
arg = pi^2*r2/lam0^2;
p0 = (1-2*arg).*exp(-arg);
end


%% ========================================================================
%  Self tests
%  ========================================================================
function run_self_tests()

fprintf('\n---------- basic sanity checks ----------\n');

% 1. reconstruction of a constant field
q = ones(1,7);
qL = weno5_left(q(1),q(2),q(3),q(4),q(5));
qR = weno5_right(q(2),q(3),q(4),q(5),q(6));
assert(abs(qL-1)<1e-12 && abs(qR-1)<1e-12,'WENO constant-field reconstruction failed.');
fprintf('WENO constant-field reconstruction: passed.\n');

% 2. ideal weights of the left state recover the fifth-order interface value
v = [-2,-1,0,1,2];
qLinear = 0.1*(2*v(1)-7*v(2)+11*v(3))/6 ...
        + 0.6*(-v(2)+5*v(3)+2*v(4))/6 ...
        + 0.3*(2*v(3)+5*v(4)-v(5))/6;
assert(abs(qLinear-0.5)<1e-12,'wrong ideal weights of the left state.');

% 2b. MR-WENO5: constant-field preservation + linear-weight combination equals the fifth-order linear flux exactly
assert(abs(mrweno5_left(1,1,1,1,1)-1)<1e-12,'MR-WENO5 constant-field reconstruction failed.');
assert(abs(mrweno5_right(1,1,1,1,1)-1)<1e-12,'MR-WENO5 constant-field reconstruction failed.');
% linear-combination identity g13*p1h+g23*p2h+g33*p3h = q3h (holds for arbitrary data)
tst = [0.31,-1.27,0.55,0.09,1.42];
q3h = (2*tst(1)-13*tst(2)+47*tst(3)+27*tst(4)-3*tst(5))/60;
g13 = 1/111; g23 = 10/111; g33 = 100/111; g12 = 1/11; g22 = 10/11;
p1h = tst(3);
D1 = 0.5*(tst(4)-tst(2)); D2 = 0.5*(tst(4)-2*tst(3)+tst(2));
q2h = tst(3)+0.5*D1+D2/6;
p2h = (q2h-g12*p1h)/g22;
p3h = (q3h-g13*p1h-g23*p2h)/g33;
assert(abs(g13*p1h+g23*p2h+g33*p3h-q3h)<1e-12,'MR-WENO5 linear-combination identity failed.');
fprintf('MR-WENO5 constant field and linear-combination identity: passed.\n');

% 3. mirrored weights of the right state
v = [-1,0,1,2,3];
qRlin = 0.1*(2*v(5)-7*v(4)+11*v(3))/6 ...
      + 0.6*(-v(4)+5*v(3)+2*v(2))/6 ...
      + 0.3*(2*v(3)+5*v(2)-v(1))/6;
assert(abs(qRlin-0.5)<1e-12,'wrong ideal weights of the right state.');
fprintf('left/right ideal weights [0.1,0.6,0.3]: passed.\n');

% 4. characteristic matrices
rho = 1.3; c = 1.7; Z = rho*c; K = rho*c^2;
A = [0,K,0; 1/rho,0,0; 0,0,0];
Rx = [Z,-Z,0; 1,1,0; 0,0,1];
Lx = [1/(2*Z),0.5,0; -1/(2*Z),0.5,0; 0,0,1];
assert(norm(Lx*Rx-eye(3),'fro')<1e-12,'x-direction L*R is not the identity matrix.');
assert(norm(Rx*diag([c,-c,0])*Lx-A,'fro')<1e-10,'x-direction eigendecomposition is wrong.');
B = [0,0,K; 0,0,0; 1/rho,0,0];
Ry = [Z,-Z,0; 0,0,1; 1,1,0];
Ly = [1/(2*Z),0,0.5; -1/(2*Z),0,0.5; 0,1,0];
assert(norm(Ly*Ry-eye(3),'fro')<1e-12,'y-direction L*R is not the identity matrix.');
assert(norm(Ry*diag([c,-c,0])*Ly-B,'fro')<1e-10,'y-direction eigendecomposition is wrong.');
fprintf('x/y characteristic matrices: passed.\n');

% 5. preservation of a uniform state
par = default_parameters(12);
par.bc = 'periodic'; par.useSponge = false;
medium = homogeneous_medium(par,1.0,1.0);
U = zeros(3,par.ny,par.nx);
U(1,:,:) = 0.7; U(2,:,:) = -0.2; U(3,:,:) = 0.1;
LU = spatial_operator(U,par,medium);
assert(max(abs(LU(:)))<1e-10,'the spatial operator does not preserve a uniform state.');
fprintf('uniform-state preservation: passed.\n');

% 6. range of the sponge coefficients
par = default_parameters(20);
par.useSponge = true; par.Na = 5;
eta = make_sponge(par,0.01,'both');
assert(all(eta(:)>0 & eta(:)<=1),'sponge coefficients outside (0,1].');
fprintf('sponge coefficient range: passed.\n');

% 7. Ricker wavelet
r0 = ricker_wavelet(1/6.25,6.25,1/6.25);
assert(abs(r0-1)<1e-14,'wrong Ricker-wavelet peak value.');
fprintf('Ricker wavelet (f0=6.25): passed.\n');

fprintf('All basic sanity checks passed.\n');
end


%% ========================================================================
%  Default parameters and grid
%  ========================================================================
function par = default_parameters(n)

par.nx = n;  par.ny = n;
par.Lx = 2.0; par.Ly = 2.0;
par.dx = par.Lx/par.nx; par.dy = par.Ly/par.ny;
par.x = -par.Lx/2+((1:par.nx)-0.5)*par.dx;
par.y = -par.Ly/2+((1:par.ny)-0.5)*par.dy;

par.CFL = 0.4;

% bc: 'periodic' | 'sponge' (zero-gradient ghost cells) | 'mix' (x zero-gradient + y periodic)
par.bc = 'sponge';
par.useSponge = true;
par.Na = min(20,floor(n/5));
par.alphaA = 10.0;   % per dimensionless time unit; physical-unit runs need rescaling (e.g. 40/s for Marmousi)

par.scheme = 'mrweno5';   % 'mrweno5' (default) | 'weno5' (classical JS) | 'cd2'

% source: dimensionless dominant frequency f0=6.25 (physical 25 Hz, see header)
par.f0 = 6.25;
par.t0 = 1/par.f0;
par.lambda0 = 1/par.f0;      % c=1
par.xs = 0.0; par.ys = 0.0;
par.sourceAmp = 1.0;
par.sourceType = 'initial';  % 'initial' spatial Ricker initial pulse | 'time' temporal point source
end


function medium = homogeneous_medium(par,rho0,c0)
medium.rho = rho0*ones(par.ny,par.nx);
medium.c   = c0*ones(par.ny,par.nx);
medium.K   = medium.rho.*medium.c.^2;
end


function [is,js] = source_index(par)
[~,is] = min(abs(par.x-par.xs));
[~,js] = min(abs(par.y-par.ys));
end


%% ========================================================================
%  Scalar WENO5 reconstruction
%  ========================================================================
function qL = weno5_left(vm2,vm1,v0,vp1,vp2)
% left state at interface i+1/2, ideal weights [1/10,6/10,3/10]
epsW = 1e-6;
q0 = (2*vm2-7*vm1+11*v0)/6;
q1 = (-vm1+5*v0+2*vp1)/6;
q2 = (2*v0+5*vp1-vp2)/6;
b0 = 13/12*(vm2-2*vm1+v0).^2 + 0.25*(vm2-4*vm1+3*v0).^2;
b1 = 13/12*(vm1-2*v0+vp1).^2 + 0.25*(vm1-vp1).^2;
b2 = 13/12*(v0-2*vp1+vp2).^2 + 0.25*(3*v0-4*vp1+vp2).^2;
a0 = 0.1./(b0+epsW).^2; a1 = 0.6./(b1+epsW).^2; a2 = 0.3./(b2+epsW).^2;
aSum = a0+a1+a2;
qL = (a0.*q0+a1.*q1+a2.*q2)./aSum;
end


function qR = weno5_right(vm1,v0,vp1,vp2,vp3)
% right state at interface i+1/2, ideal weights [1/10,6/10,3/10]
% (q0 corresponds to the substencil {i+1,i+2,i+3}; mirror of the left state)
epsW = 1e-6;
q0 = (2*vp3-7*vp2+11*vp1)/6;
q1 = (-vp2+5*vp1+2*v0)/6;
q2 = (2*vp1+5*v0-vm1)/6;
b0 = 13/12*(vp3-2*vp2+vp1).^2 + 0.25*(vp3-4*vp2+3*vp1).^2;
b1 = 13/12*(vp2-2*vp1+v0).^2 + 0.25*(vp2-v0).^2;
b2 = 13/12*(vp1-2*v0+vm1).^2 + 0.25*(3*vp1-4*v0+vm1).^2;
a0 = 0.1./(b0+epsW).^2; a1 = 0.6./(b1+epsW).^2; a2 = 0.3./(b2+epsW).^2;
aSum = a0+a1+a2;
qR = (a0.*q0+a1.*q1+a2.*q2)./aSum;
end


%% ========================================================================
%  Scalar MR-WENO5 reconstruction (Zhu & Shu, JCP 375:659-683, 2018)
%  ========================================================================
function qL = mrweno5_left(vm2,vm1,v0,vp1,vp2)
% left state at interface i+1/2. Nested central stencils T1={i}, T2={i-1,i,i+1}, T3={i-2,...,i+2}
epsW = 1e-10;
g12 = 1/11; g22 = 10/11;               % level-2 linear weights gamma_{1,2}, gamma_{2,2}
g13 = 1/111; g23 = 10/111; g33 = 100/111;

% ---- interface values of the polynomials of each level ----
p1h = v0;                              % p1 = q1
D1 = 0.5*(vp1-vm1); D2 = 0.5*(vp1-2*v0+vm1);
q2h = v0+0.5*D1+D2/6;                  % = -vm1/6+5*v0/6+vp1/3
q3h = (2*vm2-13*vm1+47*v0+27*vp1-3*vp2)/60;   % fifth-order linear upwind value
p2h = (q2h-g12*p1h)/g22;
p3h = (q3h-g13*p1h-g23*p2h)/g33;

% ---- smoothness indicators (integrals of generalized derivatives in xi=(x-xi)/dx) ----
c1 = D1/g22; c2 = D2/g22;              % xi and xi^2 coefficients of p2
b2 = c1.^2+(13/3)*c2.^2;
% xi^0..xi^4 coefficients of q3 (exact rational form of the cell-average reconstruction matrix A^{-1})
cq0 = (9*vm2-116*vm1+2134*v0-116*vp1+9*vp2)/1920;
cq1 = (5*vm2-34*vm1+34*vp1-5*vp2)/48;
cq2 = (-vm2+12*vm1-22*v0+12*vp1-vp2)/16;
cq3 = (-vm2+2*vm1-2*vp1+vp2)/12;
cq4 = (vm2-4*vm1+6*v0-4*vp1+vp2)/24;
% xi^1..xi^4 coefficients of p3 = (q3-g13*p1-g23*p2)/g33 (p1=v0, constant)
d1 = (cq1-g23*c1)/g33;
d2 = (cq2-g23*c2)/g33;
d3 = cq3/g33;
d4 = cq4/g33;
b3 = d1.^2+(13/3)*d2.^2+0.5*d1.*d3+(3129/80)*d3.^2 ...
   +(21/5)*d2.*d4+(87617/140)*d4.^2;
% beta1 (Zhu-Shu eqs. (2.16)-(2.20), kappa=2 for fifth order)
s0 = (v0-vm1).^2; s1 = (vp1-v0).^2;
gb0 = ones(size(s0)); gb0(s0<s1) = 10; gb1 = 11-gb0;
g0 = gb0/11; g1 = gb1/11;
ds = abs(s0-s1).^2;
sig0 = g0.*(1+ds./(s0+epsW)); sig1 = g1.*(1+ds./(s1+epsW));
b1 = ((sig0.*(v0-vm1)+sig1.*(vp1-v0))./(sig0+sig1)).^2;

% ---- WENO-Z-type nonlinear weights ----
tau3 = (0.5*(abs(b3-b1)+abs(b3-b2))).^2;
a1 = g13*(1+tau3./(epsW+b1));
a2 = g23*(1+tau3./(epsW+b2));
a3 = g33*(1+tau3./(epsW+b3));
qL = (a1.*p1h+a2.*p2h+a3.*p3h)./(a1+a2+a3);
end


function qR = mrweno5_right(vm1,v0,vp1,vp2,vp3)
% right state at interface i+1/2 (mirror of the left state)
qR = mrweno5_left(vp3,vp2,vp1,v0,vm1);
end


%% ========================================================================
%  Boundary extension
%  ========================================================================
function qe = extend_array(q,ng,bc)
% q: ny x nx -> qe: (ny+2ng) x (nx+2ng)
% bc: 'periodic' periodic on both sides | 'sponge'/'zerogradient' zero-gradient on both sides
%     'mix' zero-gradient in x, periodic in y (oblique-incidence absorbing test)

switch lower(bc)
    case 'periodic'
        ix = mod((1-ng:size(q,2)+ng)-1,size(q,2))+1;
        iy = mod((1-ng:size(q,1)+ng)-1,size(q,1))+1;
        qe = q(iy,ix);
    case {'sponge','zerogradient'}
        qx = [repmat(q(:,1),1,ng),q,repmat(q(:,end),1,ng)];
        qe = [repmat(qx(1,:),ng,1);qx;repmat(qx(end,:),ng,1)];
    case 'mix'
        qx = [repmat(q(:,1),1,ng),q,repmat(q(:,end),1,ng)];   % x zero-gradient
        iy = mod((1-ng:size(qx,1)+ng)-1,size(qx,1))+1;        % y periodic
        qe = qx(iy,:);
    otherwise
        error('unknown boundary type: %s',bc);
end
end


%% ========================================================================
%  Sponge layer
%  ========================================================================
function eta = make_sponge(par,dt,axisSel)
% eta = exp(-alphaA*dt*(d/delta)^2), including the dt factor (time-step convergence)
% axisSel: 'both' (default) | 'x' | 'y'
if nargin < 3, axisSel = 'both'; end
eta = ones(par.ny,par.nx);
if ~par.useSponge || par.Na<=0, return; end

deltaX = par.Na*par.dx; deltaY = par.Na*par.dy;
[X,Y] = meshgrid(par.x,par.y);
switch lower(axisSel)
    case 'both'
        dxAbs = max(0,abs(X)-(par.Lx/2-deltaX))/deltaX;
        dyAbs = max(0,abs(Y)-(par.Ly/2-deltaY))/deltaY;
    case 'x'
        dxAbs = max(0,abs(X)-(par.Lx/2-deltaX))/deltaX;
        dyAbs = zeros(size(X));
    case 'y'
        dxAbs = zeros(size(X));
        dyAbs = max(0,abs(Y)-(par.Ly/2-deltaY))/deltaY;
end
dNormalized = sqrt(dxAbs.^2+dyAbs.^2);
eta = exp(-par.alphaA*dt*dNormalized.^2);
end


function U = apply_sponge(U,eta,par)
if ~par.useSponge, return; end
for m = 1:3
    U(m,:,:) = reshape(U(m,:,:),par.ny,par.nx).*eta;
end
end


%% ========================================================================
%  Time integration
%  ========================================================================
function Unew = rk3_step(U,dt,par,medium,eta)
U0 = U;
L0 = spatial_operator(U0,par,medium);
U1 = U0+dt*L0;
U1 = apply_sponge(U1,eta,par);
L1 = spatial_operator(U1,par,medium);
U2 = 0.75*U0+0.25*(U1+dt*L1);
U2 = apply_sponge(U2,eta,par);
L2 = spatial_operator(U2,par,medium);
Unew = U0/3+2*(U2+dt*L2)/3;
Unew = apply_sponge(Unew,eta,par);
end


function Unew = rk3_step_source(U,dt,t,par,medium,eta)
% TVD-RK3 step with a temporal Ricker point source (source applied to the pressure component only)
U0 = U;
[is,js] = source_index(par);
srcScale = par.sourceAmp/(par.dx*par.dy);

S0 = ricker_wavelet(t,par.f0,par.t0)*srcScale;
L0 = spatial_operator(U0,par,medium);
U1 = U0+dt*L0;
U1(1,js,is) = U1(1,js,is)+dt*S0;
U1 = apply_sponge(U1,eta,par);

S1 = ricker_wavelet(t+dt,par.f0,par.t0)*srcScale;
L1 = spatial_operator(U1,par,medium);
U2 = 0.75*U0+0.25*(U1+dt*L1);
U2(1,js,is) = U2(1,js,is)+0.25*dt*S1;
U2 = apply_sponge(U2,eta,par);

S2 = ricker_wavelet(t+0.5*dt,par.f0,par.t0)*srcScale;
L2 = spatial_operator(U2,par,medium);
Unew = U0/3+2*(U2+dt*L2)/3;
Unew(1,js,is) = Unew(1,js,is)+(2/3)*dt*S2;
Unew = apply_sponge(Unew,eta,par);
end


function L = spatial_operator(U,par,medium)
switch lower(par.scheme)
    case {'weno5','mrweno5'}
        L = weno5_operator(U,par,medium);
    case 'cd2'
        L = cd2_operator(U,par,medium);
    otherwise
        error('unknown spatial scheme: %s',par.scheme);
end
end


%% ========================================================================
%  Characteristic WENO5 spatial operator
%  ========================================================================
function L = weno5_operator(U,par,medium)
ng = 3; ny = par.ny; nx = par.nx;
if strcmpi(par.scheme,'mrweno5')
    recL = @mrweno5_left; recR = @mrweno5_right;   % MR-WENO5 (Zhu & Shu 2018)
else
    recL = @weno5_left;   recR = @weno5_right;     % classical WENO5-JS
end

p = reshape(U(1,:,:),ny,nx);
u = reshape(U(2,:,:),ny,nx);
v = reshape(U(3,:,:),ny,nx);

pe = extend_array(p,ng,par.bc);
ue = extend_array(u,ng,par.bc);
ve = extend_array(v,ng,par.bc);

% medium parameters extended in the same way (periodic/zero-gradient/mix, consistent with the wavefield)
rhoe = extend_array(medium.rho,ng,par.bc);
ce   = extend_array(medium.c,  ng,par.bc);
Ke   = extend_array(medium.K,  ng,par.bc);

% x-direction flux: interfaces iF=1..nx+1 (between cells iF-1 and iF, 1-based)
FxHat = zeros(ny,nx+1,3);
for j = 1:ny
    je = j+ng;
    for iF = 1:nx+1
        ie = iF+ng;                 % column of the right cell of the interface in the extended array
        rhoL = rhoe(je,ie-1); rhoR = rhoe(je,ie);
        cL = ce(je,ie-1);     cR = ce(je,ie);
        KL = Ke(je,ie-1);     KR = Ke(je,ie);
        rhoA = 0.5*(rhoL+rhoR); KA = 0.5*(KL+KR);
        ZA = 0.5*(rhoL*cL+rhoR*cR);
        alpha = max(cL,cR);
        R = [ZA,-ZA,0; 1,1,0; 0,0,1];
        LC = [1/(2*ZA),0.5,0; -1/(2*ZA),0.5,0; 0,0,1];
        % left-state stencil: extended columns ie-2..ie+2
        UL = zeros(3,5);
        for s = 1:5
            ii = ie+s-3;
            UL(:,s) = [pe(je,ii);ue(je,ii);ve(je,ii)];
        end
        % right-state stencil: extended columns ie-1..ie+3
        UR = zeros(3,5);
        for s = 1:5
            ii = ie+s-2;
            UR(:,s) = [pe(je,ii);ue(je,ii);ve(je,ii)];
        end
        WL = LC*UL;  WR = LC*UR;
        Wleft = zeros(3,1); Wright = zeros(3,1);
        for m = 1:3
            Wleft(m)  = recL(WL(m,1),WL(m,2),WL(m,3),WL(m,4),WL(m,5));
            Wright(m) = recR(WR(m,1),WR(m,2),WR(m,3),WR(m,4),WR(m,5));
        end
        Um = R*Wleft; Up = R*Wright;
        Fm = [KA*Um(2);Um(1)/rhoA;0];
        Fp = [KA*Up(2);Up(1)/rhoA;0];
        FxHat(j,iF,:) = reshape(0.5*(Fm+Fp-alpha*(Up-Um)),1,1,3);
    end
end

% y-direction flux
GyHat = zeros(ny+1,nx,3);
for jF = 1:ny+1
    je = jF+ng;
    for i = 1:nx
        ie = i+ng;
        rhoB = rhoe(je-1,ie); rhoT = rhoe(je,ie);
        cB = ce(je-1,ie);     cT = ce(je,ie);
        KB = Ke(je-1,ie);     KT = Ke(je,ie);
        rhoA = 0.5*(rhoB+rhoT); KA = 0.5*(KB+KT);
        ZA = 0.5*(rhoB*cB+rhoT*cT);
        alpha = max(cB,cT);
        R = [ZA,-ZA,0; 0,0,1; 1,1,0];
        LC = [1/(2*ZA),0,0.5; -1/(2*ZA),0,0.5; 0,1,0];
        UL = zeros(3,5);
        for s = 1:5
            jj = je+s-3;
            UL(:,s) = [pe(jj,ie);ue(jj,ie);ve(jj,ie)];
        end
        UR = zeros(3,5);
        for s = 1:5
            jj = je+s-2;
            UR(:,s) = [pe(jj,ie);ue(jj,ie);ve(jj,ie)];
        end
        WL = LC*UL;  WR = LC*UR;
        Wleft = zeros(3,1); Wright = zeros(3,1);
        for m = 1:3
            Wleft(m)  = recL(WL(m,1),WL(m,2),WL(m,3),WL(m,4),WL(m,5));
            Wright(m) = recR(WR(m,1),WR(m,2),WR(m,3),WR(m,4),WR(m,5));
        end
        Um = R*Wleft; Up = R*Wright;
        Gm = [KA*Um(3);0;Um(1)/rhoA];
        Gp = [KA*Up(3);0;Up(1)/rhoA];
        GyHat(jF,i,:) = reshape(0.5*(Gm+Gp-alpha*(Up-Um)),1,1,3);
    end
end

% conservative difference
L = zeros(3,ny,nx);
for m = 1:3
    Fx = FxHat(:,:,m); Gy = GyHat(:,:,m);
    dFdx = (Fx(:,2:end)-Fx(:,1:end-1))/par.dx;
    dGdy = (Gy(2:end,:)-Gy(1:end-1,:))/par.dy;
    L(m,:,:) = reshape(-(dFdx+dGdy),1,ny,nx);
end
end


%% ========================================================================
%  CD2 reference operator
%  ========================================================================
function L = cd2_operator(U,par,medium)
ng = 1; ny = par.ny; nx = par.nx;
p = reshape(U(1,:,:),ny,nx);
u = reshape(U(2,:,:),ny,nx);
v = reshape(U(3,:,:),ny,nx);
pe = extend_array(p,ng,par.bc);
ue = extend_array(u,ng,par.bc);
ve = extend_array(v,ng,par.bc);
ix = 2:nx+1; iy = 2:ny+1;
px = (pe(iy,ix+1)-pe(iy,ix-1))/(2*par.dx);
py = (pe(iy+1,ix)-pe(iy-1,ix))/(2*par.dy);
ux = (ue(iy,ix+1)-ue(iy,ix-1))/(2*par.dx);
vy = (ve(iy+1,ix)-ve(iy-1,ix))/(2*par.dy);
Lp = -medium.K.*(ux+vy);
Lu = -px./medium.rho;
Lv = -py./medium.rho;
L = zeros(3,ny,nx);
L(1,:,:) = reshape(Lp,1,ny,nx);
L(2,:,:) = reshape(Lu,1,ny,nx);
L(3,:,:) = reshape(Lv,1,ny,nx);
end


%% ========================================================================
%  Homogeneous medium: spatial Ricker initial pulse + CD2 comparison
%  ========================================================================
function run_homogeneous(n)

fprintf('\n---------- homogeneous medium: spatial Ricker (f0=6.25) ----------\n');

par = default_parameters(n);
par.tEnd = 0.375;
par.xs = 0.0; par.ys = 0.0;

[X,Y] = meshgrid(par.x,par.y);
snapTimes = [0,0.125,0.25,0.375];
rx = 0.25; ry = 0.0;        % receiver (the direct wave passes it before t=0.25)

results = struct();
for scheme = ["mrweno5","weno5","cd2"]
    par.scheme = char(scheme);
    medium = homogeneous_medium(par,1.0,1.0);
    cmax = 1.0;
    dt = par.CFL*min(par.dx,par.dy)/cmax;
    nt = ceil(par.tEnd/dt); dt = par.tEnd/nt;
    eta = make_sponge(par,dt,'both');

    U = zeros(3,n,n);
    U(1,:,:) = reshape(ricker_spatial(X,Y,par.xs,par.ys,par.lambda0),1,n,n);

    [~,ir] = min(abs(par.x-rx)); [~,jr] = min(abs(par.y-ry));
    record = zeros(nt+1,1); record(1) = U(1,jr,ir);
    snaps = zeros(n,n,4);
    snaps(:,:,1) = reshape(U(1,:,:),n,n);
    snapIndex = 2;

    for it = 1:nt
        U = rk3_step(U,dt,par,medium,eta);
        t = it*dt;
        record(it+1) = U(1,jr,ir);
        if snapIndex<=4 && t>=snapTimes(snapIndex)-0.5*dt
            snaps(:,:,snapIndex) = reshape(U(1,:,:),n,n);
            snapIndex = snapIndex+1;
        end
        assert(all(isfinite(U(:))),'NaN or Inf encountered in the simulation.');
    end
    results.(char(scheme)).snaps = snaps;
    results.(char(scheme)).record = record;
    fprintf('  %s done: nt=%d, max|p|=%.3e.\n',scheme,nt,max(abs(record)));
end

% snapshot figure (MR-WENO5)
figure('Color','w','Name','Homogeneous snapshots');
for k = 1:4
    subplot(2,2,k);
    imagesc(par.x,par.y,results.mrweno5.snaps(:,:,k));
    axis image; set(gca,'YDir','normal'); colorbar;
    xlabel('x'); ylabel('y');
    title(sprintf('t=%.3f',snapTimes(k)));
end

% comparison of the three schemes: profile + time history + spectrum
[~,j0] = min(abs(par.y));
dtRec = par.tEnd/(numel(results.mrweno5.record)-1);
time = (0:numel(results.mrweno5.record)-1)'*dtRec;
figure('Color','w','Name','MR-WENO5 vs WENO5-JS vs CD2');
subplot(1,3,1);
plot(par.x,squeeze(results.mrweno5.snaps(round(j0),:,3)),'r-','LineWidth',1.4); hold on;
plot(par.x,squeeze(results.weno5.snaps(round(j0),:,3)),'b--','LineWidth',1.2);
plot(par.x,squeeze(results.cd2.snaps(round(j0),:,3)),'k:','LineWidth',1.2);
xlabel('x'); ylabel('p'); xlim([-0.6,0.6]); grid on;
legend('MR-WENO5','WENO5-JS','CD2'); title('(a) profile along y=0 at t=0.25');
subplot(1,3,2);
plot(time,results.mrweno5.record,'r-','LineWidth',1.2); hold on;
plot(time,results.weno5.record,'b--','LineWidth',1.0);
plot(time,results.cd2.record,'k:','LineWidth',1.0);
xlabel('t'); ylabel('p'); grid on;
legend('MR-WENO5','WENO5-JS','CD2'); title('(b) time history at receiver (0.25,0)');
subplot(1,3,3);
SM = abs(fft(results.mrweno5.record));
SW = abs(fft(results.weno5.record)); SC = abs(fft(results.cd2.record));
fr = (0:numel(time)-1)'/(numel(time)*dtRec);
half = 1:floor(numel(time)/2);
plot(fr(half),SM(half)/max(SM),'r-','LineWidth',1.2); hold on;
plot(fr(half),SW(half)/max(SW),'b--','LineWidth',1.0);
plot(fr(half),SC(half)/max(SC),'k:','LineWidth',1.0);
xline(par.f0,'k:'); xlim([0,3*par.f0]); grid on;
xlabel('f (dimensionless)'); ylabel('normalised amplitude spectrum');
legend('MR-WENO5','WENO5-JS','CD2'); title('(c) normalised amplitude spectrum');
end


%% ========================================================================
%  Temporal point source vs 2-D analytical solution (numerically integrated Green function)
%  ========================================================================
function run_analytic_check(n)

fprintf('\n---------- point-source analytical validation (f0=6.25) ----------\n');

par = default_parameters(n);
par.sourceType = 'time';
par.xs = 0.0; par.ys = 0.0;
tEnd = 1.0;

medium = homogeneous_medium(par,1,1);
recXY = [0.3,0.0; 0.6,0.0];
nr = size(recXY,1);
recIdx = zeros(nr,2);
for k = 1:nr
    [~,ir] = min(abs(par.x-recXY(k,1)));
    [~,jr] = min(abs(par.y-recXY(k,2)));
    recIdx(k,:) = [jr,ir];
end
recAll = struct();
for scheme = ["mrweno5","weno5"]
    par.scheme = char(scheme);
    dt = par.CFL*par.dx; nt = ceil(tEnd/dt); dt = tEnd/nt;
    eta = make_sponge(par,dt,'both');
    U = zeros(3,n,n);
    rec = zeros(nt+1,nr);
    for it = 1:nt
        U = rk3_step_source(U,dt,(it-1)*dt,par,medium,eta);
        for k = 1:nr
            rec(it+1,k) = U(1,recIdx(k,1),recIdx(k,2));
        end
    end
    recAll.(char(scheme)).rec = rec;
    fprintf('  %s done (nt=%d).\n',scheme,nt);
end
recM = recAll.mrweno5.rec; recJ = recAll.weno5.rec;
time = (0:nt)'*dt;

% analytical solution: p(r,t) = (1/2pi/c^2) d/dt int_0^u0 s(t-r/c*cosh u) du
% with u0 = acosh(c*t/r), c=1; s is the Ricker wavelet, the s(0) boundary term is kept
c = 1.0; f0 = par.f0; t0 = par.t0;
ds = @(tt) -2*pi^2*f0^2*(tt-t0).*(3-2*pi^2*f0^2*(tt-t0).^2) ...
    .*exp(-pi^2*f0^2*(tt-t0).^2);
s0 = ricker_wavelet(0,f0,t0);

figure('Color','w','Name','Analytic comparison');
for k = 1:nr
    r = recXY(k,1);
    pA = zeros(nt+1,1);
    nu = 3000;
    for itt = 1:nt+1
        t = time(itt);
        if t <= r/c, continue; end
        u0 = acosh(c*t/r);
        uu = linspace(0,u0,nu);
        integ = trapz(uu,ds(t-(r/c)*cosh(uu)));
        pA(itt) = (integ + s0*c/sqrt(c^2*t^2-r^2))/(2*pi*c^2);
    end
    pkA = max(abs(pA));
    eM = max(abs(recM(:,k)-pA))/pkA; eJ = max(abs(recJ(:,k)-pA))/pkA;
    fprintf('  receiver r=%.2f: max relative error MR=%.2f%%, JS=%.2f%%\n', ...
        r,100*eM,100*eJ);
    subplot(1,nr,k);
    plot(time,pA,'k-','LineWidth',1.8); hold on;
    plot(time,recJ(:,k),'b--','LineWidth',1.1);
    plot(time,recM(:,k),'r-','LineWidth',1.0);
    xlabel('t'); ylabel('p'); grid on;
    legend('Analytical','WENO5-JS','MR-WENO5'); title(sprintf('receiver (%.1f,0)',r));
end
end


%% ========================================================================
%  Fifth-order accuracy test (periodic boundaries, analytical initial data, dt = dx^(5/3))
%  ========================================================================
function run_convergence_test()

fprintf('\n---------- periodic-boundary accuracy test (source-free evolution) ----------\n');

nList = [20,40,80,160,320];
tEnd = 0.1; Cdt = 1.0;      % as in the paper: C=1
% phase-shifted standing-wave initial data: avoids the degenerate case of extrema exactly aligned with cell boundaries
phx = 0.37; phy = 0.13;

for scheme = ["mrweno5","weno5"]
    errP = zeros(size(nList)); errU = errP; errV = errP;
    for k = 1:numel(nList)
        n = nList(k);
        par = default_parameters(n);
        par.bc = 'periodic'; par.useSponge = false; par.scheme = char(scheme);
        medium = homogeneous_medium(par,1.0,1.0);
        eta = ones(n,n);
        [X,Y] = meshgrid(par.x,par.y);
        omega = 2*sqrt(2)*pi;
        U = zeros(3,n,n);
        U(1,:,:) = reshape(sin(2*pi*(X-phx)).*sin(2*pi*(Y-phy)),1,n,n);
        dt = Cdt*par.dx^(5/3);
        nt = ceil(tEnd/dt); dt = tEnd/nt;
        for it = 1:nt
            U = rk3_step(U,dt,par,medium,eta);
        end
        pExact = sin(2*pi*(X-phx)).*sin(2*pi*(Y-phy))*cos(omega*tEnd);
        uExact = -(sqrt(2)/2)*cos(2*pi*(X-phx)).*sin(2*pi*(Y-phy))*sin(omega*tEnd);
        vExact = -(sqrt(2)/2)*sin(2*pi*(X-phx)).*cos(2*pi*(Y-phy))*sin(omega*tEnd);
        pNum = reshape(U(1,:,:),n,n);
        uNum = reshape(U(2,:,:),n,n);
        vNum = reshape(U(3,:,:),n,n);
        errP(k) = sqrt(mean((pNum(:)-pExact(:)).^2));
        errU(k) = sqrt(mean((uNum(:)-uExact(:)).^2));
        errV(k) = sqrt(mean((vNum(:)-vExact(:)).^2));
        fprintf('%s n=%d done (nt=%d).\n',scheme,n,nt);
    end
    fprintf('\nscheme %s:\n',scheme);
    fprintf('   n       L2(p)       order      L2(u)       order      L2(v)       order\n');
    for k = 1:numel(nList)
        if k==1
            fprintf('%4d   %.4e    ---    %.4e    ---    %.4e    ---\n', ...
                nList(k),errP(k),errU(k),errV(k));
        else
            fprintf('%4d   %.4e   %6.3f   %.4e   %6.3f   %.4e   %6.3f\n', ...
                nList(k),errP(k),log2(errP(k-1)/errP(k)), ...
                errU(k),log2(errU(k-1)/errU(k)),errV(k),log2(errV(k-1)/errV(k)));
        end
    end
end
end


%% ========================================================================
%  Absorbing boundary: oblique-incidence plane-wave test
%  ========================================================================
function run_absorption_test()
% For 1-D normal incidence the "zero-gradient ghost cells + upwind flux"
% combination is almost transparent to a purely outgoing characteristic
% wave, and 2-D point-source records are contaminated by the 2-D wake;
% therefore an oblique plane-wave test with periodic y and an x sponge is
% used. The incidence angle theta satisfies sin(theta)=m*lambda0/Ly;
% m=8, Ly=2 -> theta=39.8 deg (so that the y-periodicity is exact).
%
% Receiver at x=0.61 (a grid point on both the 100 and 300 grids, avoiding
% spurious misalignment differences).

fprintf('\n---------- absorbing boundary: oblique plane wave ----------\n');

lam0 = 0.16;                    % f0=6.25, c=1
m = 8; Ly = 2.0;
sth = m*lam0/Ly; cth = sqrt(1-sth^2);
fprintf('incidence angle %.2f deg.\n',asind(sth));

T = 1.8; rx = 0.61;

% reference solution: [-3,3]x[-1,1], 300x100, no absorbing layer (MR-WENO5)
parRef = default_parameters(100);
parRef.Lx = 6.0; parRef.nx = 300;
parRef.dx = parRef.Lx/parRef.nx;
parRef.x = -parRef.Lx/2+((1:parRef.nx)-0.5)*parRef.dx;
parRef.bc = 'mix'; parRef.useSponge = false; parRef.scheme = 'mrweno5';
[tRef,recRef] = oblique_run(parRef,T,rx,cth,sth,lam0);
fprintf('reference solution done.\n');

% direct-wave peak -> reflection window
early = tRef<=1.0;
[~,kp] = max(abs(recRef(early)));
t1 = tRef(kp)+0.3;
pkRef = max(abs(recRef));

NaList = [0,5,10,15,20,25,30];
figure('Color','w','Name','Sponge oblique test'); hold on;
for scheme = ["mrweno5","weno5"]
    fprintf('\nscheme %s:\n Na      R(%%)\n',scheme);
    Rtab = zeros(size(NaList));
    for k = 1:numel(NaList)
        par = default_parameters(100);
        par.bc = 'mix'; par.useSponge = true; par.Na = NaList(k);
        par.scheme = char(scheme);
        [t,rec] = oblique_run(par,T,rx,cth,sth,lam0);
        recI = interp1(tRef,recRef,t,'linear',0);
        late = t>=t1;
        Rtab(k) = max(abs(rec(late)-recI(late)))/pkRef;
        fprintf('%3d   %8.3f\n',NaList(k),100*Rtab(k));
    end
    if scheme == "mrweno5"
        plot(NaList,100*Rtab,'ro-','LineWidth',1.5);
    else
        plot(NaList,100*Rtab,'bs--','LineWidth',1.3);
    end
end
grid on; xlabel('N_a'); ylabel('R (%)');
legend('MR-WENO5','WENO5-JS');
title(sprintf('reflection coefficient vs sponge thickness, oblique incidence %.1f deg',asind(sth)));
end


function [time,record] = oblique_run(par,T,rx,cth,sth,lam0)
% advance the oblique (right-going) plane-wave initial condition and record
[X,Y] = meshgrid(par.x,par.y);
sC = -0.31;
sg = X*cth+Y*sth-sC;
arg = pi^2*sg.^2/lam0^2;
p0 = (1-2*arg).*exp(-arg);
U = zeros(3,par.ny,par.nx);
U(1,:,:) = reshape(p0,1,par.ny,par.nx);
U(2,:,:) = reshape(p0*cth,1,par.ny,par.nx);   % right-going plane wave u=p*n/(rho*c), rho*c=1
U(3,:,:) = reshape(p0*sth,1,par.ny,par.nx);

medium = homogeneous_medium(par,1.0,1.0);
dt = par.CFL*par.dx; nt = ceil(T/dt); dt = T/nt;
eta = make_sponge(par,dt,'x');

[~,ir] = min(abs(par.x-rx)); [~,jr] = min(abs(par.y));
time = (0:nt)'*dt;
record = zeros(nt+1,1); record(1) = U(1,jr,ir);
for it = 1:nt
    U = rk3_step(U,dt,par,medium,eta);
    record(it+1) = U(1,jr,ir);
end
end


%% ========================================================================
%  Layered medium: reflection coefficient by the difference method
%  ========================================================================
function run_layered_medium(n)
% Interface at y=0.2: upper layer c1=1, rho1=1 (Z1=1); lower layer
% c2=2, rho2=1.25 (Z2=2.5). The source (0,0.5) and the receiver (0,0.3)
% are both above the interface.
% Difference method: D = layered record - homogeneous record with the same
% source = pure reflected wave; the image-source record (homogeneous
% medium, source at the image point (0,-0.1)) provides the geometrical-
% spreading reference; the peak ratio approximates the normal-incidence
% reflection coefficient R_th = (Z2-Z1)/(Z2+Z1) = 3/7.

fprintf('\n---------- layered medium: difference-method reflection ----------\n');

par = default_parameters(n);
par.tEnd = 0.6;

modes = {'layered','homo','image'};
recs = struct();
for scheme = ["mrweno5","weno5"]
    par.scheme = char(scheme);
    for k = 1:3
        mode = modes{k};
        [X,Y] = meshgrid(par.x,par.y);
        medium = homogeneous_medium(par,1.0,1.0);
        switch mode
            case 'layered'
                rho = ones(n,n); c = ones(n,n);
                low = Y<0.2;
                rho(low) = 1.25; c(low) = 2.0;
                medium.rho = rho; medium.c = c; medium.K = rho.*c.^2;
                ys = 0.5; cmax = 2.0;
            case 'homo'
                ys = 0.5; cmax = 1.0;
            case 'image'
                ys = -0.1; cmax = 1.0;
        end
        U = zeros(3,n,n);
        U(1,:,:) = reshape(ricker_spatial(X,Y,0,ys,par.lambda0),1,n,n);
        dt = par.CFL*par.dx/cmax; nt = ceil(par.tEnd/dt); dt = par.tEnd/nt;
        eta = make_sponge(par,dt,'both');
        [~,ir] = min(abs(par.x)); [~,jr] = min(abs(par.y-0.3));
        record = zeros(nt+1,1); record(1) = U(1,jr,ir);
        snap = cell(1,2); snapT = [0.25,0.45]; sc = 0;
        for it = 1:nt
            U = rk3_step(U,dt,par,medium,eta);
            record(it+1) = U(1,jr,ir);
            if strcmp(mode,'layered') && sc<2 && it*dt>=snapT(sc+1)-0.5*dt
                sc = sc+1;
                snap{sc} = reshape(U(1,:,:),n,n);
            end
            assert(all(isfinite(U(:))),'NaN or Inf encountered in the layered-medium run.');
        end
        recs.(char(scheme)).(mode).t = (0:nt)'*dt;
        recs.(char(scheme)).(mode).rec = record;
        if strcmp(mode,'layered')
            recs.(char(scheme)).snaps = snap;
        end
        fprintf('  %s/%s done (nt=%d).\n',scheme,mode,nt);
    end
end

Z1 = 1.0; Z2 = 1.25*2.0;
Rth = (Z2-Z1)/(Z2+Z1);
fprintf('theoretical normal-incidence reflection coefficient R_th = %.4f.\n',Rth);

for scheme = ["mrweno5","weno5"]
    S = recs.(char(scheme));
    tL = S.layered.t;
    recHi = interp1(S.homo.t,S.homo.rec,tL,'linear',0);
    D = S.layered.rec - recHi;
    w = tL>=0.32 & tL<=0.55;
    Ar = max(abs(D(w)));
    wi = S.image.t>=0.32 & S.image.t<=0.55;
    Ai = max(abs(S.image.rec(wi)));
    fprintf('%s: reflected peak=%.4e, image peak=%.4e, ratio=%.4f (deviation from R_th %.1f%%).\n', ...
        scheme,Ar,Ai,Ar/Ai,100*abs(Ar/Ai-Rth)/Rth);
    recs.(char(scheme)).D = D;
end

% plotting
[X,Y] = meshgrid(par.x,par.y);
cmod = ones(n,n); cmod(Y<0.2) = 2.0;
figure('Color','w','Name','Layered medium');
subplot(2,2,1);
imagesc(par.x,par.y,cmod); axis image; set(gca,'YDir','normal'); colorbar;
hold on; plot(0,0.5,'rp','MarkerFaceColor','r','MarkerSize',12);
plot(0,0.3,'kv','MarkerFaceColor','k','MarkerSize',8);
yline(0.2,'w--','LineWidth',1.2);      % interface position
xlabel('x'); ylabel('y'); title('(a) velocity model (interface y=0.2)');
subplot(2,2,2);
imagesc(par.x,par.y,recs.mrweno5.snaps{1}); axis image; set(gca,'YDir','normal');
colorbar; yline(0.2,'k--'); xlabel('x'); ylabel('y'); title('(b) MR-WENO5 t=0.25');
subplot(2,2,3);
imagesc(par.x,par.y,recs.mrweno5.snaps{2}); axis image; set(gca,'YDir','normal');
colorbar; yline(0.2,'k--'); xlabel('x'); ylabel('y'); title('(c) MR-WENO5 t=0.45');
subplot(2,2,4);
plot(recs.mrweno5.layered.t,recs.mrweno5.D,'r-','LineWidth',1.3); hold on;
plot(recs.weno5.layered.t,recs.weno5.D,'b--','LineWidth',1.2);
plot(recs.mrweno5.image.t,recs.mrweno5.image.rec*Rth,'k:','LineWidth',1.2);
xline(0.4,'k:'); xlim([0.2,0.6]); grid on;
xlabel('t'); ylabel('p');
legend('differenced reflection (MR-WENO5)','differenced reflection (WENO5-JS)','image source x R_{th}');
title('(d) differenced reflection at the receiver vs image-source reference');
end


%% ========================================================================
%  Energy evolution test (Gaussian-pulse initial data; the Ricker initial pulse is more dissipative)
%  ========================================================================
function run_energy_test()

fprintf('\n---------- periodic-boundary energy evolution test ----------\n');

n = 100;
par = default_parameters(n);
par.bc = 'periodic'; par.useSponge = false; par.CFL = 0.2;

[X,Y] = meshgrid(par.x,par.y);
tEnd = 0.375;

for icType = ["gauss","ricker"]
    for scheme = ["mrweno5","weno5","cd2"]
        par.scheme = char(scheme);
        medium = homogeneous_medium(par,1.0,1.0);
        eta = ones(n,n);
        U = zeros(3,n,n);
        if icType == "gauss"
            U(1,:,:) = reshape(exp(-(X.^2+Y.^2)/(2*0.1^2)),1,n,n);
        else
            U(1,:,:) = reshape(ricker_spatial(X,Y,0,0,par.lambda0),1,n,n);
        end
        dt = par.CFL*par.dx; nt = ceil(tEnd/dt); dt = tEnd/nt;
        E0 = acoustic_energy(U,par,medium);
        maxRel = 0;
        for it = 1:nt
            U = rk3_step(U,dt,par,medium,eta);
            E = acoustic_energy(U,par,medium);
            maxRel = max(maxRel,abs(E-E0)/E0);
        end
        fprintf('  %s/%s: max relative energy change %.3e.\n',scheme,icType,maxRel);
    end
end
end


function E = acoustic_energy(U,par,medium)
p = reshape(U(1,:,:),par.ny,par.nx);
u = reshape(U(2,:,:),par.ny,par.nx);
v = reshape(U(3,:,:),par.ny,par.nx);
e = p.^2./(2*medium.K)+0.5*medium.rho.*(u.^2+v.^2);
E = sum(e(:))*par.dx*par.dy;
end


%% ========================================================================
%  CFL sensitivity test
%  ========================================================================
function run_cfl_test()

fprintf('\n---------- CFL sensitivity test (160x160, t=0.25) ----------\n');

n = 160; tEnd = 0.25;
[X0,Y0] = deal([]);
cflList = [0.05,0.2,0.3,0.4,0.5,0.6];
for scheme = ["mrweno5","weno5"]
fprintf('\nscheme %s:\n',scheme);
pRef = [];
for cfl = cflList
    par = default_parameters(n);
    par.CFL = cfl; par.scheme = char(scheme);
    medium = homogeneous_medium(par,1.0,1.0);
    if isempty(X0)
        [X0,Y0] = meshgrid(par.x,par.y);
    end
    U = zeros(3,n,n);
    U(1,:,:) = reshape(ricker_spatial(X0,Y0,0,0,par.lambda0),1,n,n);
    dt = cfl*par.dx; nt = ceil(tEnd/dt); dt = tEnd/nt;
    eta = make_sponge(par,dt,'both');
    for it = 1:nt
        U = rk3_step(U,dt,par,medium,eta);
        assert(all(isfinite(U(:))),sprintf('CFL=%.2f blew up.',cfl));
    end
    p = reshape(U(1,:,:),n,n);
    if cfl == 0.05
        pRef = p;
        fprintf('  CFL=0.05 (reference) done.\n');
    else
        e = sqrt(mean((p(:)-pRef(:)).^2));
        fprintf('  CFL=%.1f: stable, L2 error relative to reference %.3e.\n',cfl,e);
    end
end
end
end


%% ========================================================================
%  Marmousi2 complex-model case study (physical units)
%  ========================================================================
function run_marmousi()
% Requires marm2vp.mat (variable marmvp, 2801x13601 samples, 1.25 m, km/s).
% A section x in [8,11] km, z in [0,2.5] km is cropped and decimated to
% 12.5 m (240x201). f0=15 Hz Ricker point source; the source and the
% receivers lie in the water layer at z~281 m. Constant density
% rho=1000 kg/m^3; sponge layer Na=20 on all four sides.

fprintf('\n---------- Marmousi2 case study ----------\n');

d = load('marm2vp.mat');
vFull = double(d.marmvp)*1000;          % (z,x), m/s
dec = 10;                               % 1.25 -> 12.5 m
dx = 1.25*dec;
ix0 = round(8000/dx)+1; ix1 = round(11000/dx)+1;
iz0 = 1; iz1 = round(2500/dx)+1;
v = vFull(iz0:dec:iz1, ix0:dec:ix1);
v = imgaussfilt(v,1.5);
[nz,nx] = size(v);
fprintf('model %dx%d, dx=%.1f m, velocity %.0f~%.0f m/s.\n',nx,nz,dx,min(v(:)),max(v(:)));

par.nx = nx; par.ny = nz;
par.Lx = nx*dx; par.Ly = nz*dx;
par.dx = dx; par.dy = dx;
par.x = -par.Lx/2+((1:nx)-0.5)*dx;
par.y = -par.Ly/2+((1:nz)-0.5)*dx;
par.CFL = 0.4;
par.bc = 'sponge'; par.useSponge = true; par.Na = 20;
par.alphaA = 40.0;             % 1/s (physical units, corresponding to dimensionless alphaA=10)
par.scheme = 'mrweno5';
par.f0 = 15; par.t0 = 1.2/par.f0;
par.sourceAmp = 1.0e6;         % amplitude scaling (arbitrary units)

medium.rho = 1000*ones(nz,nx);
medium.c = v;
medium.K = medium.rho.*v.^2;

cmax = max(v(:));
dt = par.CFL*dx/cmax;
T = 0.8; nt = ceil(T/dt); dt = T/nt;
fprintf('dt=%.3f ms, nt=%d.\n',dt*1000,nt);

js = 22;                       % just below the inner edge of the sponge (Na=20), z~281 m
[~,is] = min(abs(par.x));
par.xs = par.x(is); par.ys = par.y(js);
eta = make_sponge(par,dt,'both');

U = zeros(3,nz,nx);
snapT = [0.25,0.5,0.8];
snaps = cell(1,3); sc = 0;
gather = zeros(nt,nx);

for it = 1:nt
    U = rk3_step_source(U,dt,(it-1)*dt,par,medium,eta);
    gather(it,:) = reshape(U(1,js,:),1,nx);
    if sc<3 && it*dt>=snapT(sc+1)-0.5*dt
        sc = sc+1;
        snaps{sc} = reshape(U(1,:,:),nz,nx);
    end
    if mod(it,100)==0
        fprintf('  it=%d/%d, t=%.3f s, max|p|=%.2e.\n',it,nt,it*dt,max(abs(U(1,:)),[],'all'));
    end
    assert(all(isfinite(U(:))),'NaN or Inf encountered in the Marmousi run.');
end

zShow = par.y-min(par.y);      % 0 corresponds to the model top boundary
figure('Color','w','Name','Marmousi');
subplot(2,2,1);
imagesc(par.x/1000,zShow/1000,v); set(gca,'YDir','normal'); colorbar;
hold on; plot(par.x(is)/1000,zShow(js)/1000,'rp','MarkerFaceColor','r','MarkerSize',12);
xlabel('x (km)'); ylabel('z (km)'); title('(a) velocity model'); axis image;
subplot(2,2,2);
imagesc(par.x/1000,zShow/1000,snaps{1}); set(gca,'YDir','normal'); colorbar;
xlabel('x (km)'); ylabel('z (km)'); title('(b) t=0.25 s'); axis image;
subplot(2,2,3);
imagesc(par.x/1000,zShow/1000,snaps{2}); set(gca,'YDir','normal'); colorbar;
xlabel('x (km)'); ylabel('z (km)'); title('(c) t=0.5 s'); axis image;
subplot(2,2,4);
imagesc(par.x/1000,(1:nt)*dt,gather); set(gca,'YDir','normal'); colorbar;
xlabel('x (km)'); ylabel('t (s)'); title('(d) common-shot gather');
end


%% ========================================================================
%  DRP dispersion-dissipation analysis
%  ========================================================================
function plot_drp_analysis()

fprintf('\n---------- DRP dispersion-dissipation analysis ----------\n');

theta = linspace(1e-5,pi,2000);
kCD2 = sin(theta);
kCD4 = (8*sin(theta)-sin(2*theta))/6;
F = (1/30)*exp(-2i*theta) -(13/60)*exp(-1i*theta) +47/60 ...
    +(9/20)*exp(1i*theta) -(1/20)*exp(2i*theta);
kWENO = -1i*(1-exp(-1i*theta)).*F;

cCD2 = real(kCD2)./theta;
cCD4 = real(kCD4)./theta;
cWENO = real(kWENO)./theta;

reW = real(kWENO); imW = imag(kWENO);
A_WENO = ones(size(theta));
valid = abs(reW)>1e-12;
A_WENO(valid) = exp(2*pi*imW(valid)./reW(valid));
A_WENO = min(max(A_WENO,1e-16),1);

% quantitative output
i05 = find(theta<=0.5*pi,1,'last');
i04 = find(abs(cWENO-1)>0.02,1,'first');
fprintf('WENO5 phase-velocity error: %.2f%% at theta=0.5pi; critical theta/pi where it exceeds 2%%: %.3f.\n', ...
    100*abs(cWENO(i05)-1),theta(i04)/pi);
fprintf('CD2/CD4 errors at theta=0.5pi: %.2f%%/%.2f%%.\n', ...
    100*abs(cCD2(i05)-1),100*abs(cCD4(i05)-1));

figure('Color','w','Name','DRP analysis');
subplot(1,2,1);
plot(theta/pi,cWENO,'b-','LineWidth',1.6); hold on;
plot(theta/pi,cCD4,'r--','LineWidth',1.4);
plot(theta/pi,cCD2,'k:','LineWidth',1.7);
yline(1,'Color',[0.5,0.5,0.5]);
grid on; xlabel('\theta/\pi'); ylabel('c_{num}/c'); ylim([0,1.1]);
legend('WENO5','CD4','CD2','Location','southwest'); title('dispersion curves');
subplot(1,2,2);
semilogy(theta/pi,A_WENO,'b-','LineWidth',1.6); hold on;
semilogy(theta/pi,ones(size(theta)),'r--','LineWidth',1.4);
semilogy(theta/pi,ones(size(theta)),'k:','LineWidth',1.7);
grid on; xlabel('\theta/\pi'); ylabel('A(\theta)'); ylim([1e-8,1.1]);
legend('WENO5','CD4','CD2','Location','southwest'); title('dissipation curves');
end
