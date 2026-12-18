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

