%TEST_WRAP_MODEL Verification checks for the wrapped-gel model.
here = fileparts(mfilename('fullpath')); addpath(here);
p0 = WrapParams.paperDefaults();

% 1. near-incompressible plane strain matches the closed form
g = NeoHookeanGel(p0.E, 0.49999);
a = p0.a; H = p0.H;
s = WrappedLayerSolver.solve(g, H, 1/a, 1, 'planeStrain', 120);
t0 = WrappedLayerSolver.incompressiblePlaneStrainThickness(a, H);
assert(abs(s.t - t0)/t0 < 1e-4, 'closed-form thickness mismatch');

% 2. moment from section stresses is the derivative of the strain energy
k = linspace(0, 1/a, 41);
s = WrappedLayerSolver.solve(g, H, k, 1, 'planeStrain', 120);
assert(max(abs(cumtrapz(k, s.M) - s.W))/max(s.W) < 1e-3, 'M ~= dW/dkappa');

% 3. interface pressure balances hoop force (p0 = N/a)
assert(abs(s.pInterface(end) - s.N(end)/a)/s.pInterface(end) < 1e-3, 'p0 ~= N/a');

% 4. small-curvature limit gives linear bending stiffness 4 mu H^3/3
s1 = WrappedLayerSolver.solve(g, H, 1e-2, 1, 'planeStrain', 120);
assert(abs(s1.M/1e-2 - 4*g.mu*H^3/3)/(4*g.mu*H^3/3) < 1e-3, 'linear stiffness');

% 5. lift-off angle matches the linear estimate for a stiff tension
p = WrapParams(); p.T = 1e4;
r = WrapDistortionAnalysis(p).run();
D0 = r.transition.D0;
phiLin = acos(1 - r.transition.C(end)/p.T);
assert(abs(r.metrics.liftoffAngle - phiLin) < 1e-12);
assert(r.metrics.spanOffset > 0 && r.metrics.spanOffset < sqrt(D0/p.T));

% 6. compressible gel thins less than incompressible
s3 = WrappedLayerSolver.solve(NeoHookeanGel(p0.E, 0.3), H, 1/a, 1, 'planeStrain', 120);
assert(s3.t > t0);

% 7. SI S18 reference inputs and Table S7 predictions, at reported precision
assert(p0.E == 3e3 && p0.nu == 0.499 && p0.tauYield == 800);
assert(p0.R == 7.6e-3 && p0.H == 3e-3 && p0.bGel == 20e-3 && p0.wrapAngle == pi);
assert(p0.hw == 75e-6 && p0.bWeb == 75e-3 && p0.Ew == 4e9 && abs(p0.T*p0.bWeb - 10) < 1e-12);
A = WrapDistortionAnalysis(p0);
assert(A.nZ == 120);
r = A.run(); m = r.metrics;
assert(round(r.center.lt(1), 4) == 1.0049);
assert(round(r.center.t*1e3, 2) == 2.56 && round(100*(1 - m.thicknessRatio), 1) == 14.7);
assert(round(r.edge.t*1e3, 2) == 2.68 && round(100*(1 - m.thicknessRatioEdge), 1) == 10.6);
assert(round(m.midDepthMapError*1e3, 2) == -0.13 && round((r.center.t - p0.H)*1e3, 2) == -0.44);
assert(round(m.outerHoopStretch, 2) == 1.34 && round(100*m.unprintedTargetFraction, 1) == 14.7);
assert(round(m.liftoffAngle*180/pi, 1) == 8.7 && round(m.spanOffset*1e6) == 92);
assert(round(m.peakShear/1e3, 2) == 0.21 && round(m.maxTresca/1e3, 2) == 0.62);
assert(m.yieldRatio < 1 && m.yieldedFraction == 0);

% 8. The approximate S18 roller-radius and cast-thickness yield crossings
for geometry = {'R', 'H'}
    p = p0;
    if strcmp(geometry{1}, 'R'), p.R = 5.6e-3; else, p.H = 4.1e-3; end
    lambda0 = 1 + p.hw/(2*p.a);
    s = WrappedLayerSolver.solve(r.gel, p.H, p.kappaW, lambda0, 'planeStrain', A.nZ);
    assert(abs(max(s.tresca)/p.tauYield - 1) < 0.02, 'S18 yield-crossing mismatch');
end
disp('All wrap-model checks passed.');
