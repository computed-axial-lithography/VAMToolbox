%RUN_PAPER_CASE SI S18 reference case and sensitivity sweeps.
%   Writes Table S7 quantities, diagnostics, figures and CSV tables to ./output.

here = fileparts(mfilename('fullpath'));
addpath(here);
out = fullfile(here, 'output');
if ~exist(out, 'dir'), mkdir(out); end

p = WrapParams.paperDefaults();
A = WrapDistortionAnalysis(p);
res = A.run();
txt = A.summaryText();
disp(txt);
fid = fopen(fullfile(out, 'paper_case_summary.txt'), 'w'); fprintf(fid, '%s\n', txt); fclose(fid);

f = figure('Visible', 'off', 'Position', [0 0 1600 850]);
WrapPlotter.dashboard(f, res);
exportgraphics(f, fullfile(out, 'paper_case_dashboard.png'), 'Resolution', 200); close(f);
f = figure('Visible', 'off', 'Position', [0 0 1600 420]);
t = tiledlayout(f, 1, 3, 'TileSpacing', 'compact');
WrapPlotter.curvature(nexttile(t), res);
WrapPlotter.thicknessAlongS(nexttile(t), res);
WrapPlotter.shear(nexttile(t), res);
exportgraphics(f, fullfile(out, 'paper_case_tangent_points.png'), 'Resolution', 200); close(f);

%% Sweeps (one parameter at a time about the paper case)
sw = {
    'R',        logspace(log10(2e-3), log10(60e-3), 25), 'Roller radius R [mm]',      1e-3, true
    'H',        linspace(0.5e-3, 6e-3, 12),               'Flat gel thickness H [mm]', 1e-3, false
    'nu',      [0.30 0.35 0.40 0.45 0.48 0.49 0.495 0.499 0.4999], 'Gel Poisson ratio', 1, false
    'hw',       [25 50 75 100 125 175 250]*1e-6,          'Web thickness h_w [\mum]',  1e-6, false
    };
mi = WrapDistortionAnalysis.metricInfo();
show = {'thicknessRatio', 'thicknessRatioEdge', 'liftoffAngle', 'spanOffset', 'peakShear', 'yieldRatio'};
for k = 1:size(sw, 1)
    [name, vals, xl, sc, lg] = sw{k, :};
    fprintf('Sweeping %s...\n', name);
    tbl = WrapDistortionAnalysis.sweep(p, name, vals);
    writetable(tbl, fullfile(out, sprintf('sweep_%s.csv', name)));
    f = figure('Visible', 'off', 'Position', [0 0 1500 650]);
    t = tiledlayout(f, 2, 3, 'TileSpacing', 'compact');
    title(t, sprintf('Sweep of %s (other parameters at paper values)', xl));
    for j = 1:numel(show)
        m = mi(strcmp({mi.name}, show{j}));
        ax = nexttile(t);
        plot(ax, vals/sc, tbl.(m.name)/m.scale, 'o-', 'LineWidth', 1.3, 'MarkerSize', 4);
        if lg, ax.XScale = 'log'; end
        hold(ax, 'on'); xline(ax, p.(name)/sc, ':', 'paper'); hold(ax, 'off');
        grid(ax, 'on'); xlabel(ax, xl); ylabel(ax, sprintf('%s [%s]', m.label, m.unit));
    end
    exportgraphics(f, fullfile(out, sprintf('sweep_%s.png', name)), 'Resolution', 150); close(f);
end

%% Tension x modulus: compare tangent-point geometry against the linearized
%  stiffness ratio Pi. Fully wrapped thickness is independent of T and E.
Ts = logspace(log10(20), log10(3000), 14);
Es = [1e3 p.E 1e4 3e4];
G = struct('T', [], 'E', [], 'Pi', [], 'phi', [], 'delta', [], 'tau', [], 'mu', [], 'tH', [], 'yr', []);
for E = Es
    for T = Ts
        pk = p; pk.T = T; pk.E = E;
        r = WrapDistortionAnalysis(pk).run(); m = r.metrics;
        G.T(end+1) = T; G.E(end+1) = E; G.Pi(end+1) = m.tensionStiffnessRatio;
        G.phi(end+1) = m.liftoffAngle; G.delta(end+1) = m.spanOffset;
        G.tau(end+1) = m.peakShear; G.mu(end+1) = r.gel.mu; G.tH(end+1) = m.thicknessRatio;
        G.yr(end+1) = m.yieldRatio;
    end
end
writetable(struct2table(structfun(@(v) v(:), G, 'UniformOutput', false)), fullfile(out, 'grid_tension_modulus.csv'));
f = figure('Visible', 'off', 'Position', [0 0 1500 420]);
t = tiledlayout(f, 1, 4, 'TileSpacing', 'compact');
title(t, sprintf('Web tension and gel modulus (S18 tension: %.1f N/m)', p.T));
cols = lines(numel(Es));
ax = [nexttile(t) nexttile(t) nexttile(t) nexttile(t)];
for i = 1:numel(Es)
    k = G.E == Es(i); lab = sprintf('E = %g kPa', Es(i)/1e3);
    loglog(ax(1), G.Pi(k), G.phi(k)*180/pi, 'o-', 'Color', cols(i, :), 'DisplayName', lab); hold(ax(1), 'on');
    loglog(ax(2), G.Pi(k), G.delta(k)*1e6, 'o-', 'Color', cols(i, :), 'DisplayName', lab); hold(ax(2), 'on');
    semilogx(ax(3), G.T(k), G.tH(k), 'o-', 'Color', cols(i, :), 'DisplayName', lab); hold(ax(3), 'on');
    semilogx(ax(4), G.T(k), G.tau(k)/1e3, 'o-', 'Color', cols(i, :), 'DisplayName', lab); hold(ax(4), 'on');
end
xline(ax(3), p.T, ':', 'default', 'HandleVisibility', 'off'); xline(ax(4), p.T, ':', 'default', 'HandleVisibility', 'off');
xlabel(ax(1), '\Pi = T a^2 / (D_{web} + D_{gel})'); ylabel(ax(1), 'Lift-off angle [deg]');
xlabel(ax(2), '\Pi = T a^2 / (D_{web} + D_{gel})'); ylabel(ax(2), 'Straight-span offset [\mum]');
xlabel(ax(3), 'Web tension T [N/m]'); ylabel(ax(3), 't_{wrap}/H (strip centre, all E coincide)'); ylim(ax(3), [0.8 0.9]);
xlabel(ax(4), 'Web tension T [N/m]'); ylabel(ax(4), 'Peak gel-web shear [kPa]');
for a_ = ax, grid(a_, 'on'); end
legend(ax(4), 'Location', 'northwest');
exportgraphics(f, fullfile(out, 'tension_modulus_collapse.png'), 'Resolution', 150); close(f);

%% Reference curve at unit interface stretch (nu -> 0.5, plane strain)
aH = logspace(log10(0.5), log10(100), 200);
tH = sqrt(1 + 2./aH).*aH - aH;
f = figure('Visible', 'off', 'Position', [0 0 800 520]);
ax = axes(f);
semilogx(ax, aH, 100*(1 - tH), 'LineWidth', 1.8); hold(ax, 'on');
x0 = p.a/p.H; y0 = 100*(1 - res.metrics.thicknessRatio);
plot(ax, x0, y0, 'ro', 'MarkerFaceColor', 'r');
text(ax, x0*1.08, y0, sprintf('  S18 (with web stretch): %.1f%% thinner', y0));
for e = [1 5 10]
    xa = WrapDistortionAnalysis.radiusForThinning(1, e/100);
    plot(ax, [xa xa], [0 e], 'k:'); plot(ax, [aH(1) xa], [e e], 'k:');
    text(ax, xa, e, sprintf(' %d%% at a/H = %.1f', e, xa), 'VerticalAlignment', 'bottom');
end
grid(ax, 'on'); xlabel(ax, 'Interface radius / flat gel thickness, a/H');
ylabel(ax, 'Thickness reduction on roller [%]');
title(ax, 'Incompressible plane-strain reference (\lambda_0 = 1)');
exportgraphics(f, fullfile(out, 'universal_thinning_curve.png'), 'Resolution', 200); close(f);
fprintf('Outputs written to %s\n', out);
