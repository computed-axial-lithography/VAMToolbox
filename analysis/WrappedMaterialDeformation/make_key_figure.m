%MAKE_KEY_FIGURE Composite figure of the main wrapped-gel results (SI S18).
%   Requires output/grid_tension_modulus.csv from run_paper_case.

here = fileparts(mfilename('fullpath'));
addpath(here);
out = fullfile(here, 'output');

p = WrapParams.paperDefaults();
res = WrapDistortionAnalysis(p).run();

f = figure('Visible', 'off', 'Position', [0 0 1500 820], 'Color', 'w');
t = tiledlayout(f, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

% (a) wrapped cross-section, ideal vs predicted
ax = nexttile(t, 1, [2 1]);
WrapPlotter.crossSection(ax, res);
title(ax, sprintf('Ideal vs predicted (t_{wrap}/H = %.3f)', res.metrics.thicknessRatio));
lg = ax.Legend; lg.NumColumns = 1; lg.FontSize = 8;

% (b) radial position error vs depth
ax = nexttile(t, 2);
WrapPlotter.depthMapping(ax, res);

% (c) unit-interface-stretch reference and S18 result with web bending stretch
ax = nexttile(t, 3);
aH = logspace(log10(1), log10(60), 200);
semilogx(ax, aH, 100*(1 - (sqrt(1 + 2./aH) - 1).*aH), 'LineWidth', 1.8, 'Color', WrapPlotter.cReal);
hold(ax, 'on');
x0 = p.a/p.H; y0 = 100*(1 - res.metrics.thicknessRatio);
plot(ax, x0, y0, 'o', 'MarkerFaceColor', WrapPlotter.cEdge, 'MarkerEdgeColor', WrapPlotter.cEdge);
text(ax, x0*1.12, y0 + 0.6, 'S18 (with web stretch)', 'FontSize', 9);
for e = [5 10]
    xa = WrapDistortionAnalysis.radiusForThinning(1, e/100);
    plot(ax, [xa xa], [0 e], 'k:'); plot(ax, [1 xa], [e e], 'k:');
    text(ax, xa*1.08, e + 0.7, sprintf('%d%%: a/H = %.1f', e, xa), 'FontSize', 9);
end
hold(ax, 'off'); grid(ax, 'on'); box(ax, 'on'); ylim(ax, [0 30]);
xlabel(ax, 'Interface radius / flat thickness, a/H');
ylabel(ax, 'Thickness reduction on roller [%]');
title(ax, 'Incompressible reference (\lambda_0 = 1)');

% (d) where the target is recorded in the flat gel
ax = nexttile(t, 5);
WrapPlotter.printedMapping(ax, res);

% (e) compare the nonlinear tangent-point offset with the linear estimate
ax = nexttile(t, 6);
G = readtable(fullfile(out, 'grid_tension_modulus.csv'));
Es = unique(G.E); cols = lines(numel(Es));
for i = 1:numel(Es)
    k = G.E == Es(i);
    loglog(ax, G.Pi(k), G.delta(k)*1e6, 'o', 'Color', cols(i, :), 'MarkerSize', 4, ...
        'DisplayName', sprintf('E = %g kPa', Es(i)/1e3));
    hold(ax, 'on');
end
Pi = logspace(0, 3.2, 50);
loglog(ax, Pi, p.a./(2*Pi)*1e6, 'k-', 'DisplayName', '\delta = a/(2\Pi)');
yl = [3 3000];
loglog(ax, res.metrics.tensionStiffnessRatio, res.metrics.spanOffset*1e6, 'kp', ...
    'MarkerFaceColor', 'k', 'MarkerSize', 8, 'DisplayName', 'S18 reference case');
hold(ax, 'off'); grid(ax, 'on'); box(ax, 'on'); ylim(ax, yl);
xlabel(ax, '\Pi = T a^2 / (D_{web} + D_{gel})'); ylabel(ax, 'Straight-span offset \delta [\mum]');
title(ax, 'Tangent-point offset vs tension/stiffness');
legend(ax, 'Location', 'southwest', 'FontSize', 8);

% panel letters
axs = findobj(t, 'Type', 'axes');
axs = flipud(axs);
letters = 'abcde';
for i = 1:numel(axs)
    text(axs(i), -0.12, 1.06, ['(' letters(i) ')'], 'Units', 'normalized', ...
        'FontWeight', 'bold', 'FontSize', 12);
end

exportgraphics(f, fullfile(out, 'key_results_figure.png'), 'Resolution', 250);
close(f);
fprintf('Wrote %s\n', fullfile(out, 'key_results_figure.png'));
