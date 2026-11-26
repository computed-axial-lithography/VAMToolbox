%MAKE_PUBLICATION_FIGURES A4-safe publication figures for the wrapped-gel model.
%   Uses the measured web condition: 10 N total force over 75 mm,
%   corresponding to T = 133.33 N/m. Exports vector PDF and 600 dpi PNG.

here = fileparts(mfilename('fullpath'));
addpath(here);
out = fullfile(here, 'output', 'publication');
if ~exist(out, 'dir'), mkdir(out); end

p = WrapParams.paperDefaults();
res = WrapDistortionAnalysis(p).run();

fontName = 'Arial';
fontSize = 8;
titleSize = 8.5;
panelSize = 10;
cBlue = WrapPlotter.cReal;
cOrange = WrapPlotter.cEdge;
cGray = WrapPlotter.cIdeal;

%% Figure 1: wrapped geometry and optical-coordinate consequences
f = newFigure(18, 21.5);
t = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'loose');

ax = nexttile(t); WrapPlotter.crossSection(ax, res);
title(ax, sprintf('Wrapped cross-section, T = %.1f N/m', p.T));
delete(ax.Legend);
text(ax, 0.5, 0.98, {'Dashed gray: ideal; green: web interface', ...
    'Blue: centre outer; orange: edge bound; triangles: lift-off'}, ...
    'Units', 'normalized', 'HorizontalAlignment', 'center', ...
    'VerticalAlignment', 'top', 'FontSize', fontSize, 'Color', [0.15 0.15 0.15]);
panelLabel(ax, 'a', panelSize);

ax = nexttile(t); WrapPlotter.depthMapping(ax, res);
title(ax, 'Radial position error');
panelLabel(ax, 'b', panelSize);

ax = nexttile(t); WrapPlotter.printedMapping(ax, res);
title(ax, 'Material-depth mapping after relaxation');
panelLabel(ax, 'c', panelSize);

ax = nexttile(t);
aH = logspace(log10(1), log10(100), 250);
tH = aH.*(sqrt(1 + 2./aH) - 1);
semilogx(ax, aH, 100*(1 - tH), '-', 'Color', cBlue, 'LineWidth', 1.5); hold(ax, 'on');
x0 = p.a/p.H; y0 = 100*(1 - res.metrics.thicknessRatio);
plot(ax, x0, y0, 'o', 'Color', cOrange, 'MarkerFaceColor', cOrange, 'MarkerSize', 5);
for e = [5 10]
    xa = WrapDistortionAnalysis.radiusForThinning(1, e/100);
    plot(ax, [xa xa], [0 e], ':', 'Color', cGray, 'LineWidth', 0.9);
    plot(ax, [1 xa], [e e], ':', 'Color', cGray, 'LineWidth', 0.9);
end
text(ax, x0*1.12, y0, sprintf('S18 with web stretch: %.1f%%', y0), 'FontSize', fontSize);
hold(ax, 'off'); grid(ax, 'on'); box(ax, 'on');
xlabel(ax, 'Interface radius / flat thickness, a/H');
ylabel(ax, 'Thickness reduction [%]');
title(ax, 'Incompressible reference (\lambda_0 = 1)');
panelLabel(ax, 'd', panelSize);

styleFigure(f, fontName, fontSize, titleSize);
exportPair(f, out, 'Fig1_wrapped_geometry_A4'); close(f);

%% Figure 2: tangent-region mechanics at the measured tension
f = newFigure(18, 14.5);
t = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'loose');
ax = nexttile(t); WrapPlotter.curvature(ax, res); title(ax, 'Curvature transition');
set(findall(ax, 'Type', 'ConstantLine'), 'Label', '');
text(ax, 0.51, 0.12, 'lift-off', 'Units', 'normalized', 'FontSize', fontSize, ...
    'HorizontalAlignment', 'left', 'Color', cGray);
panelLabel(ax, 'a', panelSize);

ax = nexttile(t);
tr = res.transition; pr = tr.prof;
sel = pr.s > -0.6*p.a & pr.s < max(3*tr.Ltr, 2*p.H);
plot(ax, pr.s(sel)*1e3, pr.t(sel)/p.H, '-', 'Color', cBlue, 'LineWidth', 1.5); hold(ax, 'on');
plot(ax, pr.s(sel)*1e3, pr.tLocal(sel)/p.H, ':', 'Color', cGray, 'LineWidth', 1.1);
yline(ax, res.metrics.thicknessRatio, '--', 'Color', cOrange, 'LineWidth', 0.9);
hold(ax, 'off'); grid(ax, 'on'); box(ax, 'on');
xlabel(ax, 's from lift-off point [mm]'); ylabel(ax, 'Thickness ratio, t/H');
legend(ax, {'Layer-smoothed', 'Local solution', 'Fully wrapped'}, 'Location', 'southeast');
title(ax, 'Thickness transition'); panelLabel(ax, 'b', panelSize);
ax = nexttile(t); WrapPlotter.shear(ax, res); title(ax, 'Interfacial shear transfer'); panelLabel(ax, 'c', panelSize);
ax = nexttile(t); WrapPlotter.stresses(ax, res); title(ax, 'Stress through the wrapped gel'); panelLabel(ax, 'd', panelSize);
styleFigure(f, fontName, fontSize, titleSize);
exportPair(f, out, 'Fig2_tangent_region_A4'); close(f);

%% Figure 3: web-tension sensitivity at the S18 reference modulus
Ts = logspace(log10(40), log10(2000), 34);
phi = nan(size(Ts)); delta = phi; Ltr = phi; tau = phi;
for k = 1:numel(Ts)
    pk = p; pk.T = Ts(k);
    rk = WrapDistortionAnalysis(pk).run();
    phi(k) = rk.metrics.liftoffAngle*180/pi;
    delta(k) = rk.metrics.spanOffset*1e6;
    Ltr(k) = rk.metrics.transitionLength*1e3;
    tau(k) = rk.metrics.peakShear/1e3;
end

f = newFigure(18, 14.5);
t = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'loose');
title(t, sprintf('S18 case: E = %.3g kPa, measured line tension = %.1f N/m', p.E/1e3, p.T), ...
    'FontName', fontName, 'FontSize', titleSize, 'FontWeight', 'bold');

ax = nexttile(t); semilogx(ax, Ts, phi, '-', 'Color', cBlue, 'LineWidth', 1.5);
markMeasured(ax, p.T, res.metrics.liftoffAngle*180/pi, cOrange);
ylabel(ax, 'Lift-off angle [deg]'); title(ax, 'Lift-off angle'); panelLabel(ax, 'a', panelSize);

ax = nexttile(t); loglog(ax, Ts, delta, '-', 'Color', cBlue, 'LineWidth', 1.5); hold(ax, 'on');
D0 = res.transition.D0;
loglog(ax, Ts, D0./(2*Ts*p.a)*1e6, '--', 'Color', cGray, 'LineWidth', 1.0);
markMeasured(ax, p.T, res.metrics.spanOffset*1e6, cOrange);
legend(ax, {'Nonlinear model', 'Small-angle estimate', 'Measured condition'}, 'Location', 'southwest');
ylabel(ax, 'Straight-span offset [um]'); title(ax, 'Straight-span offset'); panelLabel(ax, 'b', panelSize);

ax = nexttile(t); semilogx(ax, Ts, Ltr, '-', 'Color', cBlue, 'LineWidth', 1.5);
markMeasured(ax, p.T, res.metrics.transitionLength*1e3, cOrange);
ylabel(ax, 'Transition length [mm]'); title(ax, 'Curvature transition length'); panelLabel(ax, 'c', panelSize);

ax = nexttile(t); semilogx(ax, Ts, tau, '-', 'Color', cBlue, 'LineWidth', 1.5);
markMeasured(ax, p.T, res.metrics.peakShear/1e3, cOrange);
ylabel(ax, 'Peak gel-web shear [kPa]'); title(ax, 'Interfacial shear'); panelLabel(ax, 'd', panelSize);

for ax = findall(f, 'Type', 'axes').'
    grid(ax, 'on'); box(ax, 'on'); xlabel(ax, 'Web tension T [N/m]');
end
styleFigure(f, fontName, fontSize, titleSize);
exportPair(f, out, 'Fig3_web_tension_sensitivity_A4'); close(f);

fprintf('Publication figures written to %s\n', out);

function f = newFigure(wcm, hcm)
f = figure('Visible', 'off', 'Color', 'w', 'Units', 'centimeters', ...
    'Position', [2 2 wcm hcm], 'PaperUnits', 'centimeters', ...
    'PaperPosition', [0 0 wcm hcm], 'PaperSize', [wcm hcm]);
end

function styleFigure(f, fontName, fontSize, titleSize)
set(findall(f, '-property', 'FontName'), 'FontName', fontName);
set(findall(f, 'Type', 'axes'), 'FontSize', fontSize, 'LineWidth', 0.75);
set(findall(f, 'Type', 'legend'), 'FontSize', fontSize);
titles = findall(f, 'Type', 'text', 'Tag', '');
for k = 1:numel(titles)
    if strcmp(titles(k).FontWeight, 'bold')
        titles(k).FontSize = max(titles(k).FontSize, titleSize);
    end
end
end

function panelLabel(ax, letter, panelSize)
text(ax, 0, 1.12, ['(' letter ')'], 'Units', 'normalized', ...
    'FontWeight', 'bold', 'FontSize', panelSize, ...
    'HorizontalAlignment', 'left', 'VerticalAlignment', 'top');
end

function markMeasured(ax, x, y, color)
hold(ax, 'on');
xline(ax, x, ':', 'Color', color, 'LineWidth', 1.0, 'HandleVisibility', 'off');
plot(ax, x, y, 'o', 'Color', color, 'MarkerFaceColor', color, ...
    'MarkerSize', 5, 'DisplayName', 'Measured condition');
hold(ax, 'off');
end

function exportPair(f, out, stem)
exportgraphics(f, fullfile(out, [stem '.pdf']), 'ContentType', 'vector', ...
    'BackgroundColor', 'white');
exportgraphics(f, fullfile(out, [stem '.png']), 'Resolution', 600, ...
    'BackgroundColor', 'white');
end
