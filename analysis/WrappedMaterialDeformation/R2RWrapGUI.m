classdef R2RWrapGUI < handle
    %R2RWRAPGUI Interactive front end for WrapDistortionAnalysis.
    %   app = R2RWrapGUI;   % opens with the manuscript parameter values

    properties
        Fig
        Info            % WrapParams.fieldInfo()
        MInfo           % WrapDistortionAnalysis.metricInfo()
        Edits = struct()
        WebBendCB
        SweepParamDD; SweepMin; SweepMax; SweepN; SweepLog
        SweepMetric1; SweepMetric2
        StatusLbl
        AxCross; AxDepth; AxHoop; AxStress; AxPrinted; AxKappa; AxThick; AxShear; AxSweep
        SummaryTA; SweepTbl
        Tabs; SweepTab
        Results
        SweepData
    end

    methods
        function app = R2RWrapGUI()
            app.Info = WrapParams.fieldInfo();
            app.MInfo = WrapDistortionAnalysis.metricInfo();
            app.build();
            app.loadParams(WrapParams.paperDefaults());
            app.runModel();
        end

        function build(app)
            app.Fig = uifigure('Name', 'R2R CAL - wrapped gel distortion vs ideal annulus', ...
                'Position', [60 50 1480 880]);
            g = uigridlayout(app.Fig, [1 2]);
            g.ColumnWidth = {400, '1x'};

            % ---------- left column
            left = uigridlayout(g, [4 1]);
            left.RowHeight = {'1x', 40, 250, 22};
            left.Padding = [0 0 0 0];

            pp = uipanel(left, 'Title', 'Parameters (manuscript values loaded at start)');
            n = numel(app.Info);
            pg = uigridlayout(pp, [n + 1, 3]);
            pg.ColumnWidth = {'1x', 95, 50};
            pg.RowHeight = repmat({22}, 1, n + 1);
            pg.RowSpacing = 4;
            pg.Scrollable = 'on';
            for k = 1:n
                f = app.Info(k);
                uilabel(pg, 'Text', f.label, 'Tooltip', f.tip);
                app.Edits.(f.name) = uieditfield(pg, 'numeric', 'ValueDisplayFormat', '%.5g', ...
                    'Tooltip', f.tip);
                uilabel(pg, 'Text', f.unit);
            end
            app.WebBendCB = uicheckbox(pg, 'Text', 'Include web-surface stretch from web bending');
            app.WebBendCB.Layout.Column = [1 3];

            bg = uigridlayout(left, [1 3]);
            bg.Padding = [0 0 0 0];
            uibutton(bg, 'Text', 'Run model', 'FontWeight', 'bold', ...
                'ButtonPushedFcn', @(~, ~) app.runModel());
            uibutton(bg, 'Text', 'Paper defaults', ...
                'ButtonPushedFcn', @(~, ~) app.resetDefaults());
            uibutton(bg, 'Text', 'Export...', ...
                'ButtonPushedFcn', @(~, ~) app.exportResults());

            sp = uipanel(left, 'Title', 'Parameter sweep');
            sg = uigridlayout(sp, [7 2]);
            sg.ColumnWidth = {110, '1x'};
            sg.RowHeight = repmat({22}, 1, 7);
            sg.RowSpacing = 6;
            uilabel(sg, 'Text', 'Parameter');
            labels = arrayfun(@(f) sprintf('%s [%s]', f.label, f.unit), app.Info, 'UniformOutput', false);
            app.SweepParamDD = uidropdown(sg, 'Items', labels, 'ItemsData', {app.Info.name}, ...
                'Value', 'R', 'ValueChangedFcn', @(~, ~) app.suggestRange());
            uilabel(sg, 'Text', 'Min / Max');
            mm = uigridlayout(sg, [1 2]); mm.Padding = [0 0 0 0];
            app.SweepMin = uieditfield(mm, 'numeric', 'ValueDisplayFormat', '%.4g');
            app.SweepMax = uieditfield(mm, 'numeric', 'ValueDisplayFormat', '%.4g');
            uilabel(sg, 'Text', 'Points / log');
            nl = uigridlayout(sg, [1 2]); nl.Padding = [0 0 0 0];
            app.SweepN = uieditfield(nl, 'numeric', 'Value', 15, 'Limits', [2 200], ...
                'RoundFractionalValues', 'on');
            app.SweepLog = uicheckbox(nl, 'Text', 'log spacing');
            mlabels = arrayfun(@(f) sprintf('%s [%s]', f.label, f.unit), app.MInfo, 'UniformOutput', false).';
            uilabel(sg, 'Text', 'Metric (left)');
            app.SweepMetric1 = uidropdown(sg, 'Items', mlabels, 'ItemsData', {app.MInfo.name}, ...
                'Value', 'thicknessRatio', 'ValueChangedFcn', @(~, ~) app.plotSweep());
            uilabel(sg, 'Text', 'Metric (right)');
            app.SweepMetric2 = uidropdown(sg, 'Items', [{'(none)'}, mlabels], ...
                'ItemsData', [{''}, {app.MInfo.name}], 'Value', 'liftoffAngle', ...
                'ValueChangedFcn', @(~, ~) app.plotSweep());
            b = uibutton(sg, 'Text', 'Run sweep', 'FontWeight', 'bold', ...
                'ButtonPushedFcn', @(~, ~) app.runSweep());
            b.Layout.Column = [1 2];
            app.StatusLbl = uilabel(sg, 'Text', '', 'FontAngle', 'italic');
            app.StatusLbl.Layout.Column = [1 2];

            uilabel(left, 'Text', 'Hover over a parameter for its source/notes.', 'FontAngle', 'italic', ...
                'FontColor', [0.4 0.4 0.4]);

            % ---------- right column
            app.Tabs = uitabgroup(g);
            t1 = uitab(app.Tabs, 'Title', 'Cross-section');
            tl = tiledlayout(t1, 1, 1, 'Padding', 'compact');
            app.AxCross = nexttile(tl);

            t2 = uitab(app.Tabs, 'Title', 'Through-thickness');
            tl = tiledlayout(t2, 2, 2, 'Padding', 'compact', 'TileSpacing', 'compact');
            app.AxDepth = nexttile(tl); app.AxHoop = nexttile(tl);
            app.AxPrinted = nexttile(tl); app.AxStress = nexttile(tl);

            t3 = uitab(app.Tabs, 'Title', 'Tangent points & shear');
            tl = tiledlayout(t3, 3, 1, 'Padding', 'compact', 'TileSpacing', 'compact');
            app.AxKappa = nexttile(tl); app.AxThick = nexttile(tl); app.AxShear = nexttile(tl);

            app.SweepTab = uitab(app.Tabs, 'Title', 'Sweep');
            sgl = uigridlayout(app.SweepTab, [2 1]);
            sgl.RowHeight = {'2x', '1x'};
            pnl = uipanel(sgl, 'BorderType', 'none');
            tl = tiledlayout(pnl, 1, 1, 'Padding', 'compact');
            app.AxSweep = nexttile(tl);
            app.SweepTbl = uitable(sgl);

            t5 = uitab(app.Tabs, 'Title', 'Summary');
            gl = uigridlayout(t5, [1 1]);
            app.SummaryTA = uitextarea(gl, 'FontName', 'Consolas', 'FontSize', 12, 'Editable', 'off');

            t6 = uitab(app.Tabs, 'Title', 'Model notes');
            gl = uigridlayout(t6, [1 1]);
            uitextarea(gl, 'Value', R2RWrapGUI.notes(), 'Editable', 'off', 'FontSize', 12);
        end

        function loadParams(app, p)
            for k = 1:numel(app.Info)
                f = app.Info(k);
                app.Edits.(f.name).Value = p.(f.name)/f.scale;
            end
            app.WebBendCB.Value = p.webBendingStretch;
            app.suggestRange();
        end

        function p = readParams(app)
            p = WrapParams();
            for k = 1:numel(app.Info)
                f = app.Info(k);
                p.(f.name) = app.Edits.(f.name).Value*f.scale;
            end
            p.webBendingStretch = app.WebBendCB.Value;
        end

        function resetDefaults(app)
            app.loadParams(WrapParams.paperDefaults());
            app.runModel();
        end

        function runModel(app)
            app.setStatus('Running...');
            try
                A = WrapDistortionAnalysis(app.readParams());
                app.Results = A.run();
                res = app.Results;
                WrapPlotter.crossSection(app.AxCross, res);
                WrapPlotter.depthMapping(app.AxDepth, res);
                WrapPlotter.hoopStretch(app.AxHoop, res);
                WrapPlotter.stresses(app.AxStress, res);
                WrapPlotter.printedMapping(app.AxPrinted, res);
                WrapPlotter.curvature(app.AxKappa, res);
                WrapPlotter.thicknessAlongS(app.AxThick, res);
                WrapPlotter.shear(app.AxShear, res);
                app.SummaryTA.Value = splitlines(A.summaryText());
                app.setStatus(sprintf('t/H = %.3f, lift-off %.1f deg, peak shear %.0f Pa', ...
                    res.metrics.thicknessRatio, res.metrics.liftoffAngle*180/pi, res.metrics.peakShear));
            catch err
                app.setStatus('Error - see dialog');
                uialert(app.Fig, err.message, 'Model error');
            end
        end

        function suggestRange(app)
            name = app.SweepParamDD.Value;
            k = strcmp({app.Info.name}, name);
            v = app.Edits.(name).Value;
            switch name
                case 'nu',        lo = 0.30; hi = 0.4999; lg = false;
                case 'wrapAngle', lo = 90;   hi = 270;    lg = false;
                case {'E', 'T', 'Ew', 'tauYield'}, lo = v/30; hi = v*30; lg = true;
                case 'R',         lo = 2;    hi = 60;     lg = true;
                otherwise,        lo = v/5;  hi = v*5;    lg = true;
            end
            app.SweepMin.Value = lo; app.SweepMax.Value = hi; app.SweepLog.Value = lg;
            app.SweepMin.Tooltip = app.Info(k).unit;
        end

        function runSweep(app)
            name = app.SweepParamDD.Value;
            f = app.Info(strcmp({app.Info.name}, name));
            n = app.SweepN.Value;
            if app.SweepLog.Value
                vd = logspace(log10(app.SweepMin.Value), log10(app.SweepMax.Value), n);
            else
                vd = linspace(app.SweepMin.Value, app.SweepMax.Value, n);
            end
            p = app.readParams();
            d = uiprogressdlg(app.Fig, 'Title', 'Sweep', 'Message', 'Running...', 'Cancelable', 'on');
            rows = cell(n, 1);
            for k = 1:n
                if d.CancelRequested, break; end
                d.Value = (k - 1)/n;
                d.Message = sprintf('%s = %.4g %s', f.label, vd(k), f.unit);
                pk = p; pk.(name) = vd(k)*f.scale;
                try
                    r = WrapDistortionAnalysis(pk).run();
                    rows{k} = r.metrics;
                catch
                    rows{k} = [];
                end
            end
            close(d);
            ok = ~cellfun(@isempty, rows);
            tbl = struct2table([rows{ok}]);
            tbl = addvars(tbl, vd(ok).', 'Before', 1, 'NewVariableNames', sprintf('%s_%s', name, regexprep(f.unit, '\W', '')));
            app.SweepData = struct('name', name, 'info', f, 'x', vd(ok), 'table', tbl);
            app.plotSweep();
            app.Tabs.SelectedTab = app.SweepTab;
        end

        function plotSweep(app)
            if isempty(app.SweepData), return; end
            S = app.SweepData; T = S.table;
            m1 = app.MInfo(strcmp({app.MInfo.name}, app.SweepMetric1.Value));
            y1 = T.(m1.name)/m1.scale;
            lab1 = sprintf('%s [%s]', m1.label, m1.unit);
            y2 = []; lab2 = '';
            if ~isempty(app.SweepMetric2.Value)
                m2 = app.MInfo(strcmp({app.MInfo.name}, app.SweepMetric2.Value));
                y2 = T.(m2.name)/m2.scale;
                lab2 = sprintf('%s [%s]', m2.label, m2.unit);
            end
            WrapPlotter.sweep(app.AxSweep, S.x, sprintf('%s [%s]', S.info.label, S.info.unit), y1, lab1, y2, lab2);
            if app.SweepLog.Value, app.AxSweep.XScale = 'log'; else, app.AxSweep.XScale = 'linear'; end
            % display table in display units
            D = table(S.x(:), 'VariableNames', {sprintf('%s [%s]', S.info.name, S.info.unit)});
            for k = 1:numel(app.MInfo)
                mk = app.MInfo(k);
                D.(sprintf('%s [%s]', mk.name, mk.unit)) = T.(mk.name)/mk.scale;
            end
            app.SweepTbl.Data = D;
            app.SweepTbl.ColumnName = D.Properties.VariableNames;
        end

        function exportResults(app)
            folder = uigetdir(pwd, 'Choose export folder');
            if isequal(folder, 0), return; end
            res = app.Results; sweepData = app.SweepData;
            save(fullfile(folder, 'wrap_results.mat'), 'res', 'sweepData');
            fid = fopen(fullfile(folder, 'wrap_summary.txt'), 'w');
            A = WrapDistortionAnalysis(res.params); A.Results = res;
            fprintf(fid, '%s\n', A.summaryText()); fclose(fid);
            f = figure('Visible', 'off', 'Position', [0 0 1600 850]);
            WrapPlotter.dashboard(f, res);
            exportgraphics(f, fullfile(folder, 'wrap_dashboard.png'), 'Resolution', 200);
            close(f);
            if ~isempty(app.SweepData)
                writetable(app.SweepData.table, fullfile(folder, sprintf('sweep_%s.csv', app.SweepData.name)));
                exportgraphics(app.AxSweep, fullfile(folder, sprintf('sweep_%s.png', app.SweepData.name)), 'Resolution', 200);
            end
            app.setStatus(['Exported to ' folder]);
        end

        function setStatus(app, s)
            app.StatusLbl.Text = s; drawnow limitrate;
        end
    end

    methods (Static)
        function s = notes()
            s = {
            'MODEL SUMMARY'
            ''
            '1. Fully wrapped region (WrappedLayerSolver). The gel is bonded without slip to a much stiffer PET web. Interface stretch lambda0 = 1 + h_w*kappa/2 accounts for bending of the web when enabled. Hoop stretch is lambda0*r/a. Radial equilibrium is integrated through the thickness, with zero radial traction at the outer surface enforced by shooting. In incompressible plane strain, t = sqrt(a^2 + 2aH/lambda0) - a (SI S18).'
            ''
            '2. Finite strip width. Plane strain (l_y = 1) applies at the strip centre; plane stress (s_yy = 0) bounds the behaviour at the free lateral edges, which relaxes within ~H of each edge.'
            ''
            '3. Tangent points (WrapTransition). The web + gel is a rod with nonlinear M(kappa) = M_gel + D_web kappa. In the free span the elastica first integral C(kappa) = kappa M - int M dkappa = T (1 - cos phi) gives the lift-off angle phi_c ahead of the geometric tangent point, the transition shape and the outward offset of the straight span. Ideal model: phi_c = 0.'
            ''
            '   Fully wrapped thickness is independent of E and T for prescribed curvature, interface stretch and Poisson''s ratio. Lift-off and span offset depend on the nonlinear composite moment, tension and radius. Internal gel stresses scale with E at fixed geometry and Poisson''s ratio.'
            ''
            '   Layer smoothing: at lift-off the web curvature is continuous but its gradient jumps (thin-beam point reaction). A thick elastic layer cannot follow this abruptly, so the local layer solution (thickness, depth positions, hoop force, moment) is convolved along s with the elastic-layer transfer kernel K_Z(s) = sech(pi s / 2Z)/(2Z) (bottom displacement prescribed, top traction free, scalar/anti-plane analogue), with Z the depth of the layer considered. This removes the unphysical kink in the outer surface.'
            ''
            '4. Gel-web shear. Gel-layer equilibrium gives tau = -(dN/ds + kappa dM_gel/ds) using the layer-smoothed N and M_gel: zero in the uniform wrap, concentrated near the tangent points where the gel hoop force N is picked up from / returned to the web. For an abrupt transition the smoothing gives tau_max ~ N/(2H); N/H is shown as a bound.'
            ''
            '5. Material mapping. A target at ideal radial depth Zt maps to flat material depth Z where rho(Z) = Zt. Beyond the wrapped gel thickness the ideal target lies outside the gel. This is a geometric estimate of coordinate mismatch, independent of other mechanisms that affect printed thickness.'
            ''
            '6. The S18 case uses E = 3 kPa, estimated from G'' of the 7 wt% EC gel. The nominal simple-shear yield threshold is 0.8 kPa (ref. 29). The internal Tresca stress and tangent-region interfacial shear are separate predictions. Gravity sag and tension remaining on the roller (T - N) are additional diagnostics.'
            ''
            'IDEAL MODEL (manuscript): uniform annulus of thickness H (= flat thickness) on radius a, joined to straight spans at the tangent points; tangential mapping via the mid-plane (SI S18).'
            ''
            'NOT INCLUDED: viscoelastic/plastic flow of the gel, poroelastic drainage (approximately undrained response assumed during the ~30 s wrap time), web anticlastic curvature, slip at the interface, roller recess geometry, thermal effects.'
            };
        end
    end
end
