classdef WrapPlotter
    %WRAPPLOTTER Plotting helpers shared by the GUI and the scripts.

    properties (Constant)
        cReal  = [0.00 0.45 0.74]
        cEdge  = [0.85 0.33 0.10]
        cIdeal = [0.25 0.25 0.25]
        cAlt   = [0.47 0.67 0.19]
    end

    methods (Static)
        function crossSection(ax, res)
            cla(ax); hold(ax, 'on');
            p = res.params; tr = res.transition; a = p.a; H = p.H;
            th = linspace(0, 2*pi, 200);
            fill(ax, p.R*cos(th)*1e3, p.R*sin(th)*1e3, [0.85 0.85 0.85], 'EdgeColor', 'none', 'HandleVisibility', 'off');
            Lspan = 1.0*(a + H);
            % ideal
            thE = -pi/2 + p.wrapAngle/2;
            [xi, yi] = WrapPlotter.idealCurve(a, thE, Lspan);
            [xo, yo] = WrapPlotter.idealCurve(a + H, thE, Lspan);
            plot(ax, [-fliplr(xi) xi]*1e3, [fliplr(yi) yi]*1e3, '--', 'Color', WrapPlotter.cIdeal, 'DisplayName', 'Ideal interface');
            plot(ax, [-fliplr(xo) xo]*1e3, [fliplr(yo) yo]*1e3, '--', 'Color', WrapPlotter.cIdeal, 'LineWidth', 1.2, 'DisplayName', 'Ideal outer surface');
            for f = tr.depthFrac
                [xd, yd] = WrapPlotter.idealCurve(a + f*H, thE, Lspan);
                plot(ax, [-fliplr(xd) xd]*1e3, [fliplr(yd) yd]*1e3, ':', 'Color', WrapPlotter.cIdeal, 'HandleVisibility', 'off');
            end
            if tr.contact
                pr = tr.prof;
                keep = hypot(pr.xi, pr.yi) < 2.2*(a + H) & pr.yi < Lspan;
                mir = @(v) [-fliplr(v(keep)) v(keep)];
                plot(ax, mir(pr.xi)*1e3, [fliplr(pr.yi(keep)) pr.yi(keep)]*1e3, '-', 'Color', WrapPlotter.cAlt, 'LineWidth', 1.2, 'DisplayName', 'Actual interface (web)');
                plot(ax, mir(pr.xo)*1e3, [fliplr(pr.yo(keep)) pr.yo(keep)]*1e3, '-', 'Color', WrapPlotter.cReal, 'LineWidth', 1.8, 'DisplayName', 'Actual outer surface (centre)');
                for j = 1:size(pr.xd, 1)
                    plot(ax, mir(pr.xd(j, :))*1e3, [fliplr(pr.yd(j, keep)) pr.yd(j, keep)]*1e3, '-', 'Color', [WrapPlotter.cReal 0.45], 'HandleVisibility', 'off');
                end
                % free-edge bound in the wrapped region
                the = linspace(-pi/2 - (pi/2 + pr.thL), pr.thL, 200);
                plot(ax, (a + res.edge.t)*cos(the)*1e3, (a + res.edge.t)*sin(the)*1e3, '-.', 'Color', WrapPlotter.cEdge, 'DisplayName', 'Outer surface, free-edge bound');
                plot(ax, a*cos(pr.thL)*[1 -1]*1e3, a*sin(pr.thL)*[1 1]*1e3, 'kv', 'MarkerFaceColor', 'k', 'MarkerSize', 5, 'DisplayName', 'Lift-off points');
            end
            axis(ax, 'equal'); grid(ax, 'on'); box(ax, 'on');
            lim = 1.35*(a + H)*1e3;
            xlim(ax, [-lim lim]); ylim(ax, [-1.15*(a + H) Lspan]*1e3);
            xlabel(ax, 'x [mm]'); ylabel(ax, 'y [mm]');
            m = res.metrics;
            title(ax, sprintf('t_{wrap}/H = %.3f (centre), %.3f (edge bound);  lift-off %.1f\\circ', ...
                m.thicknessRatio, m.thicknessRatioEdge, m.liftoffAngle*180/pi));
            legend(ax, 'Location', 'northoutside', 'NumColumns', 2, 'FontSize', 8);
            hold(ax, 'off');
        end

        function depthMapping(ax, res)
            cla(ax); hold(ax, 'on');
            Z = res.center.Z;
            plot(ax, Z*1e3, (res.center.rho - Z)*1e6, '-', 'Color', WrapPlotter.cReal, 'LineWidth', 1.6, 'DisplayName', 'Strip centre (plane strain)');
            plot(ax, res.edge.Z*1e3, (res.edge.rho - res.edge.Z)*1e6, '-.', 'Color', WrapPlotter.cEdge, 'LineWidth', 1.4, 'DisplayName', 'Free-edge bound (plane stress)');
            yline(ax, 0, '--', 'Color', WrapPlotter.cIdeal, 'DisplayName', 'Ideal annulus');
            grid(ax, 'on'); box(ax, 'on');
            xlabel(ax, 'Depth in flat film Z [mm] (0 = web)');
            ylabel(ax, 'r - (a + Z) [\mum]');
            title(ax, 'Radial position error of material layers');
            legend(ax, 'Location', 'southwest');
            hold(ax, 'off');
        end

        function printedMapping(ax, res)
            %Target depth (placed by the ideal model at r = a + Zt) vs the flat
            %material depth that records it once the gel relaxes to flat.
            cla(ax); hold(ax, 'on');
            H = res.params.H; t = res.center.t;
            patch(ax, [t H H t]*1e3, [0 0 H H]*1e3, [0.9 0.3 0.2], 'FaceAlpha', 0.12, ...
                'EdgeColor', 'none', 'DisplayName', 'Target outside gel (not printed)');
            plot(ax, res.center.rho*1e3, res.center.Z*1e3, '-', 'Color', WrapPlotter.cReal, 'LineWidth', 1.6, 'DisplayName', 'Strip centre');
            plot(ax, res.edge.rho*1e3, res.edge.Z*1e3, '-.', 'Color', WrapPlotter.cEdge, 'DisplayName', 'Free-edge bound');
            plot(ax, [0 H]*1e3, [0 H]*1e3, '--', 'Color', WrapPlotter.cIdeal, 'DisplayName', 'Ideal');
            grid(ax, 'on'); box(ax, 'on'); axis(ax, [0 H 0 H]*1e3);
            xlabel(ax, 'Target depth Z_t in optical model [mm]');
            ylabel(ax, 'Recorded depth in flat gel Z [mm]');
            title(ax, 'Where the target is recorded in the flat gel');
            legend(ax, 'Location', 'northwest', 'FontSize', 8);
            hold(ax, 'off');
        end

        function hoopStretch(ax, res)
            cla(ax); hold(ax, 'on');
            Z = res.center.Z; id = res.ideal;
            plot(ax, Z*1e3, res.center.lt, '-', 'Color', WrapPlotter.cReal, 'LineWidth', 1.6, 'DisplayName', 'Actual (bonded to web)');
            plot(ax, res.edge.Z*1e3, res.edge.lt, '-.', 'Color', WrapPlotter.cEdge, 'DisplayName', 'Free-edge bound');
            plot(ax, Z*1e3, id.hoopStretchMidplane(Z), '--', 'Color', WrapPlotter.cIdeal, 'DisplayName', 'Ideal, mid-plane unstretched (SI S18)');
            plot(ax, Z*1e3, id.hoopStretchInner(Z), ':', 'Color', WrapPlotter.cIdeal, 'LineWidth', 1.2, 'DisplayName', 'Ideal, inner surface unstretched');
            grid(ax, 'on'); box(ax, 'on');
            xlabel(ax, 'Depth in flat film Z [mm]'); ylabel(ax, '\lambda_\theta');
            title(ax, 'Circumferential stretch of material layers');
            legend(ax, 'Location', 'northwest', 'FontSize', 8);
            hold(ax, 'off');
        end

        function stresses(ax, res)
            cla(ax); hold(ax, 'on');
            c = res.center; Z = c.Z*1e3;
            plot(ax, Z, c.stt/1e3, '-', 'LineWidth', 1.4, 'DisplayName', '\sigma_{\theta\theta}');
            plot(ax, Z, c.srr/1e3, '-', 'LineWidth', 1.4, 'DisplayName', '\sigma_{rr}');
            plot(ax, Z, c.syy/1e3, '-', 'LineWidth', 1.4, 'DisplayName', '\sigma_{yy} (width)');
            plot(ax, Z, c.tresca/1e3, 'k-', 'LineWidth', 1.8, 'DisplayName', '\tau_{max}');
            yline(ax, res.params.tauYield/1e3, 'r--', 'DisplayName', 'Yield stress \tau_y');
            grid(ax, 'on'); box(ax, 'on');
            xlabel(ax, 'Depth in flat film Z [mm]'); ylabel(ax, 'Cauchy stress [kPa]');
            title(ax, 'Stresses in the fully wrapped gel (strip centre)');
            legend(ax, 'Location', 'best', 'FontSize', 8);
            hold(ax, 'off');
        end

        function curvature(ax, res)
            cla(ax);
            tr = res.transition;
            if ~tr.contact, WrapPlotter.noContact(ax); return; end
            pr = tr.prof; sel = WrapPlotter.window(pr, res);
            plot(ax, pr.s(sel)*1e3, pr.kappa(sel)/pr.kappa(1), '-', 'Color', WrapPlotter.cReal, 'LineWidth', 1.6); hold(ax, 'on');
            sIdeal = tr.a*tr.phiC;   % ideal tangent point lies a*phi_c downstream of lift-off
            plot(ax, [min(pr.s(sel)) sIdeal sIdeal max(pr.s(sel))]*1e3, [1 1 0 0], '--', 'Color', WrapPlotter.cIdeal);
            xline(ax, 0, ':', 'lift-off');
            grid(ax, 'on'); box(ax, 'on'); hold(ax, 'off');
            xlabel(ax, 's from lift-off point [mm]'); ylabel(ax, '\kappa a');
            legend(ax, {'Actual', 'Ideal (tangent point)'}, 'Location', 'northeast');
            title(ax, sprintf('Curvature: lift-off %.1f\\circ early, offset %.0f \\mum', tr.phiC*180/pi, tr.offset*1e6));
        end

        function thicknessAlongS(ax, res)
            cla(ax);
            tr = res.transition;
            if ~tr.contact, WrapPlotter.noContact(ax); return; end
            pr = tr.prof; sel = WrapPlotter.window(pr, res);
            yyaxis(ax, 'left');
            plot(ax, pr.s(sel)*1e3, pr.t(sel)/res.params.H, '-', 'LineWidth', 1.6);
            ylabel(ax, 't / H');
            yyaxis(ax, 'right');
            plot(ax, pr.s(sel)*1e3, pr.devOuter(sel)*1e6, '-', 'LineWidth', 1.2); hold(ax, 'on');
            plot(ax, pr.s(sel)*1e3, pr.devInterface(sel)*1e6, ':', 'LineWidth', 1.2); hold(ax, 'off');
            ylabel(ax, 'Deviation from ideal [\mum]');
            grid(ax, 'on'); box(ax, 'on');
            xlabel(ax, 's from lift-off point [mm]');
            legend(ax, {'Thickness ratio', 'Outer surface', 'Interface'}, 'Location', 'best', 'FontSize', 8);
            title(ax, 'Thickness & deviation (exit; entry mirrored)');
        end

        function shear(ax, res)
            cla(ax);
            tr = res.transition;
            if ~tr.contact, WrapPlotter.noContact(ax); return; end
            pr = tr.prof; sel = WrapPlotter.window(pr, res);
            plot(ax, pr.s(sel)*1e3, pr.tauQS(sel), ':', 'Color', [WrapPlotter.cReal 0.6], 'LineWidth', 1.0); hold(ax, 'on');
            plot(ax, pr.s(sel)*1e3, pr.tau(sel), '-', 'Color', WrapPlotter.cReal, 'LineWidth', 1.6);
            yline(ax, res.metrics.shearLagShear, '--', 'N/H bound', 'Color', WrapPlotter.cEdge);
            yline(ax, -res.metrics.shearLagShear, '--', 'Color', WrapPlotter.cEdge);
            legend(ax, {'Local (unsmoothed)', 'Layer-smoothed'}, 'Location', 'southeast', 'FontSize', 8);
            grid(ax, 'on'); box(ax, 'on'); hold(ax, 'off');
            xlabel(ax, 's from lift-off point [mm]'); ylabel(ax, '\tau_{gel-web} [Pa]');
            title(ax, sprintf('Gel-web shear: peak %.0f Pa (N/H = %.0f Pa)', ...
                res.metrics.peakShear, res.metrics.shearLagShear));
        end

        function sweep(ax, x, xlab, y1, lab1, y2, lab2)
            cla(ax); yyaxis(ax, 'left'); cla(ax);
            plot(ax, x, y1, 'o-', 'LineWidth', 1.4, 'MarkerSize', 4); ylabel(ax, lab1);
            yyaxis(ax, 'right'); cla(ax);
            if nargin > 5 && ~isempty(y2)
                plot(ax, x, y2, 's-', 'LineWidth', 1.2, 'MarkerSize', 4); ylabel(ax, lab2);
                ax.YAxis(2).Visible = 'on';
            else
                ax.YAxis(2).Visible = 'off';
            end
            yyaxis(ax, 'left');
            grid(ax, 'on'); box(ax, 'on'); xlabel(ax, xlab);
        end

        function dashboard(fig, res)
            t = tiledlayout(fig, 2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
            WrapPlotter.crossSection(nexttile(t, 1, [2 2]), res);
            WrapPlotter.depthMapping(nexttile(t, 3), res);
            WrapPlotter.printedMapping(nexttile(t, 4), res);
            WrapPlotter.stresses(nexttile(t, 7), res);
            WrapPlotter.shear(nexttile(t, 8), res);
        end
    end

    methods (Static, Access = private)
        function [x, y] = idealCurve(r, thE, L)
            th = linspace(-pi/2, thE, 200);
            x = r*cos(th); y = r*sin(th);
            psiE = thE + pi/2;
            x = [x, x(end) + L*cos(psiE)]; y = [y, y(end) + L*sin(psiE)];
        end

        function sel = window(pr, res)
            a = res.params.a;
            sel = pr.s > -0.6*a & pr.s < max(3*res.transition.Ltr, 2*res.params.H);
        end

        function noContact(ax)
            text(ax, 0.5, 0.5, 'No contact with roller for these parameters', ...
                'HorizontalAlignment', 'center', 'Units', 'normalized');
            axis(ax, 'off');
        end
    end
end
