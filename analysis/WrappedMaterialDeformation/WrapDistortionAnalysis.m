classdef WrapDistortionAnalysis < handle
    %WRAPDISTORTIONANALYSIS Quantify departure of the wrapped gel from the
    %   ideal uniform-thickness annulus assumed in the R2R CAL optical model.
    %
    %   A = WrapDistortionAnalysis(WrapParams.paperDefaults());
    %   res = A.run();  disp(A.summaryText())
    %   tbl = WrapDistortionAnalysis.sweep(p, 'R', linspace(2e-3, 50e-3, 20));
    %
    %   Physics included
    %   - Finite-strain (compressible neo-Hookean) bending of the gel bonded to
    %     an inextensible web: wrapped thickness, depth-dependent radial
    %     position and hoop stretch, stresses (WrappedLayerSolver).
    %   - Finite gel width: plane-strain (strip centre) vs plane-stress
    %     (free-edge) bounds and the fraction of width near an edge.
    %   - Web + gel bending stiffness vs tension at the tangent points:
    %     lift-off angle, offset of the straight span, shape of the transition
    %     and gel-web interfacial shear (WrapTransition).
    %   - Stretch of the web top surface due to web bending (optional).
    %   - Gel yield check (ref. 29 yield stress) and gravity-sag check.

    properties
        Params WrapParams
        nK = 41      % curvature samples for the transition tables
        nZ = 120     % through-thickness RK4 steps
        Results
    end

    methods
        function obj = WrapDistortionAnalysis(p)
            if nargin < 1, p = WrapParams.paperDefaults(); end
            obj.Params = p;
        end

        function res = run(obj)
            p = obj.Params;
            gel = NeoHookeanGel(p.E, p.nu);
            kw = p.kappaW;
            kap = kw*linspace(0, 1, obj.nK);
            lam0 = ones(size(kap));
            if p.webBendingStretch, lam0 = 1 + kap*p.hw/2; end

            tab  = WrappedLayerSolver.solve(gel, p.H, kap, lam0, 'planeStrain', obj.nZ);
            edge = WrappedLayerSolver.solve(gel, p.H, kw, lam0(end), 'planeStress', obj.nZ);
            tr = WrapTransition(p, tab);
            ideal = IdealAnnulus(p);

            % fully wrapped (centre) solution = last column of the table
            c = struct('Z', tab.Z, 'rho', tab.rho(:, end), 'lr', tab.lr(:, end), ...
                'lt', tab.lt(:, end), 'ly', tab.ly(:, end), 'srr', tab.srr(:, end), ...
                'stt', tab.stt(:, end), 'syy', tab.syy(:, end), ...
                'tresca', tab.tresca(:, end), 't', tab.t(end), 'N', tab.N(end), ...
                'M', tab.M(end), 'p0', tab.pInterface(end));

            Z = tab.Z; H = p.H; a = p.a;
            m = struct();
            m.thicknessRatio     = c.t/H;
            m.thicknessRatioEdge = edge.t/H;
            m.edgeZoneFraction   = min(1, 2*H/p.bGel);
            m.thicknessRatioWidthAvg = (1 - m.edgeZoneFraction)*m.thicknessRatio + ...
                                        m.edgeZoneFraction*(m.thicknessRatio + m.thicknessRatioEdge)/2;
            m.thicknessChange    = c.t - H;
            m.maxDepthMapError   = max(abs(c.rho - Z));
            m.midDepthMapError   = interp1(Z, c.rho, H/2) - H/2;
            m.outerHoopStretch   = c.lt(end);
            m.tangentialMismatch = (a + H/2)/(p.R + p.hw/2) - 1;
            m.liftoffAngle       = tr.phiC;
            m.spanOffset         = tr.offset;
            if tr.contact
                m.maxOuterDeviation = max(abs(tr.prof.devOuter));
                m.peakShear         = max(abs(tr.prof.tau));
                m.peakShearQS       = max(abs(tr.prof.tauQS));
            else
                m.maxOuterDeviation = NaN; m.peakShear = NaN; m.peakShearQS = NaN;
            end
            m.tensionStiffnessRatio = p.T*a^2/tr.D0;
            m.webStiffnessShare  = p.Dweb/tr.D0;
            % dose recorded in the wrapped state is carried with the material as
            % it relaxes to flat: a target at depth Zt (placed at r = a + Zt)
            % is recorded at flat depth Z with rho(Z) = Zt
            m.unprintedTargetFraction  = max(0, 1 - c.t/H);
            m.printedDepthStretchOuter = 1/c.lr(end);
            m.transitionLength   = tr.Ltr;
            m.bendingLength      = tr.ell;
            m.gelHoopForce       = c.N;
            m.webTensionInWrap   = p.T - c.N;
            m.interfacePressure  = c.p0;
            m.shearLagShear      = c.N/H;
            m.maxTresca          = max(c.tresca);
            m.yieldRatio         = m.maxTresca/p.tauYield;
            m.yieldedFraction    = mean(c.tresca > p.tauYield);
            m.gravityNumber      = abs(p.rhoGel - p.rhoMedium)*9.81*H/gel.mu;

            w = strings(0);
            if ~tr.contact
                w(end+1) = "Web/gel does not achieve contact with the roller: bending stiffness too high for the tension (C(1/a)/T >= 2 or lift-off angles exceed the wrap).";
            end
            if m.yieldRatio > 1
                w(end+1) = sprintf("The predicted maximum elastic gel shear stress (%.2f kPa) exceeds the nominal yield threshold (%.2f kPa) over approximately %.0f%% of the thickness. The model reports elastic stresses and does not simulate post-yield behavior.", ...
                    m.maxTresca/1e3, p.tauYield/1e3, 100*m.yieldedFraction);
            end
            if tr.contact && tr.Ltr < 2*H
                w(end+1) = "Transition length < 2H: finite layer depth limits the local rod approximation near lift-off.";
            end
            if m.webTensionInWrap < 0
                w(end+1) = "Gel hoop force exceeds web tension: web goes into compression on the roller (wrinkling risk).";
            end
            if m.gravityNumber > 0.05
                w(end+1) = "Gravity-sag number > 0.05: self-weight deformation of the gel may be non-negligible.";
            end
            if tr.energyCheck > 3e-2
                w(end+1) = sprintf("Energy-consistency check %.1e (includes the small web-surface-stretch term): increase nK/nZ.", tr.energyCheck);
            end

            res = struct('params', p, 'tab', tab, 'center', c, 'edge', edge, ...
                'transition', tr, 'ideal', ideal, 'metrics', m, 'warnings', w, ...
                'gel', gel);
            obj.Results = res;
        end

        function txt = summaryText(obj)
            res = obj.Results; p = res.params; m = res.metrics;
            info = WrapDistortionAnalysis.metricInfo();
            L = strings(0);
            L(end+1) = "R2R CAL wrapped-gel distortion vs ideal annulus";
            L(end+1) = "================================================";
            L(end+1) = sprintf("Inputs: E = %.3g kPa, nu = %.4g, H = %.3g mm, h_w = %.3g um, E_w = %.3g GPa,", ...
                p.E/1e3, p.nu, p.H*1e3, p.hw*1e6, p.Ew/1e9);
            L(end+1) = sprintf("        R = %.3g mm (interface a = %.4g mm), T = %.1f N/m (total %.3g N over %.3g mm web),", ...
                p.R*1e3, p.a*1e3, p.T, p.T*p.bWeb, p.bWeb*1e3);
            L(end+1) = sprintf("        gel width = %.3g mm, wrap = %.0f deg, tau_y = %.3g kPa", ...
                p.bGel*1e3, p.wrapAngle*180/pi, p.tauYield/1e3);
            lambda0 = res.center.lt(1);
            L(end+1) = sprintf("        interface stretch lambda0 = %.5f, PET nu = %.3g, RK4 intervals = %d", ...
                lambda0, p.nuw, obj.nZ);
            L(end+1) = sprintf("        gel / medium densities (sag check) = %.4g / %.4g kg/m^3, curvature samples = %d", ...
                p.rhoGel, p.rhoMedium, obj.nK);
            L(end+1) = sprintf("Gel bending stiffness (linear) = %.3g N m, web = %.3g N m", res.transition.D0 - p.Dweb, p.Dweb);
            L(end+1) = "";
            L(end+1) = "Quantities reported in SI S18 (Table S7)";
            L(end+1) = sprintf("Wrapped thickness, strip center                  %.2f mm (%.1f%% change)", ...
                res.center.t*1e3, 100*(m.thicknessRatio - 1));
            L(end+1) = sprintf("Wrapped thickness, free-edge bound               %.2f mm (%.1f%% change)", ...
                res.edge.t*1e3, 100*(m.thicknessRatioEdge - 1));
            L(end+1) = sprintf("Radial position error, mid-plane / outer surface %+.2f / %+.2f mm", ...
                m.midDepthMapError*1e3, (res.center.t - p.H)*1e3);
            L(end+1) = sprintf("Outer-surface circumferential stretch ratio      %.2f", m.outerHoopStretch);
            L(end+1) = sprintf("Lift-off angle ahead of tangent point            %.1f deg", m.liftoffAngle*180/pi);
            L(end+1) = sprintf("Outward offset of straight span                  %.0f um", m.spanOffset*1e6);
            L(end+1) = sprintf("Peak gel-web interfacial shear (layer-smoothed)  %.2f kPa", m.peakShear/1e3);
            L(end+1) = sprintf("Maximum internal gel shear (Tresca)              %.2f kPa", m.maxTresca/1e3);
            L(end+1) = sprintf("Nominal target thickness outside wrapped gel     %.1f%%", 100*m.unprintedTargetFraction);
            L(end+1) = "";
            L(end+1) = "Additional model diagnostics";
            tableMetrics = {'thicknessRatio', 'thicknessRatioEdge', 'thicknessChange', ...
                'maxDepthMapError', 'midDepthMapError', 'outerHoopStretch', 'liftoffAngle', ...
                'spanOffset', 'peakShear', 'maxTresca', 'unprintedTargetFraction'};
            for k = 1:numel(info)
                if ismember(info(k).name, tableMetrics), continue; end
                v = m.(info(k).name)/info(k).scale;
                L(end+1) = sprintf("%-52s %12.4g %s", info(k).label, v, info(k).unit); %#ok<AGROW>
            end
            L(end+1) = "";
            L(end+1) = sprintf("Ideal annulus outer radius %.4g mm; actual (centre) %.4g mm; free-edge bound %.4g mm", ...
                (p.a + p.H)*1e3, (p.a + res.center.t)*1e3, (p.a + res.edge.t)*1e3);
            L(end+1) = sprintf("S18 closed form (nu=0.5, plane strain): t = sqrt(a^2+2aH/lambda0)-a = %.4g mm", ...
                WrappedLayerSolver.incompressiblePlaneStrainThickness(p.a, p.H, lambda0)*1e3);
            [a5, a10] = deal(WrapDistortionAnalysis.radiusForThinning(p.H, 0.05), WrapDistortionAnalysis.radiusForThinning(p.H, 0.10));
            L(end+1) = sprintf("Reference interface radii for 5%% / 10%% thinning (lambda0=1): %.3g / %.3g mm", a5*1e3, a10*1e3);
            if ~isempty(res.warnings)
                L(end+1) = "";
                L(end+1) = "Warnings:";
                for k = 1:numel(res.warnings), L(end+1) = " - " + res.warnings(k); end %#ok<AGROW>
            end
            txt = strjoin(L, newline);
        end
    end

    methods (Static)
        function info = metricInfo()
            c = {
                'thicknessRatio',        'Wrapped/flat thickness, strip centre',           '-',    1
                'thicknessRatioEdge',    'Wrapped/flat thickness, free-edge bound',        '-',    1
                'thicknessRatioWidthAvg','Wrapped/flat thickness, width-avg estimate',     '-',    1
                'thicknessChange',       'Thickness change, strip centre',                 'um',   1e-6
                'maxDepthMapError',      'Max radial position error vs r = a + Z',         'um',   1e-6
                'midDepthMapError',      'Radial error of flat mid-plane',                 'um',   1e-6
                'outerHoopStretch',      'Hoop stretch at outer surface',                  '-',    1
                'tangentialMismatch',    'Angular-rate error of mid-plane convention',     '%',    0.01
                'liftoffAngle',          'Lift-off angle ahead of tangent point',          'deg',  pi/180
                'spanOffset',            'Outward offset of straight span',                'um',   1e-6
                'maxOuterDeviation',     'Max |outer-surface deviation| (wrap+tangent)',   'um',   1e-6
                'transitionLength',      'Curvature transition length (1/e)',              'mm',   1e-3
                'bendingLength',         'Linear bending length sqrt(D/T)',                'mm',   1e-3
                'gelHoopForce',          'Gel hoop force in wrap',                         'N/m',  1
                'webTensionInWrap',      'Web tension on roller',                          'N/m',  1
                'interfacePressure',     'Gel-web normal pressure in wrap',                'Pa',   1
                'tensionStiffnessRatio', 'Tension/bending ratio T a^2/(D_web + D_gel)',   '-',    1
                'webStiffnessShare',     'Web share of composite bending stiffness',       '-',    1
                'peakShear',             'Peak gel-web shear stress (layer-smoothed)',     'Pa',   1
                'peakShearQS',           'Peak gel-web shear, local (unsmoothed)',         'Pa',   1
                'shearLagShear',         'Gel-web shear, abrupt-transfer bound N/H',       'Pa',   1
                'unprintedTargetFraction','Target thickness fraction outside the gel',     '-',    1
                'printedDepthStretchOuter','Printed depth stretch dZ/dZt at outer surface', '-',    1
                'maxTresca',             'Max shear stress in gel',                        'Pa',   1
                'yieldRatio',            'Max gel shear / yield stress',                   '-',    1
                'yieldedFraction',       'Sampled thickness fraction above yield threshold','-',   1
                'edgeZoneFraction',      'Fraction of strip width within H of an edge',    '-',    1
                'gravityNumber',         'Gravity sag number (drho g H / mu)',             '-',    1
                };
            info = cell2struct(c, {'name','label','unit','scale'}, 2);
        end

        function a = radiusForThinning(H, e)
            %Interface radius for fractional thinning e (plane strain, nu = 0.5, lambda0 = 1).
            q = 1 - e;
            a = H*q^2/(2*(1 - q));
        end

        function tbl = sweep(p, name, values, varargin)
            %SWEEP Run the model over values (SI units) of one WrapParams field.
            n = numel(values);
            rows = cell(n, 1);
            for k = 1:n
                pk = p; pk.(name) = values(k);
                A = WrapDistortionAnalysis(pk);
                if ~isempty(varargin), A.nK = varargin{1}; end
                r = A.run();
                rows{k} = r.metrics;
            end
            tbl = struct2table([rows{:}]);
            tbl = addvars(tbl, values(:), 'Before', 1, 'NewVariableNames', name);
        end
    end
end
