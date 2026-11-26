classdef WrapTransition
    %WRAPTRANSITION Web + gel composite near the roller tangent points.
    %   The web/gel composite is treated as an inextensible (at the interface)
    %   rod with nonlinear moment-curvature law M(kappa) = M_gel + D_web*kappa
    %   taken from the bonded-layer solution. In the free span the internal
    %   force equals the far-field tension T, so the elastica has the first
    %   integral
    %       C(kappa) = kappa*M - int_0^kappa M dk = T (1 - cos(phi))
    %   where phi is the remaining turning angle to the straight span.
    %   Curvature is continuous at lift-off (kappa = 1/a), giving the
    %   lift-off angle phi_c. The ideal model has phi_c = 0 (web leaves at
    %   the geometric tangent point). Gel thickness, hoop force and moment are
    %   taken locally from the bonded-layer solution at the local curvature
    %   (quasi-static, valid when the transition length >> H).
    %
    %   Interface shear on the gel (gel-layer equilibrium, reference line at
    %   the interface):  tau = -(dN/ds + kappa dM_gel/ds),  p = kappa N - dQ/ds

    properties (SetAccess = private)
        kappa; Mtot; Mgel; N; t; C; D0; T; a; H; wrapAngle
        contact = false
        phiC = NaN          % lift-off angle measured back from tangent point [rad]
        offset = NaN        % outward offset of the straight span from ideal [m]
        ell = NaN           % linear bending length sqrt(D0/T) [m]
        Ltr = NaN           % s at which kappa falls to kappa_w/e [m]
        energyCheck = NaN
        prof = struct()     % profile along the exit side (see build)
        depthFrac = [0.25 0.5 0.75]
    end

    methods
        function obj = WrapTransition(p, tab)
            obj.kappa = tab.kappa;
            obj.Mgel = tab.M;
            obj.Mtot = tab.M + p.Dweb*tab.kappa;
            obj.N = tab.N;
            obj.t = tab.t;
            obj.T = p.T; obj.a = p.a; obj.H = p.H; obj.wrapAngle = p.wrapAngle;
            obj.C = obj.kappa.*obj.Mtot - cumtrapz(obj.kappa, obj.Mtot);
            Wtot = tab.W + p.Dweb*tab.kappa.^2/2;
            obj.energyCheck = max(abs(cumtrapz(obj.kappa, obj.Mtot) - Wtot))/max(Wtot);
            obj.D0 = obj.Mtot(2)/obj.kappa(2);
            obj.ell = sqrt(obj.D0/obj.T);

            c = obj.C(end)/obj.T;
            if c < 2
                obj.phiC = acos(1 - c);
                obj.contact = 2*obj.phiC < obj.wrapAngle;
            end
            if obj.contact
                obj = obj.build(tab);
            end
        end

        function k = kappaOfPhi(obj, phi)
            q = sqrt(obj.T*(1 - cos(phi)));
            k = interp1(sqrt(obj.C), obj.kappa, q, 'pchip');
            k = min(max(k, 0), obj.kappa(end));
        end

        function obj = build(obj, tab)
            a = obj.a; H = obj.H; kw = obj.kappa(end); T = obj.T;
            % outward offset of the straight span (converges, see header)
            pg = obj.phiC*linspace(0, 1, 800).^2;
            kg = obj.kappaOfPhi(pg);
            ig = sin(pg)./kg; ig(1) = sqrt(obj.D0/T);
            obj.offset = a*(cos(obj.phiC) - 1) + trapz(pg, ig);

            % free-span profile on the exit side, phi from phi_c -> ~0
            phiMin = min(1e-3*kw*obj.ell, 1e-3*obj.phiC);
            phi = fliplr(logspace(log10(phiMin), log10(obj.phiC), 500));
            kf = obj.kappaOfPhi(phi);
            kf(1) = kw;
            s = cumtrapz(phi, -1./kf);
            Mp = gradient(obj.Mtot, obj.kappa);
            Np = gradient(obj.N, obj.kappa);
            Mgp = gradient(obj.Mgel, obj.kappa);
            dkds = -T*sin(phi)./interp1(obj.kappa, Mp, kf, 'pchip');
            tauF = -(interp1(obj.kappa, Np, kf, 'pchip').*dkds + ...
                     kf.*interp1(obj.kappa, Mgp, kf, 'pchip').*dkds);

            ie = find(kf <= kw*exp(-1), 1);
            if ~isempty(ie), obj.Ltr = s(ie); end

            % geometry (roller centre at origin, wrap symmetric about -y)
            thE = -pi/2 + obj.wrapAngle/2;      % ideal tangent point polar angle
            thL = thE - obj.phiC;               % actual lift-off polar angle
            psi = thL + pi/2 + (obj.phiC - phi);
            x = a*cos(thL) + cumtrapz(s, cos(psi));
            y = a*sin(thL) + cumtrapz(s, sin(psi));
            nx = sin(psi); ny = -cos(psi);

            % contact arc from symmetry plane to lift-off
            th = linspace(-pi/2, thL, 200);
            sArc = a*(th - thL);

            pr.s     = [sArc(1:end-1), s];
            pr.kappa = [kw*ones(1, numel(th) - 1), kf];
            pr.xi    = [a*cos(th(1:end-1)), x];
            pr.yi    = [a*sin(th(1:end-1)), y];
            nxa = [cos(th(1:end-1)), nx]; nya = [sin(th(1:end-1)), ny];

            % Local (curvature-slaved) layer fields have a slope discontinuity at
            % lift-off, where dkappa/ds jumps. A thick elastic layer spreads an
            % interface disturbance over ~ its depth Z before it reaches that
            % depth, so each field is convolved with the layer transfer kernel.
            loc = @(v) interp1(obj.kappa, v, pr.kappa, 'pchip');
            pr.tLocal = loc(obj.t);
            pr.t      = WrapTransition.layerSmooth(pr.s, pr.tLocal, H);
            pr.tauQS  = [zeros(1, numel(th) - 1), tauF];
            [pr.tau, pr.N] = WrapTransition.smoothedShear(pr.s, pr.kappa, ...
                loc(obj.N), loc(obj.Mgel), H);
            pr.xo    = pr.xi + pr.t.*nxa;
            pr.yo    = pr.yi + pr.t.*nya;
            % interior material depth lines (fractions of flat thickness)
            iZ = round(obj.depthFrac*(numel(tab.Z) - 1)) + 1;
            for j = 1:numel(iZ)
                rj = WrapTransition.layerSmooth(pr.s, loc(tab.rho(iZ(j), :)), obj.depthFrac(j)*H);
                pr.xd(j, :) = pr.xi + rj.*nxa;
                pr.yd(j, :) = pr.yi + rj.*nya;
            end
            pr.devInterface = WrapTransition.idealDistance(pr.xi, pr.yi, a, thE);
            pr.devOuter     = WrapTransition.idealDistance(pr.xo, pr.yo, a + H, thE);
            pr.thE = thE; pr.thL = thL;
            obj.prof = pr;
        end
    end

    methods (Static)
        function [vu, su] = layerSmooth(s, v, Z, su)
            %Convolve v(s) with K_Z(s) = sech(pi s/(2Z))/(2Z): the transfer
            %function 1/cosh(kZ) of a layer with prescribed displacement at the
            %interface and a traction-free surface (scalar/anti-plane analogue).
            %Ends are padded with their end values. If su is not given, the
            %result is interpolated back onto s.
            back = nargin < 4;
            if back
                su = linspace(s(1), s(end), max(400, ceil((s(end) - s(1))/(Z/40))));
            end
            ds = su(2) - su(1);
            vg = interp1(s, v, su, 'pchip');
            nP = ceil(8*Z/ds);
            xk = (-nP:nP)*ds;
            K = sech(pi*xk/(2*Z)); K = K/sum(K);
            vp = [vg(1)*ones(1, nP), vg, vg(end)*ones(1, nP)];
            vu = conv(vp, K, 'valid');
            if back, vu = interp1(su, vu, s, 'pchip'); end
        end

        function [tau, Ns] = smoothedShear(s, kappa, N, Mg, H)
            %Interface shear on the gel, tau = -(dN/ds + kappa dM/ds), from the
            %layer-smoothed hoop force and moment (load transfer over ~H).
            su = linspace(s(1), s(end), max(800, ceil((s(end) - s(1))/(H/80))));
            Nu = WrapTransition.layerSmooth(s, N, H, su);
            Mu = WrapTransition.layerSmooth(s, Mg, H, su);
            ku = interp1(s, kappa, su, 'pchip');
            tu = -(gradient(Nu, su) + ku.*gradient(Mu, su));
            tau = interp1(su, tu, s, 'pchip');
            Ns = interp1(su, Nu, s, 'pchip');
        end

        function d = idealDistance(x, y, rIdeal, thE)
            %Signed distance from the ideal curve (arc of radius rIdeal up to
            %polar angle thE, then tangent straight line); +ve = outward.
            psiE = thE + pi/2;
            onArc = x*cos(psiE) + y*sin(psiE) <= 0;
            d = x*cos(thE) + y*sin(thE) - rIdeal;
            d(onArc) = hypot(x(onArc), y(onArc)) - rIdeal;
        end
    end
end
