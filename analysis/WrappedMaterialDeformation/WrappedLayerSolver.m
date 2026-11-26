classdef WrappedLayerSolver
    %WRAPPEDLAYERSOLVER Finite-strain bending of a gel layer bonded to a web.
    %   A gel layer of flat thickness H is bonded (no slip) on its inner face
    %   to a web whose surface follows a circle of curvature kappa with a
    %   prescribed surface stretch lambda0 (web is ~1e4x stiffer in-plane
    %   than the gel, so it fixes the interface length). The outer face is
    %   traction free. Away from the tangent points the deformation is
    %   axisymmetric (Rivlin-type bending):
    %       theta = lambda0*kappa*X,  r = a + rho(Z),  a = 1/kappa
    %       l_theta = lambda0 (1 + kappa rho),  l_r = d rho/dZ
    %   with radial equilibrium d s_rr/dZ = l_r (s_tt - s_rr) kappa/(1+kappa rho)
    %   solved by shooting on s_rr(0) so that s_rr(H) = 0. Written in terms of
    %   rho so that kappa -> 0 (flat) is regular. Vectorised over kappa.
    %
    %   mode 'planeStrain' : l_y = 1 (centre of a wide strip)
    %   mode 'planeStress' : s_yy = 0 (free lateral edges / narrow-strip bound)

    methods (Static)
        function sol = solve(gel, H, kappa, lambda0, mode, nZ)
            if nargin < 6, nZ = 120; end
            kappa = kappa(:).';
            lambda0 = lambda0(:).';
            if isscalar(lambda0), lambda0 = repmat(lambda0, size(kappa)); end
            mu = gel.mu;
            shoot = @(s0) WrappedLayerSolver.shoot(gel, H, kappa, lambda0, mode, nZ, s0);

            % secant iteration on the interface radial stress s_rr(0)
            sa = -mu*kappa*H - 1e-3*mu;
            sb = 1.05*sa - 0.02*mu;
            fa = shoot(sa); fb = shoot(sb);
            for it = 1:60
                dn = fb - fa;
                ok = abs(fb) > 1e-10*mu & abs(dn) > 1e-15*mu;
                if ~any(ok), break; end
                sn = sb;
                sn(ok) = sb(ok) - fb(ok).*(sb(ok) - sa(ok))./dn(ok);
                sa = sb; fa = fb;
                sb = sn; fb = shoot(sb);
            end
            [sH, P] = shoot(sb);

            sol = P;
            sol.kappa = kappa;
            sol.lambda0 = lambda0;
            sol.mode = mode;
            sol.H = H;
            sol.residual = sH;
            sol.t = P.rho(end, :);                         % wrapped thickness
            Z = P.Z;
            sol.N = trapz(Z, P.stt.*P.ly.*P.lr);           % hoop force / unit ref. width
            sol.M = trapz(Z, P.stt.*P.ly.*P.lr.*P.rho);    % moment about interface
            sol.W = trapz(Z, P.w);                         % strain energy / unit ref. area
            sol.tresca = (max(cat(3, P.srr, P.stt, P.syy), [], 3) - ...
                          min(cat(3, P.srr, P.stt, P.syy), [], 3))/2;
            sol.vonMises = sqrt(((P.srr - P.stt).^2 + (P.stt - P.syy).^2 + (P.syy - P.srr).^2)/2);
            sol.pInterface = -P.srr(1, :);                 % compressive interface pressure
        end

        function t = incompressiblePlaneStrainThickness(a, H, lambda0)
            %Closed form for nu = 0.5, plane strain: r dr = (a/lambda0) dZ
            if nargin < 3, lambda0 = 1; end
            t = sqrt(a.^2 + 2*a.*H./lambda0) - a;
        end

        function [sH, P] = shoot(gel, H, kappa, lam0, mode, nZ, s0)
            rec = nargout > 1;
            dZ = H/nZ;
            rho = zeros(size(kappa));
            s = s0;
            lr = []; ly = [];
            f = @(rho, s, lr, ly) WrappedLayerSolver.rhs(gel, kappa, lam0, mode, rho, s, lr, ly);
            if rec
                nK = numel(kappa);
                P.Z = linspace(0, H, nZ + 1).';
                z0 = zeros(nZ + 1, nK);
                P.rho = z0; P.lr = z0; P.lt = z0; P.ly = z0;
                P.srr = z0; P.stt = z0; P.syy = z0; P.w = z0;
                P = WrappedLayerSolver.record(P, 1, gel, kappa, lam0, mode, rho, s);
            end
            for k = 1:nZ
                [d1r, d1s, lr, ly] = f(rho, s, lr, ly);
                [d2r, d2s] = f(rho + dZ/2*d1r, s + dZ/2*d1s, lr, ly);
                [d3r, d3s] = f(rho + dZ/2*d2r, s + dZ/2*d2s, lr, ly);
                [d4r, d4s] = f(rho + dZ*d3r,   s + dZ*d3s,   lr, ly);
                rho = rho + dZ/6*(d1r + 2*d2r + 2*d3r + d4r);
                s   = s   + dZ/6*(d1s + 2*d2s + 2*d3s + d4s);
                if rec
                    P = WrappedLayerSolver.record(P, k + 1, gel, kappa, lam0, mode, rho, s);
                end
            end
            sH = s;
        end

        function [drho, ds, lr, ly] = rhs(gel, kappa, lam0, mode, rho, s, lr, ly)
            lt = lam0.*(1 + kappa.*rho);
            [lr, ly] = gel.radialStretch(s, lt, mode, lr, ly);
            [~, stt] = gel.stress(lr, lt, ly);
            drho = lr;
            ds = lr.*(stt - s).*kappa./(1 + kappa.*rho);
        end

        function P = record(P, k, gel, kappa, lam0, mode, rho, s)
            lt = lam0.*(1 + kappa.*rho);
            [lr, ly] = gel.radialStretch(s, lt, mode);
            [srr, stt, syy] = gel.stress(lr, lt, ly);
            P.rho(k, :) = rho; P.lr(k, :) = lr; P.lt(k, :) = lt; P.ly(k, :) = ly;
            P.srr(k, :) = srr; P.stt(k, :) = stt; P.syy(k, :) = syy;
            P.w(k, :) = gel.energy(lr, lt, ly);
        end
    end
end
