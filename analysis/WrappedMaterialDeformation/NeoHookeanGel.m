classdef NeoHookeanGel
    %NEOHOOKEANGEL Compressible neo-Hookean solid (finite strain).
    %   W = mu/2 (l1^2+l2^2+l3^2 - 3 - 2 ln J) + lam/2 (ln J)^2
    %   sigma_i = (mu (l_i^2 - 1) + lam ln J)/J  (Cauchy principal stresses)
    %   Reduces to small-strain linear elasticity with (E, nu); approaches
    %   the incompressible neo-Hookean solid as nu -> 0.5.

    properties
        mu   % shear modulus [Pa]
        lam  % Lame first parameter [Pa]
        E
        nu
    end

    methods
        function m = NeoHookeanGel(E, nu)
            nu = min(nu, 0.49999);
            m.E = E; m.nu = nu;
            m.mu  = E/(2*(1 + nu));
            m.lam = E*nu/((1 + nu)*(1 - 2*nu));
        end

        function [s1, s2, s3] = stress(m, l1, l2, l3)
            J = l1.*l2.*l3; lnJ = log(J);
            s1 = (m.mu*(l1.^2 - 1) + m.lam*lnJ)./J;
            s2 = (m.mu*(l2.^2 - 1) + m.lam*lnJ)./J;
            s3 = (m.mu*(l3.^2 - 1) + m.lam*lnJ)./J;
        end

        function w = energy(m, l1, l2, l3)
            lnJ = log(l1.*l2.*l3);
            w = m.mu/2*(l1.^2 + l2.^2 + l3.^2 - 3 - 2*lnJ) + m.lam/2*lnJ.^2;
        end

        function [lr, ly] = radialStretch(m, srr, lt, mode, lr, ly)
            %RADIALSTRETCH Solve for the through-thickness stretch lr (and the
            %   width stretch ly in plane stress) given the radial Cauchy
            %   stress srr and hoop stretch lt. Vectorised Newton in log space.
            %   mode = 'planeStrain' (ly = 1) or 'planeStress' (sigma_yy = 0).
            planeStress = strcmp(mode, 'planeStress');
            if nargin < 5 || isempty(lr)
                if planeStress
                    lr = lt.^-0.5; ly = lr;
                else
                    lr = 1./lt;
                end
            end
            if ~planeStress || nargin < 6 || isempty(ly)
                ly = ones(size(lt));
                if planeStress, ly = lt.^-0.5; end
            end
            x = log(lr); y = log(ly);
            for it = 1:80
                lr = exp(x); ly = exp(y);
                J = lr.*lt.*ly; lnJ = log(J);
                sr = (m.mu*(lr.^2 - 1) + m.lam*lnJ)./J;
                g1 = sr - srr;
                a11 = (2*m.mu*lr.^2 + m.lam)./J - sr;
                if planeStress
                    sy  = (m.mu*(ly.^2 - 1) + m.lam*lnJ)./J;
                    a12 = m.lam./J - sr;
                    a21 = m.lam./J - sy;
                    a22 = (2*m.mu*ly.^2 + m.lam)./J - sy;
                    dt  = a11.*a22 - a12.*a21;
                    dx  = -( a22.*g1 - a12.*sy)./dt;
                    dy  = -(-a21.*g1 + a11.*sy)./dt;
                else
                    dx = -g1./a11; dy = zeros(size(x));
                end
                dx = max(min(dx, 0.3), -0.3);
                dy = max(min(dy, 0.3), -0.3);
                x = x + dx; y = y + dy;
                if max(abs([dx(:); dy(:)])) < 1e-13, break; end
            end
            lr = exp(x); ly = exp(y);
        end
    end
end
