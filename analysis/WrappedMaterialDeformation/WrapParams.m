classdef WrapParams
    %WRAPPARAMS Input parameters for the R2R CAL wrapped-gel distortion model.
    %   All properties are stored in SI units. Use WrapParams.paperDefaults()
    %   for the values used in the manuscript and WrapParams.fieldInfo() for
    %   labels / display units (used by the GUI and sweep tools).

    properties
        E           = 3e3       % gel Young's modulus [Pa], estimated from G' ~ 1 kPa (7 wt% EC, SI S18)
        nu          = 0.499     % gel Poisson's ratio [-] (undrained gel ~ 0.5)
        H           = 3e-3      % gel thickness in the flat (cast) state [m]
        hw          = 75e-6     % web thickness [m]
        Ew          = 4.0e9     % web Young's modulus [Pa] (PET)
        nuw         = 0.38      % web Poisson's ratio [-]
        R           = 7.6e-3    % exposure roller radius [m]
        bWeb        = 75e-3     % web width [m]
        bGel        = 20e-3     % width of cast gel strip [m]
        T           = 10/75e-3  % web tension per unit width [N/m] (10 N total force / 75 mm web width)
        wrapAngle   = pi        % wrap angle on exposure roller [rad]
        tauYield    = 0.8e3     % nominal simple-shear yield threshold [Pa] (ref. 29, 7 wt% EC)
        rhoGel      = 1100      % gel density [kg/m^3]
        rhoMedium   = 1000      % immersion medium density [kg/m^3]
        webBendingStretch = true % include stretch of the web top surface (h_w/2 * curvature)
    end

    properties (Dependent)
        a       % radius of the gel/web interface on the roller [m]
        kappaW  % interface curvature in the fully wrapped region [1/m]
        Dweb    % web bending stiffness per unit width [N m]
    end

    methods
        function v = get.a(p),      v = p.R + p.hw; end
        function v = get.kappaW(p), v = 1/p.a; end
        function v = get.Dweb(p),   v = p.Ew*p.hw^3/(12*(1 - p.nuw^2)); end

        function p = setDisplay(p, name, value)
            %SETDISPLAY Set a property from a value given in display units.
            info = WrapParams.fieldInfo();
            k = find(strcmp({info.name}, name), 1);
            p.(name) = value*info(k).scale;
        end

        function v = getDisplay(p, name)
            info = WrapParams.fieldInfo();
            k = find(strcmp({info.name}, name), 1);
            v = p.(name)/info(k).scale;
        end
    end

    methods (Static)
        function p = paperDefaults()
            %PAPERDEFAULTS Reference case for the wrapped photoresist in SI S18.
            %   Stated in manuscript: R = 7.6 mm (SI S6/S18), t = 3 mm,
            %   PET web 75 um thick x 75 mm wide, gel cast 20 mm wide,
            %   180 deg wrap (Fig. 3A), total web force 10 N. The line
            %   tension is therefore 10 N / 0.075 m = 133.33 N/m.
            %   Gel E is estimated from G' ~ 1 kPa, and the nominal yield
            %   threshold is 0.8 kPa (ref. 29, 7 wt% EC).
            %   PET Poisson's ratio and densities are implementation inputs.
            p = WrapParams();
        end

        function info = fieldInfo()
            c = {
                'E',         'Gel Young''s modulus',        'kPa',    1e3,    'SI S18 estimates E ~ 3 kPa from G'' ~ 1 kPa for the 7 wt% EC gel (ref. 29).'
                'nu',        'Gel Poisson''s ratio',        '-',      1,      'Undrained (fast) response of a swollen gel ~ 0.5. Values > 0.49999 are clamped.'
                'H',         'Gel thickness (flat)',        'mm',     1e-3,   'Cast film thickness before wrapping (paper: 3 mm).'
                'hw',        'Web thickness',               'um',     1e-6,   'PET web thickness (paper: 75 um).'
                'Ew',        'Web Young''s modulus',         'GPa',    1e9,    'PET ~ 4-5 GPa.'
                'nuw',       'Web Poisson''s ratio',         '-',      1,      'PET ~ 0.38.'
                'R',         'Exposure roller radius',      'mm',     1e-3,   'Radius of the roller surface the web contacts (paper: 7.6 mm).'
                'bWeb',      'Web width',                   'mm',     1e-3,   'Used to convert line tension to total force (measured web width: 75 mm).'
                'bGel',      'Gel strip width',             'mm',     1e-3,   'Sets the fraction of the strip affected by free lateral edges (paper: 20 mm).'
                'T',         'Web tension / unit width',    'N/m',    1,      'Far-field line tension: 10 N total force / 75 mm web width = 133.33 N/m. T = force / web width.'
                'wrapAngle', 'Wrap angle',                  'deg',    pi/180, 'Angle of wrap on the exposure roller (paper: 180 deg).'
                'tauYield',  'Gel yield stress (shear)',    'kPa',    1e3,    'Nominal simple-shear yield threshold: 0.8 kPa for the 7 wt% EC gel (ref. 29).'
                'rhoGel',    'Gel density',                 'kg/m^3', 1,      'Used for the gravity-sag check only.'
                'rhoMedium', 'Immersion medium density',    'kg/m^3', 1,      'Water = 1000. Used for the gravity-sag check only.'
                };
            info = cell2struct(c, {'name','label','unit','scale','tip'}, 2);
        end
    end
end
