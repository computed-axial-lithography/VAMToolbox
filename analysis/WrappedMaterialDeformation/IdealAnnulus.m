classdef IdealAnnulus
    %IDEALANNULUS The idealised geometry assumed in the manuscript (SI S1/S2).
    %   Uniform-thickness annulus, inner radius a, thickness H (= flat
    %   thickness), joined to straight spans at the geometric tangent points.
    %   Material depth Z maps to r = a + Z. For tangential mapping the SI
    %   (S18) uses the photoresist mid-plane, Delta l = (r_i + t/2) Delta theta,
    %   i.e. the mid-plane is taken as unstretched.

    properties
        a
        H
    end

    methods
        function obj = IdealAnnulus(p)
            obj.a = p.a; obj.H = p.H;
        end
        function r = radius(obj, Z), r = obj.a + Z; end
        function l = hoopStretchMidplane(obj, Z), l = (obj.a + Z)/(obj.a + obj.H/2); end
        function l = hoopStretchInner(obj, Z), l = (obj.a + Z)/obj.a; end
    end
end
