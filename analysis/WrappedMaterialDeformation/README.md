# Mechanical deformation of the wrapped photoresist

This MATLAB model measures how far the gel photoresist on the exposure roller departs from the
ideal uniform-thickness annulus assumed in the optical model. It implements
the mechanical model described in SI S18 and reproduces the reference case
in Table S7.

## Usage

Open this folder in MATLAB (tested with R2026a).

```matlab
R2RWrapGUI              % interactive GUI, opens with the S18 reference inputs
run_paper_case          % Table S7 quantities, diagnostics and sweeps -> ./output
make_key_figure         % composite key-results figure (after run_paper_case)
make_publication_figures % standalone figures -> ./output/publication
test_wrap_model         % verification checks
```

## Classes
| File | Role |
|---|---|
| `WrapParams` | Inputs in SI units, manuscript defaults, display units and labels |
| `NeoHookeanGel` | Compressible neo-Hookean gel (E, ν) with finite-strain stresses and energy |
| `WrappedLayerSolver` | Finite bending of a gel bonded to an inextensible web, in plane strain (strip centre) or plane stress (free-edge bound) |
| `WrapTransition` | Elastica of the web + gel near the tangent points: lift-off angle, span offset, transition shape, gel–web shear |
| `IdealAnnulus` | The manuscript's idealised geometry |
| `WrapDistortionAnalysis` | Runs the model and produces metrics, warnings, summary text and sweeps |
| `WrapPlotter` | Plots shared by the GUI and the scripts |
| `R2RWrapGUI` | uifigure front end, including parameter sweeps and export |

## S18 reference case

The roller radius is 7.6 mm and the wrap angle is 180°. The 3 mm thick,
20 mm wide photoresist is bonded to a 75 µm thick, 75 mm wide PET web
with a Young's modulus of 4 GPa. The measured 10 N web force corresponds
to a line tension of 133.33 N/m. The web's bending-induced surface stretch
is included, giving an interface stretch ratio of about 1.0049.

The 7 wt% EC gel uses Poisson's ratio 0.499 and a Young's modulus of 3 kPa,
estimated from a storage modulus of about 1 kPa (ref. 29). The nominal
0.8 kPa simple-shear yield threshold is used as an approximate check
against the predicted internal shear stress. The model assumes an undrained
elastic response during wrapping and does not simulate post-yield behavior.
PET Poisson's ratio (0.38) and the gel and immersion-medium densities
(1100 and 1000 kg/m³) are additional implementation inputs. The densities
are used only for the gravity-sag diagnostic.

With `a = R + hw` and `lambda0 = 1 + hw/(2*a)`, the incompressible
plane-strain solution is `t = sqrt(a^2 + 2*a*H/lambda0) - a`. In this
limit, at unit interface stretch, `t/H` depends only on `a/H`. The numerical
model includes finite compressibility and uses plane stress for the
free-edge estimate. The wrapped geometry is independent of gel modulus
and line tension at fixed geometry, interface stretch and Poisson's ratio.
The lift-off geometry depends on the nonlinear composite bending moment,
line tension and interface radius. Near the tangent points, the gel fields
are smoothed with the phenomenological kernel `sech(pi*s/(2*Z))/(2*Z)`,
where `Z` is the material depth for layer positions and `H` for the
thickness, force and moment.

## License
MIT. See [LICENSE](LICENSE).
