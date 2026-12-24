# Parallel orientifold planes and classical de Sitter space: conditions on a general compact manifold

**Arhan Canli** (Quantavane). Preprint, version 1.0, 24 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed, and not checked by anybody outside the project.

Can string theory give a universe that expands in an accelerated way already at the classical level? D. Andriot conjectured in 2019 ([arXiv 1902.10093](https://arxiv.org/abs/1902.10093), Conjecture 1) that the simplest set-ups, with one family of parallel orientifold planes (O*p*) and D-branes (D*p*), never do. The cases p = 4, 5, 6 are open for general compact internal spaces. This paper gives conditions that need neither a group manifold nor constant fluxes.

**The conjecture is not proved here.** For general compact spaces and p = 4, 5, 6 it stays open.

## Results
"Smeared" means that the densities of the sources are smooth functions. Λ > 0 is de Sitter. The planes lie along a distribution of rank p - 3 in the six-dimensional internal space M.

1. **Theorem 1 (any internal metric).** Smeared planes, constant warp factor and dilaton, and H ∧ F_{6-p} transverse to the planes. If Λ > 0, then dF_{8-p} = τ vol_⊥ with |τ| ≥ (p+1) Λ e^{-φ-2A} at every point. So there is no such de Sitter solution if some closed (9-p)-manifold is transverse to the planes. This last conclusion also holds if H ∧ F_{6-p} is exact, for example if H = dB with a global B, or if p = 5 and the first Betti number of M is zero. Examples: products with the planes along one factor, and bundles with a section and the planes along the fibres.
2. **Theorem 2 (p = 5).** Smeared O5-planes along two commuting isometries that span a constant area, constant warp factor and dilaton, all fields with the orientifold parity at every point: Λ ≤ 0. H-flux along the planes is allowed and may have periods.
3. **Theorem 3 (p = 6).** O6-planes along three commuting isometries that preserve all fields. Warp factor, dilaton, metric and fluxes may vary. The source densities are smooth, the D6-branes carry no world-volume flux, there are no other sources, and the density of the O6-planes is zero where F_2 has a component along the planes: Λ ≤ 0. This is in substance the T-dual of the known theorem for O3-planes.
4. **Proposition 4 (a necessary condition).** For Λ > 0 the space transverse to the planes has positive scalar curvature on average, with a definite conformal factor if warp factor and dilaton vary (planes along the fibres of a Riemannian submersion, smooth densities). With a constant warp factor the base has a metric of positive scalar curvature.
5. **Remark.** Without isometries along the planes the flux equations and the traces of the Einstein equation are not enough: there are fields with sheared planes that satisfy all of them with Λ > 0. They are not solutions, because the trace-free Einstein equation fails.

## What it does not say
- Localised planes are not excluded in any case.
- Theorem 1 says nothing if the planes have no closed transversal, for example for O4-planes along the Hopf circles of S³ in S³ × T³.
- Theorem 2 does not cover a varying area, warp factor or dilaton. Theorem 3 does not cover planes along spheres.
- Proposition 4 excludes nothing if the transverse curvature is positive.
- Two source sets with different directions are another question.

## Earlier work
- The estimate behind Theorem 1 is a pointwise form of a result of D. Andriot and J. Blåbäck ([arXiv 1609.00385](https://arxiv.org/abs/1609.00385), (4.3) to (4.6)). They also exclude product metrics, with a warp factor, and mention the integration over the transverse space (footnote 4). The topological conclusion for any metric is what this paper adds.
- On group manifolds with constant fluxes Proposition 4(a) is due to Andriot ([arXiv 1807.09698](https://arxiv.org/abs/1807.09698), (3.11), (3.12)).
- An example of the kind of the Remark, for p = 6, is due to Andriot ([arXiv 1902.10093](https://arxiv.org/abs/1902.10093), (3.42) to (3.44)).
- Group manifolds, and O4-planes along one isometry with varying fields: [quantavane-classical-de-sitter](https://github.com/arhancanli/quantavane-classical-de-sitter).
- The search for earlier work has gaps, which the paper names.

## Programs
Python 3.12; `invariant_fields.py` and `duality_b.py` need numpy. Each takes about a second.

| program | what it checks |
|---|---|
| `programs/identity.py` | the curvature identity behind Proposition 4(b), rational arithmetic, random fields; `wrong` is the control |
| `programs/quadratic_form.py` | the quadratic form and the determinants in its proof, written separately; `wrong` is the control |
| `programs/duality_a.py` | the formulas of the T-dual fields in Theorem 3, rational arithmetic, control inside |
| `programs/duality_b.py` | the part with the RR fields, separate code, floating point, control inside |
| `programs/invariant_fields.py` | the fields of the Remark, the curvature formula with shear, and a known anti-de Sitter solution, floating point, controls inside |

Theorems 1 and 2 are proved by hand and use no program.

## AI tools
AI tools were used for assistance in finding and writing the proofs, in the programs, the literature search, the checks and the text. The author takes responsibility for the content.

## Licence and contact
Text: CC BY 4.0 ([LICENSE](LICENSE)). Code: MIT ([LICENSE-CODE](LICENSE-CODE)). Corrections and references to earlier work are welcome: arhan@quantavane.com
