# P-adaptivity in DOLFINx

`dolfinx_padapt` implements P-adaptive continuous and discontinuous Galerkin methods in
[DOLFINx](https://github.com/FEniCS/dolfinx), where the polynomial degree varies from cell to
cell and is increased where an error indicator is large. Spaces of different degrees are coupled
with interior penalty (Nitsche) terms on the interfaces between them. Optionally, cells are split
instead (h-refinement), or the choice between splitting and enriching a cell is made from the
smoothness of the solution (hp-refinement).

It provides three representations of such a space:

- `SubmeshApproach` (recommended): one space per degree on a submesh of its cells
- `RestrictedApproach`: one space per degree on the whole mesh, with a restricted dofmap
- `HierarchicalApproach`: sub-matrices of one hierarchical (Legendre) DG space of the maximal degree

It solves the Laplace eigenvalue problem, the Poisson equation, linear elasticity and the Stokes
equations, in 2D and 3D, and the Signorini contact problem with the latent variable proximal point
method. Besides p-refinement, it supports h- and hp-refinement of meshes with curved geometry.

The documentation, with the method, the demos and a comparison of the approaches, is at
<https://jorgensd.github.io/dolfinx_padapt/>.

## Installation

Requires DOLFINx (with PETSc and SLEPc) and GMSH.

```bash
python3 -m pip install --no-build-isolation .[docs,test]
```

## Usage

```bash
cd demos
mpirun -n 2 python3 demo_submesh.py
```

The tests are run with `python3 -m pytest tests`.

## Releasing

The version follows that of DOLFINx, and is managed with
[bump-my-version](https://callowayproject.github.io/bump-my-version/) (installed with the `dev`
dependencies), configured in [pyproject.toml](pyproject.toml). Between releases it is a development
version, `X.Y.Z.dev0`; a release drops the suffix. A bump also updates the DOLFINx version and image
in [installation.md](installation.md). Each bump makes a commit but no tag, so start from a clean
working tree. `bump-my-version show-bump` previews what each bump gives.

1. On a branch, run `bump-my-version bump release` (`0.12.0.dev0 -> 0.12.0`), open a pull request
   and merge it.
2. Tag the merged commit on `main`. Pushing the tag builds and tests the documentation in
   `ghcr.io/fenics/dolfinx/lab:v0.12.0`, and publishes it as `stable`:

   ```bash
   git switch main && git pull
   git tag v0.12.0
   git push origin v0.12.0
   ```

3. In a new pull request, start the next version with `bump-my-version bump minor`
   (`0.12.0 -> 0.13.0.dev0`).

For a patch release, use `bump patch` (`0.12.0 -> 0.12.1.dev0`) in step 3, and then start again from
step 1.

The bounds on `fenics-dolfinx` in [pyproject.toml](pyproject.toml) are set by hand. The upper one
must allow DOLFINx nightly, so raise it as soon as nightly moves to a new minor version (`<0.14.0`
when nightly is `0.13.0.dev0`).

## License

MIT, see [LICENSE](LICENSE).
