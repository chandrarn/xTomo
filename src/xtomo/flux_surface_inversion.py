"""Fast 1D flux-surface SXR emissivity inversion e(rho).

Assumes emissivity is constant on flux surfaces. For each chord the
line-integrated brightness is

    b_c = sum_k L[c, k] * e_k        L[c, k] = path length of chord c
                                               inside rho shell k  [m]

with rho = sqrt(psi_n) from the flux mapping in ``efit_rho.py``.
Per EFIT slice this is a tiny regularized non-negative least-squares
(~76 chords x ~20 shells), orders of magnitude faster than the 2D
Fourier-Bessel SVD inversion while yielding directly the e(rho) profile
needed by profile observers (sawteeth, impurity transport, ...).

Chord geometry is sampled once in (R, Z); only the rho values along the
chords change with the equilibrium.

Provenance
----------
Contributed from the DEFUSE C-Mod interface repository
(defuse-cmod-interface, ``functions/xtomo_inversion/flux_surface_inversion.py``):
``_chord_sample_points``, ``_path_length_matrix``, ``_solve_profile`` and
``flux_surface_inversion``, adapted here to import the package's own
``xtomo_mds`` readers and ``efit_rho`` mapping.
"""

from __future__ import annotations

import argparse
import time as _time

import numpy as np
from scipy.optimize import nnls

from .efit_rho import (
    EfitFluxGrid,
    load_flux_grid_from_conn,
    resolve_flux_grid_from_conn,
)
from .xtomo_mds import (
    open_tree,
    read_xray_brightness,
    read_xtomo_geometry,
)

XTOMO_ARRAYS = (1, 3)
CHORD_STEP = 0.002  # [m] sampling step along each chord
CHORD_SPAN = 2.5  # [m] sampled length from each detector
BRIGHT_WINDOW = 5e-4  # [s] brightness averaging half-window


# ----------------------------------------------------------------------------
def _chord_sample_points(shot: int, arrays=XTOMO_ARRAYS, step=CHORD_STEP, span=CHORD_SPAN):
    """Sample points along every chord of the requested arrays.

    Returns (points[n_chords, n_samples, 2], chord_ids[list of (array, ch)]).
    Points outside the EFIT grid are handled later (rho -> NaN).
    """
    num_in_array, R_det, Z_det, R_ap, Z_ap, _ = read_xtomo_geometry(shot)
    n_samples = int(span / step)
    s = (np.arange(n_samples) + 0.5) * step

    pts, ids = [], []
    for arr in arrays:
        ia = arr - 1
        nch = int(num_in_array[ia])
        for ch in range(nch):
            d = np.array([R_det[ch, ia], Z_det[ch, ia]])
            a = np.array([R_ap[ia], Z_ap[ia]])
            u = a - d
            norm = np.hypot(*u)
            if norm == 0:
                continue
            u = u / norm
            pts.append(d[None, :] + s[:, None] * u[None, :])
            ids.append((arr, ch))
    return np.asarray(pts), ids


def _path_length_matrix(
    grid: EfitFluxGrid, pts: np.ndarray, t: float, shell_edges: np.ndarray, step: float
) -> np.ndarray:
    """L[c, k] = path length of chord c inside rho shell k at time t [m]."""
    n_ch, n_s, _ = pts.shape
    flat = pts.reshape(-1, 2)
    psin = grid.psinorm(flat[:, 0], flat[:, 1], t)
    rho = np.sqrt(np.clip(psin, 0.0, None))
    rho[~np.isfinite(psin)] = np.nan
    rho = rho.reshape(n_ch, n_s)

    n_shell = len(shell_edges) - 1
    L = np.zeros((n_ch, n_shell), dtype=float)
    inside = np.isfinite(rho) & (rho < shell_edges[-1])
    idx = np.searchsorted(shell_edges, rho, side="right") - 1
    for c in range(n_ch):
        good = inside[c]
        if good.any():
            L[c] = np.bincount(idx[c][good], minlength=n_shell)[:n_shell] * step
    return L


def _solve_profile(L: np.ndarray, b: np.ndarray, reg: float) -> np.ndarray:
    """Regularized (2nd-difference) non-negative least squares."""
    n_shell = L.shape[1]
    D2 = (np.eye(n_shell, k=0) * -2 + np.eye(n_shell, k=1) + np.eye(n_shell, k=-1))[1:-1]
    lam = reg * np.linalg.norm(L, ord="fro") / max(1e-30, np.linalg.norm(D2, ord="fro"))
    A_aug = np.vstack([L, lam * D2])
    b_aug = np.concatenate([b, np.zeros(D2.shape[0])])
    e, _ = nnls(A_aug, b_aug)
    return e


# ----------------------------------------------------------------------------
def flux_surface_inversion(
    shot: int,
    times=None,
    tree: str | None = None,
    arrays=XTOMO_ARRAYS,
    nshells: int = 20,
    reg: float = 0.05,
    step: float = CHORD_STEP,
    verbose: bool = False,
):
    """Invert chord brightnesses into e(rho) profiles on EFIT time slices.

    Returns a dict:
      times      [nt]              reconstruction times [s]
      rho        [nshells]         shell centres (rho = sqrt(psi_n))
      emissivity [nt, nshells]     [W/m^3]
      n_chords   [nt]              chords used per slice
      tree       str               EFIT tree used
      wall_seconds float
    """
    t_start = _time.perf_counter()

    conn = open_tree(shot, "xtomo")  # reuse the xtomo connection for EFIT too
    conn.closeAllTrees()
    if tree is None:
        grid = resolve_flux_grid_from_conn(conn, shot)
    else:
        grid = load_flux_grid_from_conn(conn, shot, tree)

    # brightness (both arrays, stacked in chord-id order)
    bright_t = None
    bright_parts: list[np.ndarray] = []
    for arr in arrays:
        tb, zb, _, _ = read_xray_brightness(shot, array=arr, fix_bad_channels=True)
        if bright_t is None:
            bright_t = tb
        n = min(len(bright_t), len(tb))
        bright_parts.append(zb[:n, :])
        bright_t = bright_t[:n]
    bright = np.hstack(bright_parts)  # [npts, n_chords_total]

    pts, ids = _chord_sample_points(shot, arrays=arrays, step=step)
    assert (
        pts.shape[0] == bright.shape[1]
    ), f"geometry chords {pts.shape[0]} != brightness chords {bright.shape[1]}"

    # drop dead chords (all-zero brightness)
    alive = np.nanmax(np.abs(bright), axis=0) > 0
    bright = bright[:, alive]
    pts = pts[alive]

    if times is None:
        times = grid.times[(grid.times >= bright_t[0]) & (grid.times <= bright_t[-1])]
    times = np.asarray(times, dtype=float)

    shell_edges = np.linspace(0.0, 1.0, nshells + 1)
    rho_centers = 0.5 * (shell_edges[:-1] + shell_edges[1:])

    emis = np.full((len(times), nshells), np.nan)
    n_used = np.zeros(len(times), dtype=int)
    for it, t in enumerate(times):
        m = (bright_t >= t - BRIGHT_WINDOW) & (bright_t <= t + BRIGHT_WINDOW)
        if not m.any():
            continue
        b = np.nanmean(bright[m, :], axis=0)
        L = _path_length_matrix(grid, pts, t, shell_edges, step)
        # Drop negative/non-finite brightness channels, same as core_xray_emissivity.
        row_ok = (L.sum(axis=1) > 0) & np.isfinite(b) & (b >= 0.0)
        if row_ok.sum() < nshells // 2:
            continue
        if verbose:
            n_bad = int((L.sum(axis=1) > 0).sum() - row_ok.sum())
            if n_bad > 0:
                print(f"t={t:.4f}s: ignoring {n_bad} negative/non-finite chord values")
        emis[it] = _solve_profile(L[row_ok], b[row_ok], reg)
        n_used[it] = int(row_ok.sum())
        if verbose:
            print(f"t={t:.4f}s: {n_used[it]} chords")

    return {
        "times": times,
        "rho": rho_centers,
        "emissivity": emis,
        "n_chords": n_used,
        "tree": grid.tree,
        "wall_seconds": _time.perf_counter() - t_start,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--shot", type=int, required=True, help="C-Mod shot number")
    ap.add_argument(
        "--times",
        type=float,
        nargs="+",
        default=None,
        help="reconstruction times [s] (default: every EFIT slice)",
    )
    ap.add_argument("--tree", default=None, help="EFIT tree (default: efit21->efit18->analysis)")
    ap.add_argument("--nshells", type=int, default=20, help="number of rho shells")
    ap.add_argument(
        "--reg", type=float, default=0.05, help="2nd-difference regularization strength"
    )
    ap.add_argument("--out", default=None, help="output .npz path (default: profile1d_<shot>.npz)")
    ap.add_argument("--quiet", action="store_true", help="suppress per-slice progress")
    args = ap.parse_args()

    res = flux_surface_inversion(
        args.shot,
        times=args.times,
        tree=args.tree,
        nshells=args.nshells,
        reg=args.reg,
        verbose=not args.quiet,
    )
    ok = np.isfinite(res["emissivity"]).any(axis=1)
    print(
        f"inverted {int(ok.sum())}/{len(res['times'])} slices "
        f"(tree {res['tree']}, {res['wall_seconds']:.2f} s)"
    )
    out = args.out if args.out is not None else f"profile1d_{args.shot}.npz"
    np.savez(out, **res)
    print("saved", out)


if __name__ == "__main__":
    main()
