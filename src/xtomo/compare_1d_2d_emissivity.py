"""Compare the fast 1D flux-surface inversion against the 2D Fourier-Bessel one.

Runs both inversions for the same shot, time and EFIT tree, projects the 2D
(R, Z) emissivity onto rho shells (flux-surface average via its psi_n grid)
and overlays the 1D e(rho) profile. Prints the peak-rho agreement, the
normalized RMS difference and the wall time of each method.

Example
-------
python -m xtomo.compare_1d_2d_emissivity --shot 1090925012 --time 0.180 \
    --out compare_1d_2d_1090925012_0p180.png

Provenance
----------
Adapted from ``plotting/validate_profile1d.py`` in the DEFUSE C-Mod interface
repository (defuse-cmod-interface), made self-contained: the 2D reference is
computed live with ``core_xray_emissivity`` instead of being read from a
stored DEFUSE HDF5 export.
"""

from __future__ import annotations

import argparse
import time as _time

import matplotlib.pyplot as plt
import numpy as np

from .core_xray_emissivity import core_xray_emissivity  # noqa: E402
from .efit_rho import resolve_flux_grid_from_conn  # noqa: E402
from .flux_surface_inversion import flux_surface_inversion  # noqa: E402
from .xtomo_mds import open_tree  # noqa: E402

# categorical pair (CVD-validated): 1D blue, 2D orange
BLUE, ORANGE = "#2a78d6", "#e07b39"
INK, INK2, MUTED, GRID_C, BASE = "#0b0b0b", "#52514e", "#898781", "#e3e2dd", "#c3c2b7"


def project_2d_to_rho(ds, shell_edges: np.ndarray) -> np.ndarray:
    """Flux-surface average of the 2D emissivity onto rho shells.

    ds : xr.Dataset from ``core_xray_emissivity`` (single time slice used).
    """
    e2 = np.asarray(ds["emissivity"].values[:, :, 0], dtype=float).ravel()
    psi = np.asarray(ds["psi_n"].values[:, :, 0], dtype=float).ravel()
    rho2 = np.sqrt(np.clip(psi, 0.0, None))
    ok = np.isfinite(e2) & np.isfinite(rho2) & (rho2 <= shell_edges[-1])
    idx = np.searchsorted(shell_edges, rho2[ok], side="right") - 1
    n_shell = len(shell_edges) - 1
    sums = np.bincount(idx, weights=e2[ok], minlength=n_shell)[:n_shell]
    counts = np.bincount(idx, minlength=n_shell)[:n_shell]
    with np.errstate(invalid="ignore"):
        return sums / counts


def compare_1d_2d_emissivity(
    shot: int,
    time: float,
    *,
    nshells: int = 20,
    efit_tree: str | None = None,
    out: str | None = None,
    verbose: bool = True,
):
    """Run both inversions at one time slice and return the comparison dict."""
    # Resolve one EFIT tree and use it for BOTH methods (apples to apples).
    if efit_tree is None:
        conn = open_tree(shot, "xtomo")
        conn.closeAllTrees()
        efit_tree = resolve_flux_grid_from_conn(conn, shot).tree
        if verbose:
            print(f"Resolved EFIT tree: {efit_tree}")

    shell_edges = np.linspace(0.0, 1.0, nshells + 1)
    rho_c = 0.5 * (shell_edges[:-1] + shell_edges[1:])

    t0 = _time.perf_counter()
    ds = core_xray_emissivity(
        shot, tstart=time, tstop=time, dt=1.0, efit_tree=efit_tree, verbose=verbose
    )
    wall_2d = _time.perf_counter() - t0
    t_used = float(np.asarray(ds["time"].values).ravel()[0])
    e_2d = project_2d_to_rho(ds, shell_edges)

    res = flux_surface_inversion(
        shot, times=[t_used], tree=efit_tree, nshells=nshells, verbose=verbose
    )
    e_1d = res["emissivity"][0]
    wall_1d = res["wall_seconds"]

    i_1d = int(np.nanargmax(e_1d))
    i_2d = int(np.nanargmax(e_2d))
    shell_w = shell_edges[1] - shell_edges[0]
    both = np.isfinite(e_1d) & np.isfinite(e_2d)
    scale = np.nanmax(np.abs(e_2d[both])) if both.any() else np.nan
    nrms = (
        float(np.sqrt(np.nanmean((e_1d[both] - e_2d[both]) ** 2)) / scale)
        if both.any() and scale > 0
        else np.nan
    )

    print(
        f"peak rho: 1D={rho_c[i_1d]:.3f}  2D-projected={rho_c[i_2d]:.3f}  "
        f"(shell width {shell_w:.3f}) -> "
        f"{'OK' if abs(i_1d - i_2d) <= 1 else 'MISMATCH'}"
    )
    print(f"normalized RMS difference: {nrms:.3f}")
    print(
        f"wall time: 1D {wall_1d:.2f} s vs 2D {wall_2d:.2f} s "
        f"(x{wall_2d / max(wall_1d, 1e-9):.0f} speed-up, tree {efit_tree}, "
        f"{res['n_chords'][0]} chords)"
    )

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(
        rho_c, e_1d / 1e3, color=BLUE, lw=1.8, marker="o", ms=5, label="1D flux-surface inversion"
    )
    ax.plot(
        rho_c,
        e_2d / 1e3,
        color=ORANGE,
        lw=1.8,
        marker="s",
        ms=5,
        label="2D Fourier-Bessel, flux-surface averaged",
    )
    ax.grid(True, color=GRID_C, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BASE)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(
        f"CMOD #{shot} SXR emissivity profile @ {t_used:.3f} s ({efit_tree})",
        loc="left",
        fontsize=10,
        color=INK,
    )
    ax.set_xlabel(r"$\rho = \sqrt{\psi_n}$", fontsize=10, color=INK2)
    ax.set_ylabel("emissivity [kW/m$^3$]", fontsize=10, color=INK2)
    leg = ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    for txt in leg.get_texts():
        txt.set_color(INK2)
    fig.tight_layout()

    if out is None:
        out = f"compare_1d_2d_{shot}_{time:.3f}".replace(".", "p") + ".png"
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)

    return {
        "rho": rho_c,
        "e_1d": e_1d,
        "e_2d": e_2d,
        "time": t_used,
        "tree": efit_tree,
        "wall_1d": wall_1d,
        "wall_2d": wall_2d,
        "nrms": nrms,
        "figure_path": out,
    }


def main() -> None:
    # Force a non-interactive backend only for CLI use, so importing this
    # module from a notebook doesn't hijack the notebook's own backend.
    import matplotlib

    matplotlib.use("Agg")

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--shot", type=int, default=1090925012, help="C-Mod shot number")
    ap.add_argument("--time", type=float, default=0.180, help="reconstruction time [s]")
    ap.add_argument("--nshells", type=int, default=20, help="number of rho shells")
    ap.add_argument(
        "--efit-tree",
        default=None,
        help="EFIT tree for both methods (default: efit21->efit18->analysis)",
    )
    ap.add_argument("--out", default=None, help="output PNG path")
    ap.add_argument("--quiet", action="store_true", help="suppress inversion progress")
    args = ap.parse_args()

    compare_1d_2d_emissivity(
        args.shot,
        args.time,
        nshells=args.nshells,
        efit_tree=args.efit_tree,
        out=args.out,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
