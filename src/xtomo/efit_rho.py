"""EFIT flux mapping for C-Mod: (R, Z, t) -> psi_n / rho.

Convention:

    psi_n = (psi - psi_axis) / (psi_bdry - psi_axis)      (aEQDSK anchors)
    rho   = sqrt(clip(psi_n, 0))                          (0 axis, 1 LCFS)

- cubic RectBivariateSpline of gEQDSK psirz at the EFIT slice nearest t
- psi_axis / psi_bdry from aEQDSK simagx / sibdry (NOT re-anchored from the
  psirz grid; sign-robust because only the difference/ratio is used)
- all lengths in metres (aEQDSK cm nodes are converted here and only here)

EFIT tree preference: efit21 (1 ms full shot) -> efit18 (disruption fits) ->
analysis (low cadence). `validate_rho_mapping` checks rho ~ 1 on the LCFS
boundary polygon and rho ~ 0 at the magnetic axis.

Provenance
----------
Contributed from the DEFUSE C-Mod interface repository
(defuse-cmod-interface, ``functions/efit_rho.py``), itself ported from the
validated ``EfitFluxGrid`` in symbolic_classification's ``edge.py``. No code
is copied from eqtools: the API and approach (``psinorm``/``rz2rho``) follow
eqtools' ``rz2psinorm``/``rz2rho`` (https://github.com/chandrarn/eqtools.git,
fork of the PSFC eqtools by M.A. Chilenski, J.R. Walk, I.C. Faust et al.),
which served as a correctness reference only.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RectBivariateSpline

EFIT_TREE_PREFERENCE = ("efit21", "efit18", "analysis")

_GEQDSK = r"\efit_geqdsk"
_AEQDSK = r"\efit_aeqdsk"


# ============================================================================
@dataclass
class EfitFluxGrid:
    """EFIT quantities needed for rho mapping. psirz stored [nt, nz, nr]."""

    times: np.ndarray  # [nt]
    rgrid: np.ndarray  # [nr] m
    zgrid: np.ndarray  # [nz] m
    psirz: np.ndarray  # [nt, nz, nr]
    psi_axis: np.ndarray  # [nt]  nodal (aEQDSK simagx/ssimag), may be sign/order-mismatched
    psi_bdry: np.ndarray  # [nt]  nodal (aEQDSK sibdry/sibry), may be sign/order-mismatched
    tree: str = ""
    # Optional magnetic-axis position and LCFS boundary polygon, used to
    # re-anchor psi_axis/psi_bdry directly against the psirz grid (see
    # psinorm()) when the nodal values don't match its sign/order convention.
    r_magx: np.ndarray | None = None  # [nt] m
    z_magx: np.ndarray | None = None  # [nt] m
    bdry_times: np.ndarray | None = None  # [n_bdry]
    rbbbs: np.ndarray | None = None  # [n_bdry, max_pts] m
    zbbbs: np.ndarray | None = None  # [n_bdry, max_pts] m
    nbbbs: np.ndarray | None = None  # [n_bdry] int

    def _time_index(self, t: float) -> int:
        return int(np.argmin(np.abs(self.times - t)))

    def _anchored_psi_axis_bdry(self, spline, t: float) -> tuple[float, float]:
        """psi at the magnetic axis / LCFS, evaluated directly on the psirz
        grid, rather than trusting the nodal aEQDSK psi_axis/psi_bdry (which
        can be sign/order-mismatched relative to psirz on some EFIT trees).
        """
        if self.r_magx is None or self.z_magx is None or self.bdry_times is None:
            return np.nan, np.nan
        r0 = float(np.interp(t, self.times, self.r_magx))
        z0 = float(np.interp(t, self.times, self.z_magx))
        psi_axis_local = float(spline.ev(z0, r0))

        bidx = int(np.argmin(np.abs(self.bdry_times - t)))
        nb = int(self.nbbbs[bidx]) if self.nbbbs is not None else 0
        if nb <= 0:
            return psi_axis_local, np.nan
        rb = np.asarray(self.rbbbs[bidx, :nb], dtype=float)
        zb = np.asarray(self.zbbbs[bidx, :nb], dtype=float)
        psi_bdry_samples = spline.ev(zb, rb)
        finite = np.isfinite(psi_bdry_samples)
        psi_bdry_local = float(np.nanmedian(psi_bdry_samples[finite])) if finite.any() else np.nan
        return psi_axis_local, psi_bdry_local

    def psinorm(self, R, Z, t: float) -> np.ndarray:
        """psi_n at (R, Z) for the EFIT slice nearest t. 0 axis, 1 LCFS."""
        R = np.atleast_1d(np.asarray(R, dtype=float)).ravel()
        Z = np.atleast_1d(np.asarray(Z, dtype=float)).ravel()
        if R.size == 1 and Z.size > 1:
            R = np.full(Z.shape, R.item())
        elif Z.size == 1 and R.size > 1:
            Z = np.full(R.shape, Z.item())

        it = self._time_index(t)
        spline = RectBivariateSpline(self.zgrid, self.rgrid, self.psirz[it], kx=3, ky=3)
        psi = spline.ev(Z, R)
        # out-of-grid points -> NaN (spline extrapolates otherwise)
        oob = (
            (self.rgrid[0] > R) | (self.rgrid[-1] < R) | (self.zgrid[0] > Z) | (self.zgrid[-1] < Z)
        )
        psi[oob] = np.nan

        # Prefer psi evaluated directly at the magnetic axis / LCFS polygon
        # (matches core_xray_emissivity's fallback); only trust the nodal
        # aEQDSK anchors when that's unavailable.
        pa, pb = self._anchored_psi_axis_bdry(spline, t)
        if not (np.isfinite(pa) and np.isfinite(pb)):
            pa = float(np.interp(t, self.times, self.psi_axis))
            pb = float(np.interp(t, self.times, self.psi_bdry))
        denom = pb - pa
        if not np.isfinite(denom) or denom == 0:
            return np.full(R.shape, np.nan)
        return (psi - pa) / denom

    def rz2rho(self, R, Z, t: float) -> np.ndarray:
        """rho = sqrt(clip(psi_n, 0)). NaN where psi_n is undefined."""
        psin = self.psinorm(R, Z, t)
        rho = np.sqrt(np.clip(psin, 0.0, None))
        rho[~np.isfinite(psin)] = np.nan
        return rho

    def rz2rho_signed(
        self, R, Z, t: float, r_ref: float | None = None, z_ref: float | None = None
    ) -> np.ndarray:
        """Signed rho for chord profiles: sign(R - r_ref) (or Z - z_ref) * rho."""
        rho = self.rz2rho(R, Z, t)
        if r_ref is not None:
            sign = np.sign(np.atleast_1d(np.asarray(R, float)).ravel() - r_ref)
        elif z_ref is not None:
            sign = np.sign(np.atleast_1d(np.asarray(Z, float)).ravel() - z_ref)
        else:
            sign = 1.0
        return sign * rho


# ============================================================================
def _orient_psirz(psirz, d0, d1, d2):
    """Return (psirz[nt, nz, nr], rgrid, zgrid, times) with axes auto-detected.

    R/Z grids are square (equal length); the time dim is the odd one out.
    R is strictly positive; Z straddles 0.
    """
    psirz = np.asarray(psirz, dtype=float)
    if psirz.ndim != 3:
        raise ValueError(f"psirz expected 3D, got shape {psirz.shape}")
    dims = [np.asarray(d, dtype=float).reshape(-1) for d in (d0, d1, d2)]
    lengths = [len(d) for d in dims]
    counts = {n: lengths.count(n) for n in lengths}
    if any(c == 1 for c in counts.values()) and not all(c == 1 for c in counts.values()):
        t_dim = next(i for i, n in enumerate(lengths) if counts[n] == 1)
    else:

        def looks_spatial(v):
            return np.nanmax(np.abs(v)) < 2.0

        cand = [i for i in range(3) if not looks_spatial(dims[i])]
        t_dim = cand[0] if cand else int(np.argmax(lengths))

    spatial = [i for i in range(3) if i != t_dim]
    if np.nanmin(dims[spatial[0]]) < 0 <= np.nanmax(dims[spatial[0]]):
        z_dim, r_dim = spatial[0], spatial[1]
    else:
        r_dim, z_dim = spatial[0], spatial[1]
    times, rgrid, zgrid = dims[t_dim], dims[r_dim], dims[z_dim]

    nt, nz, nr = len(times), len(zgrid), len(rgrid)
    data_t = next((ax for ax in range(3) if psirz.shape[ax] == nt and nt not in (nz, nr)), None)
    if data_t is None:
        data_t = 0
    psirz = np.moveaxis(psirz, data_t, 0)
    if psirz.shape[1] == nr and psirz.shape[2] == nz and nr != nz:
        psirz = np.transpose(psirz, (0, 2, 1))
    return np.ascontiguousarray(psirz, dtype=float), rgrid, zgrid, times


# ============================================================================
def load_flux_grid_from_conn(conn, shot: int, tree: str) -> EfitFluxGrid:
    """Build an EfitFluxGrid via a raw MDSplus thin Connection."""
    conn.openTree(tree, shot)
    try:
        psirz = np.asarray(conn.get(f"{_GEQDSK}:psirz"), dtype=float)
        d0 = np.asarray(conn.get(f"dim_of({_GEQDSK}:psirz,0)"), dtype=float)
        d1 = np.asarray(conn.get(f"dim_of({_GEQDSK}:psirz,1)"), dtype=float)
        d2 = np.asarray(conn.get(f"dim_of({_GEQDSK}:psirz,2)"), dtype=float)
        psirz, rgrid, zgrid, times = _orient_psirz(psirz, d0, d1, d2)

        def _first(paths):
            last = None
            for p in paths:
                try:
                    v = np.asarray(conn.get(p), dtype=float).reshape(-1)
                    tv = np.asarray(conn.get(f"dim_of({p},0)"), dtype=float).reshape(-1)
                    return v, tv
                except Exception as exc:  # noqa: BLE001
                    last = exc
            raise last

        pa, ta = _first([f"{_AEQDSK}:simagx", f"{_AEQDSK}:ssimag"])
        pb, tb = _first([f"{_AEQDSK}:sibdry", f"{_AEQDSK}:sibry"])
        psi_axis = np.interp(times, ta, pa)
        psi_bdry = np.interp(times, tb, pb)

        # Magnetic-axis position and LCFS boundary polygon, used to re-anchor
        # psi_axis/psi_bdry directly against psirz (see psinorm()).
        r_magx = z_magx = bdry_times = rbbbs = zbbbs = nbbbs = None
        try:
            rmagx_cm, ta_r = _first([f"{_AEQDSK}:rmagx"])
            zmagx_cm, ta_z = _first([f"{_AEQDSK}:zmagx"])
            r_magx = np.interp(times, ta_r, rmagx_cm / 100.0)
            z_magx = np.interp(times, ta_z, zmagx_cm / 100.0)

            rbbbs = np.asarray(conn.get(f"{_GEQDSK}:rbbbs"), dtype=float)
            zbbbs = np.asarray(conn.get(f"{_GEQDSK}:zbbbs"), dtype=float)
            nbbbs = np.asarray(conn.get(f"{_GEQDSK}:nbbbs"), dtype=float).astype(int)
            bdry_times = np.asarray(conn.get(f"dim_of({_GEQDSK}:nbbbs,0)"), dtype=float)
            # Normalise to (n_time, n_pts), matching read_efit_data().
            if (
                rbbbs.ndim == 2
                and rbbbs.shape[0] != len(bdry_times)
                and rbbbs.shape[1] == len(bdry_times)
            ):
                rbbbs = rbbbs.T
                zbbbs = zbbbs.T
        except Exception:  # noqa: BLE001 - anchoring is best-effort
            r_magx = z_magx = bdry_times = rbbbs = zbbbs = nbbbs = None

        return EfitFluxGrid(
            times,
            rgrid,
            zgrid,
            psirz,
            psi_axis,
            psi_bdry,
            tree,
            r_magx=r_magx,
            z_magx=z_magx,
            bdry_times=bdry_times,
            rbbbs=rbbbs,
            zbbbs=zbbbs,
            nbbbs=nbbbs,
        )
    finally:
        with contextlib.suppress(Exception):  # keep the connection usable
            conn.closeTree(tree, shot)


def resolve_flux_grid_from_conn(conn, shot: int, trees=EFIT_TREE_PREFERENCE) -> EfitFluxGrid:
    """First usable tree in preference order (usable = finite non-zero anchors)."""
    last = None
    for tree in trees:
        try:
            grid = load_flux_grid_from_conn(conn, shot, tree)
        except Exception as exc:  # noqa: BLE001 - tree missing -> next
            last = exc
            continue
        fin = np.isfinite(grid.psi_axis)
        if fin.any() and np.any(grid.psi_axis[fin] != 0.0):
            return grid
    raise last if last is not None else RuntimeError("no usable EFIT tree")


# ============================================================================
def validate_rho_mapping(grid: EfitFluxGrid, conn, shot: int, n_slices: int = 5) -> dict:
    """Check rho ~ 1 on the LCFS polygon and rho ~ 0 at the magnetic axis.

    Samples n_slices EFIT time slices spread over the grid's time base.
    Returns a dict with per-check max deviations and a boolean `ok`
    (LCFS within 0.02 of 1, axis below 0.05).
    """
    tree = grid.tree
    conn.openTree(tree, shot)
    try:
        rbbbs = np.asarray(conn.get(f"{_GEQDSK}:rbbbs"), dtype=float)
        zbbbs = np.asarray(conn.get(f"{_GEQDSK}:zbbbs"), dtype=float)
        nbbbs = np.asarray(conn.get(f"{_GEQDSK}:nbbbs"), dtype=float).astype(int)
        tb = np.asarray(conn.get(f"dim_of({_GEQDSK}:nbbbs,0)"), dtype=float)
        rmag = np.asarray(conn.get(f"{_AEQDSK}:rmagx"), dtype=float) / 100.0  # cm -> m
        zmag = np.asarray(conn.get(f"{_AEQDSK}:zmagx"), dtype=float) / 100.0
        tm = np.asarray(conn.get(f"dim_of({_AEQDSK}:rmagx,0)"), dtype=float)
    finally:
        with contextlib.suppress(Exception):
            conn.closeTree(tree, shot)

    if rbbbs.ndim == 1:
        rbbbs = rbbbs.reshape(1, -1)
        zbbbs = zbbbs.reshape(1, -1)
    # C-Mod stores rbbbs as (n_points, n_time); put time on axis 0
    if rbbbs.shape[-1] == len(tb) and rbbbs.shape[0] != len(tb):
        rbbbs = rbbbs.T
        zbbbs = zbbbs.T

    # pick slices where the boundary exists
    good = np.flatnonzero(nbbbs > 10)
    if good.size == 0:
        return {"ok": False, "reason": "no LCFS boundary points"}
    pick = good[np.linspace(0, good.size - 1, min(n_slices, good.size)).astype(int)]

    lcfs_dev, axis_rho = [], []
    for ib in pick:
        t = tb[ib]
        nb = int(nbbbs[ib])
        rb, zb = rbbbs[ib, :nb], zbbbs[ib, :nb]
        if np.nanmax(rb) > 10:  # cm -> m guard
            rb, zb = rb / 100.0, zb / 100.0
        rho_b = grid.rz2rho(rb, zb, t)
        if np.isfinite(rho_b).any():
            lcfs_dev.append(float(np.nanmax(np.abs(rho_b - 1.0))))
        r0 = float(np.interp(t, tm, rmag))
        z0 = float(np.interp(t, tm, zmag))
        rho_0 = grid.rz2rho(r0, z0, t)
        if np.isfinite(rho_0).any():
            axis_rho.append(float(rho_0[0]))

    lcfs_max_dev = max(lcfs_dev) if lcfs_dev else float("nan")
    axis_max_rho = max(axis_rho) if axis_rho else float("nan")
    out = {
        "tree": tree,
        "n_slices": len(pick),
        "lcfs_max_dev": lcfs_max_dev,
        "axis_max_rho": axis_max_rho,
    }
    out["ok"] = bool(
        np.isfinite(lcfs_max_dev)
        and lcfs_max_dev <= 0.02
        and np.isfinite(axis_max_rho)
        and axis_max_rho <= 0.05
    )
    return out
