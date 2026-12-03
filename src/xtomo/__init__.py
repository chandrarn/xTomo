"""
xtomo
=====
Python package for C-Mod XTOMO soft-x-ray tomographic analysis.

Modules
-------
xtomo_mds                  — MDSplus thin-client data readers
core_xray_emissivity       — Fourier-Bessel tomographic inversion
efit_rho                   — EFIT (R, Z, t) -> psi_n / rho flux mapping
flux_surface_inversion     — Fast 1D flux-surface e(rho) inversion
plot_core_emissivity       — 2-D emissivity plot on the poloidal cross-section
compare_brightness_emissivity — Brightness vs inverted profile comparison
compare_1d_2d_emissivity   — 1D flux-surface vs 2D Fourier-Bessel comparison
"""

from .compare_1d_2d_emissivity import compare_1d_2d_emissivity
from .compare_brightness_emissivity import compare_brightness_emissivity
from .core_xray_emissivity import (
    bessel_zeros_init,
    core_xray_emissivity,
    read_core_emissivity,
)
from .efit_rho import (
    EfitFluxGrid,
    load_flux_grid_from_conn,
    resolve_flux_grid_from_conn,
    validate_rho_mapping,
)
from .flux_surface_inversion import flux_surface_inversion
from .mask_cords import mask_cords
from .plot_core_emissivity import plot_core_emissivity
from .xtomo_mds import (
    XTOMO_SERVER,
    bipolar_radii,
    open_tree,
    read_efit_data,
    read_efit_psi,
    read_tomography_settings,
    read_vessel_tiles,
    read_xray_brightness,
    read_xtomo_geometry,
)

__all__ = [
    # MDSplus I/O
    "XTOMO_SERVER",
    "open_tree",
    "read_xray_brightness",
    "read_xtomo_geometry",
    "read_efit_data",
    "read_efit_psi",
    "read_vessel_tiles",
    "read_tomography_settings",
    "bipolar_radii",
    # Inversion
    "bessel_zeros_init",
    "core_xray_emissivity",
    "read_core_emissivity",
    "mask_cords",
    # Flux mapping
    "EfitFluxGrid",
    "load_flux_grid_from_conn",
    "resolve_flux_grid_from_conn",
    "validate_rho_mapping",
    # Fast 1D inversion
    "flux_surface_inversion",
    # Plotting
    "plot_core_emissivity",
    "compare_brightness_emissivity",
    "compare_1d_2d_emissivity",
]
