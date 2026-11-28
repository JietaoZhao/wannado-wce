"""3GPP TR 38.901 Clause 7.3 3D Dual-Polarized Directional Panels, Clause 7.7 3D CDL & Clause 7.6 Spatial Consistency."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from wannado.wce.core.geometry import upa_farfield_steering
from wannado.wce.core.units import doppler_max_hz
from wannado.wce.core.utils import resolve_device, set_global_seed
from wannado.wce.standards.gpp_38901 import CDL_PROFILES, CDL_RAY_OFFSETS, validate_tr38901_carrier
from wannado.wce.standards.gpp_extensions import get_nr_numerology

# TR 38.901 Clause 7.4.4 / Table 7.5-6 shadow-fading & spatial consistency decorrelation distances (m)
TR38901_DECORR_DIST_M: dict[str, float] = {
    "UMa": 50.0,
    "UMi": 13.0,
    "RMa": 37.0,
    "InH": 10.0,
    "InF": 10.0,
}

# Authentic TR 38.901 Tables 7.7.1-1..5 zenith departure/arrival angles (ZOD/ZOA), XPR (dB), and cluster angular spreads
CDL_3D_PARAMS: dict[str, dict[str, Any]] = {
    "CDL-A": {
        "zod_deg": np.array([50.2, 93.2, 93.2, 93.2, 122.0, 122.0, 122.0, 150.2, 55.2, 26.4, 126.4, 171.6, 151.4, 157.2, 47.2, 40.4, 43.3, 161.8, 10.8, 16.7, 171.7, 22.7, 144.9]),
        "zoa_deg": np.array([125.4, 91.3, 91.3, 91.3, 94.0, 94.0, 94.0, 47.1, 56.0, 30.1, 58.8, 26.0, 49.2, 143.1, 117.4, 122.7, 123.2, 32.6, 27.2, 15.2, 146.0, 150.7, 156.1]),
        "c_asd_deg": 5.0, "c_asa_deg": 11.0, "c_zsd_deg": 3.0, "c_zsa_deg": 3.0, "xpr_db": 10.0,
    },
    "CDL-B": {
        "zod_deg": np.array([105.8, 105.8, 105.8, 115.3, 119.3, 103.2, 103.2, 103.2, 118.2, 102.0, 100.4, 98.3, 103.4, 102.5, 101.4, 103.0, 100.0, 115.2, 100.5, 119.6, 118.7, 117.8, 115.7]),
        "zoa_deg": np.array([78.9, 78.9, 78.9, 63.3, 59.9, 67.5, 67.5, 67.5, 82.6, 66.3, 61.6, 58.0, 78.2, 82.0, 62.4, 78.0, 60.9, 82.9, 60.8, 57.3, 59.9, 60.1, 62.3]),
        "c_asd_deg": 10.0, "c_asa_deg": 22.0, "c_zsd_deg": 3.0, "c_zsa_deg": 7.0, "xpr_db": 8.0,
    },
    "CDL-C": {
        "zod_deg": np.array([97.2, 98.6, 98.6, 98.6, 100.6, 99.2, 99.2, 99.2, 105.2, 95.3, 106.1, 93.5, 103.7, 104.2, 93.0, 104.2, 94.9, 93.1, 92.2, 106.7, 93.0, 92.9, 105.2, 107.8]),
        "zoa_deg": np.array([87.6, 72.1, 72.1, 72.1, 70.1, 75.3, 75.3, 75.3, 67.4, 63.8, 71.4, 60.5, 90.6, 60.1, 61.0, 100.7, 62.3, 66.7, 52.9, 61.8, 51.9, 61.7, 58.0, 57.0]),
        "c_asd_deg": 2.0, "c_asa_deg": 15.0, "c_zsd_deg": 3.0, "c_zsa_deg": 7.0, "xpr_db": 7.0,
    },
    "CDL-D": {
        "zod_deg": np.array([98.5, 98.5, 85.5, 85.5, 85.5, 97.5, 97.5, 97.5, 98.5, 88.4, 91.3, 103.8, 80.3, 86.5]),
        "zoa_deg": np.array([81.5, 81.5, 86.9, 86.9, 86.9, 79.4, 79.4, 79.4, 78.2, 73.6, 78.3, 87.0, 70.6, 72.9]),
        "c_asd_deg": 5.0, "c_asa_deg": 8.0, "c_zsd_deg": 3.0, "c_zsa_deg": 3.0, "xpr_db": 11.0,
    },
    "CDL-E": {
        "zod_deg": np.array([99.6, 99.6, 104.2, 104.2, 104.2, 99.4, 100.8, 98.8, 98.8, 98.8, 100.8, 96.4, 98.9, 95.6, 104.6]),
        "zoa_deg": np.array([80.4, 80.4, 80.4, 80.4, 80.4, 80.8, 86.3, 82.7, 82.7, 82.7, 82.9, 88.0, 81.0, 88.6, 78.3]),
        "c_asd_deg": 5.0, "c_asa_deg": 11.0, "c_zsd_deg": 3.0, "c_zsa_deg": 7.0, "xpr_db": 8.0,
    },
}


def tr38901_antenna_pattern_db(
    theta_deg: np.ndarray | torch.Tensor | float,
    phi_deg: np.ndarray | torch.Tensor | float,
    *,
    g_e_max_dbi: float = 8.0,
    a_max_db: float = 30.0,
    sla_v_db: float = 30.0,
    theta_3db_deg: float = 65.0,
    phi_3db_deg: float = 65.0,
) -> np.ndarray | torch.Tensor:
    """Compute exact 3GPP TR 38.901 Table 7.3-1 3D directional antenna element gain ``G(theta, phi)`` in dBi.

    ``theta_deg`` in ``[0, 180]`` (boresight 90 deg) and ``phi_deg`` in ``[-180, 180]`` (boresight 0 deg).
    """
    use_torch = isinstance(theta_deg, torch.Tensor) or isinstance(phi_deg, torch.Tensor)
    if use_torch:
        th = torch.as_tensor(theta_deg, dtype=torch.float32)
        ph = torch.as_tensor(phi_deg, dtype=torch.float32)
        # Wrap azimuth into [-180, 180]
        ph = ((ph + 180.0) % 360.0) - 180.0
        a_v = -torch.clamp(12.0 * ((th - 90.0) / float(theta_3db_deg)) ** 2, max=float(sla_v_db))
        a_h = -torch.clamp(12.0 * (ph / float(phi_3db_deg)) ** 2, max=float(a_max_db))
        a_3d = -torch.clamp(-(a_v + a_h), max=float(a_max_db))
        return float(g_e_max_dbi) + a_3d

    th_np = np.asarray(theta_deg, dtype=np.float64)
    ph_np = ((np.asarray(phi_deg, dtype=np.float64) + 180.0) % 360.0) - 180.0
    a_v_np = -np.minimum(12.0 * ((th_np - 90.0) / float(theta_3db_deg)) ** 2, float(sla_v_db))
    a_h_np = -np.minimum(12.0 * (ph_np / float(phi_3db_deg)) ** 2, float(a_max_db))
    a_3d_np = -np.minimum(-(a_v_np + a_h_np), float(a_max_db))
    return float(g_e_max_dbi) + a_3d_np


def tr38901_dualpol_field_components(
    theta_deg: torch.Tensor,
    phi_deg: torch.Tensor,
    *,
    slant_deg: float = 45.0,
    g_e_max_dbi: float = 8.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return 3D element field pattern ``(F_theta, F_phi)`` for a polarized TR 38.901 Model-2 element."""
    g_db = tr38901_antenna_pattern_db(theta_deg, phi_deg, g_e_max_dbi=g_e_max_dbi)
    assert isinstance(g_db, torch.Tensor)
    # Relative pattern amplitude (normalize boresight G_E_max -> amplitude sqrt(10^(A''/10)) so E[|H|^2] stays calibrated)
    a_rel_db = g_db - float(g_e_max_dbi)
    amp = torch.sqrt(torch.pow(10.0, a_rel_db / 10.0))
    zeta = math.radians(float(slant_deg))
    return amp * math.cos(zeta), amp * math.sin(zeta)


def generate_tr38901_3d_dualpol_channel(
    profile: str = "CDL-C",
    *,
    batch_size: int = 8,
    tx_panel: tuple[int, int] = (2, 2),
    rx_panel: tuple[int, int] = (1, 2),
    dual_pol: bool = True,
    num_subcarriers: int = 32,
    num_slots: int = 14,
    numerology_mu: int = 1,
    fc_ghz: float = 3.5,
    delay_spread_ns: float = 100.0,
    speed_mps: float = 10.0,
    g_e_max_dbi: float = 8.0,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a 3GPP TR 38.901 3D Dual-Polarized Directional UPA CDL MIMO-OFDM channel tensor.

    Speed denotes horizontal UE motion along azimuth zero (the horizontal panel normal).
    Produces normalized ``h_freq`` of shape ``(B, Nr_tot, Nt_tot, Nsc, T)`` where
    ``Nt_tot = (2 if dual_pol else 1) * tx_panel[0] * tx_panel[1]``.
    """
    if profile not in CDL_PROFILES:
        raise ValueError(f"Unsupported CDL profile '{profile}'. Choose from {sorted(CDL_PROFILES.keys())}.")

    validate_tr38901_carrier(fc_ghz)
    set_global_seed(seed)
    dev = resolve_device(device)
    prof = CDL_PROFILES[profile]
    p3d = CDL_3D_PARAMS[profile]

    num_info = get_nr_numerology(numerology_mu)
    scs_hz = float(num_info["scs_khz"]) * 1e3
    slot_sec = float(num_info["slot_duration_ms"]) * 1e-3

    delays_sec = torch.as_tensor(prof["delays_norm"], device=dev, dtype=torch.float32) * (delay_spread_ns * 1e-9)
    p_lin = torch.pow(10.0, torch.as_tensor(prof["powers_db"], device=dev, dtype=torch.float32) / 10.0)
    p_lin = p_lin / p_lin.sum()
    n_clusters = int(delays_sec.shape[0])
    k_db = float(prof.get("k_db", float("-inf")))
    has_los = math.isfinite(k_db)

    aod0 = torch.as_tensor(prof["aod_deg"], device=dev, dtype=torch.float32)
    aoa0 = torch.as_tensor(prof["aoa_deg"], device=dev, dtype=torch.float32)
    zod0 = torch.as_tensor(p3d["zod_deg"], device=dev, dtype=torch.float32)
    zoa0 = torch.as_tensor(p3d["zoa_deg"], device=dev, dtype=torch.float32)
    if any(angles.shape != delays_sec.shape for angles in (aod0, aoa0, zod0, zoa0)):
        raise ValueError("Every CDL cluster requires one centre angle in each dimension.")

    # TR 38.901 Table 7.5-3, with independent angle coupling per cluster (Step 8).
    offsets = torch.tensor(CDL_RAY_OFFSETS, device=dev)
    n_sub = offsets.numel()

    def ray_angles(centres: torch.Tensor, spread: str, *, shuffle: bool = True) -> torch.Tensor:
        pairing = offsets.expand(n_clusters, -1)
        if shuffle:
            pairing = offsets[torch.rand((n_clusters, n_sub), device=dev).argsort(dim=1)]
        angles = centres[:, None] + pairing * float(p3d[spread])
        if has_los:
            angles[0] = centres[0]
        return angles

    sub_aod = ray_angles(aod0, "c_asd_deg", shuffle=False)
    sub_aoa = ray_angles(aoa0, "c_asa_deg")
    sub_zod = 180 - ((ray_angles(zod0, "c_zsd_deg") % 360) - 180).abs()
    sub_zoa = 180 - ((ray_angles(zoa0, "c_zsa_deg") % 360) - 180).abs()

    tx_nx, tx_ny = max(1, int(tx_panel[0])), max(1, int(tx_panel[1]))
    rx_nx, rx_ny = max(1, int(rx_panel[0])), max(1, int(rx_panel[1]))
    n_tx_el = tx_nx * tx_ny
    n_rx_el = rx_nx * rx_ny

    a_tx = upa_farfield_steering(tx_nx, tx_ny, torch.deg2rad(sub_aod), torch.deg2rad(sub_zod))  # (L, M, N_tx_el)
    a_rx = upa_farfield_steering(rx_nx, rx_ny, torch.deg2rad(sub_aoa), torch.deg2rad(sub_zoa))  # (L, M, N_rx_el)

    # Dual-polarized ±45 deg slant field projections + TR 38.901 Eq. (7.5-28) XPR coupling matrix
    pol_angles = (45.0, -45.0) if dual_pol else (0.0,)
    n_pol = len(pol_angles)
    xpr_lin = 10.0 ** (float(p3d["xpr_db"]) / 10.0)
    sqrt_inv_xpr = 1.0 / math.sqrt(max(xpr_lin, 1e-6))

    tx_fields = [tr38901_dualpol_field_components(sub_zod, sub_aod, slant_deg=ang, g_e_max_dbi=g_e_max_dbi) for ang in pol_angles]
    rx_fields = [tr38901_dualpol_field_components(sub_zoa, sub_aoa, slant_deg=ang, g_e_max_dbi=g_e_max_dbi) for ang in pol_angles]

    # Build random phase polarization coupling tensor (B, L, M, 2, 2)
    phi_pol = torch.rand((batch_size, n_clusters, n_sub, 2, 2), device=dev) * (2.0 * math.pi)
    pol_mat = torch.complex(torch.cos(phi_pol), torch.sin(phi_pol)).to(torch.complex64)
    pol_amp = torch.tensor([[1.0, sqrt_inv_xpr], [sqrt_inv_xpr, 1.0]], device=dev, dtype=torch.float32)
    pol_mat = pol_mat * pol_amp.view(1, 1, 1, 2, 2)

    if has_los:
        # A single specular path has full tap amplitude. The later diffuse-ray
        # sum applies 1/sqrt(M), so compensate that factor on this one entry.
        pol_mat[:, 0] = 0
        phase = torch.rand(batch_size, device=dev) * (2.0 * math.pi)
        pol_mat[:, 0, 0, 0, 0] = torch.polar(torch.full_like(phase, math.sqrt(n_sub)), phase)
        pol_mat[:, 0, 0, 1, 1] = -pol_mat[:, 0, 0, 0, 0]

    # Eq. (7.5-22): ray arrival direction dotted with horizontal UE velocity.
    fd = doppler_max_hz(speed_mps, fc_ghz * 1e9)
    t_grid = torch.arange(num_slots, device=dev, dtype=torch.float32) * slot_sec
    ray_fd = fd * torch.sin(torch.deg2rad(sub_zoa)) * torch.cos(torch.deg2rad(sub_aoa))
    phase_t = 2 * math.pi * ray_fd[:, :, None] * t_grid
    time_response = torch.polar(torch.ones_like(phase_t), phase_t)

    spatial_blocks: list[torch.Tensor] = []
    for q_idx in range(n_pol):
        f_rx_th, f_rx_ph = rx_fields[q_idx]  # (L, M)
        row_blocks: list[torch.Tensor] = []
        for p_idx in range(n_pol):
            f_tx_th, f_tx_ph = tx_fields[p_idx]  # (L, M)
            # Couple (F_rx_th, F_rx_ph) @ pol_mat @ (F_tx_th, F_tx_ph)^T
            c_pq = (
                f_rx_th * pol_mat[..., 0, 0] * f_tx_th
                + f_rx_th * pol_mat[..., 0, 1] * f_tx_ph
                + f_rx_ph * pol_mat[..., 1, 0] * f_tx_th
                + f_rx_ph * pol_mat[..., 1, 1] * f_tx_ph
            )  # (B, L, M)
            ray_sum = (1.0 / math.sqrt(n_sub)) * math.sqrt(n_rx_el * n_tx_el) * torch.einsum(
                "blm,lmn,lmk,lmt->blnkt", c_pq, a_rx, a_tx.conj(), time_response
            )
            row_blocks.append(ray_sum * torch.sqrt(p_lin).view(1, n_clusters, 1, 1, 1))
        spatial_blocks.append(torch.cat(row_blocks, dim=3))

    spatial = torch.cat(spatial_blocks, dim=2)  # (B, L, Nr, Nt, T)
    f_grid = (torch.arange(num_subcarriers, device=dev) - num_subcarriers // 2) * scs_hz
    phase_f = -2 * math.pi * delays_sec[:, None] * f_grid
    frequency_response = torch.polar(torch.ones_like(phase_f), phase_f)
    h_freq = torch.einsum("blnkt,lf->bnkft", spatial, frequency_response)
    # Normalize mean entry power to 1.0 so large-scale pathloss remains strictly orthogonal
    mean_pow = float(torch.mean(h_freq.abs().pow(2)).item())
    if mean_pow > 1e-18:
        h_freq = (h_freq / math.sqrt(mean_pow)).to(torch.complex64)

    delays_ns = delays_sec * 1e9
    rms_ds = float(torch.sqrt(torch.sum(p_lin * delays_ns ** 2) - torch.sum(p_lin * delays_ns) ** 2).item())

    return {
        "h_freq": h_freq,
        "profile": profile,
        "dual_pol": bool(dual_pol),
        "num_tx_total": n_pol * n_tx_el,
        "num_rx_total": n_pol * n_rx_el,
        "xpr_db": float(p3d["xpr_db"]),
        "front_to_back_db": 30.0,
        "rms_delay_spread_ns": rms_ds,
        "mean_channel_power": float(torch.mean(h_freq.abs().pow(2)).item()),
    }


class SpatialConsistencyField:
    """TR 38.901 Clause 7.4.4 / 7.6.3 exponential spatial correlation field for moving UEs & multi-UE grids."""

    def __init__(
        self,
        *,
        scenario: str = "UMa",
        decorr_distance_m: float | None = None,
        seed: int = 42,
    ) -> None:
        self.scenario = scenario
        if decorr_distance_m is not None:
            self.decorr_distance_m = max(0.5, float(decorr_distance_m))
        else:
            key = "InF" if scenario.startswith("InF") else scenario
            self.decorr_distance_m = float(TR38901_DECORR_DIST_M.get(key, 37.0))
        self._rng = np.random.default_rng(seed)
        self._prev_coords: np.ndarray | None = None
        self._prev_z: np.ndarray | None = None

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._prev_coords = None
        self._prev_z = None

    @staticmethod
    def _points(coords_xy: np.ndarray) -> np.ndarray:
        pts = np.asarray(coords_xy, dtype=np.float64)
        if pts.ndim == 1:
            pts = np.column_stack([pts, np.zeros_like(pts)])
        if pts.ndim != 2 or pts.shape[1] not in (2, 3) or not np.isfinite(pts).all():
            raise ValueError("Expected finite 2D or 3D coordinates.")
        return pts[:, :2]

    def _covariance(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.exp(-np.linalg.norm(a[:, None] - b, axis=-1) / self.decorr_distance_m)

    def _draw(self, cov: np.ndarray) -> np.ndarray:
        noise = self._rng.standard_normal(len(cov))
        try:
            return np.linalg.cholesky(cov) @ noise
        except np.linalg.LinAlgError:
            # Conditional or nearly colocated nodes can yield semidefinite covariance.
            values, vectors = np.linalg.eigh((cov + cov.T) / 2)
            return vectors @ (np.sqrt(np.maximum(values, 0)) * noise)

    def sample_grid(self, coords_xy: np.ndarray, *, std: float = 1.0) -> np.ndarray:
        """Draw one exponential Gaussian field, assigning identical values at coincident nodes."""
        nodes, index = np.unique(self._points(coords_xy), axis=0, return_inverse=True)
        return self._draw(self._covariance(nodes, nodes))[index] * float(std)

    def step_positions(
        self,
        coords_xy: np.ndarray,
        *,
        std: float | np.ndarray = 1.0,
    ) -> np.ndarray:
        """Sample the current grid conditional on the preceding grid's shadow field."""
        nodes, index = np.unique(self._points(coords_xy), axis=0, return_inverse=True)
        scales = np.broadcast_to(np.asarray(std, dtype=np.float64), (len(index),))
        if not np.isfinite(scales).all() or np.any(scales < 0):
            raise ValueError("std must contain finite nonnegative values.")
        previous = self._prev_coords
        if previous is None or self._prev_z is None or not len(previous):
            z = self._draw(self._covariance(nodes, nodes))
        else:
            z = np.empty(len(nodes))
            indices = {tuple(point): i for i, point in enumerate(previous)}
            new = []
            for i, point in enumerate(nodes):
                j = indices.get(tuple(point))
                if j is None:
                    new.append(i)
                else:
                    z[i] = self._prev_z[j]
            if new:
                unseen = nodes[new]
                cross = self._covariance(previous, unseen)
                covariance = self._covariance(previous, previous)
                try:
                    weights = np.linalg.solve(covariance, cross)
                except np.linalg.LinAlgError:
                    weights = np.linalg.lstsq(covariance, cross, rcond=None)[0]
                mean = weights.T @ self._prev_z
                z[new] = mean + self._draw(self._covariance(unseen, unseen) - cross.T @ weights)

        self._prev_coords = nodes
        self._prev_z = z
        return z[index] * scales


__all__ = [
    "CDL_3D_PARAMS",
    "TR38901_DECORR_DIST_M",
    "SpatialConsistencyField",
    "generate_tr38901_3d_dualpol_channel",
    "tr38901_antenna_pattern_db",
    "tr38901_dualpol_field_components",
]
