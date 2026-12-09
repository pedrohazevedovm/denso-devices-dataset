"""Bloco A5: Orçamento de Incerteza Monte Carlo em SE(3) para H_gt (domínio retificado)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import AppConfig, UncertaintyConfig
from ..robot.kinematics import invert_se3, matrix_to_row_major_list
from ..utils.logger import logger


def se3_exp_batch(xi_batch: np.ndarray) -> np.ndarray:
    """Mapa exponencial exato vetorizado exp(xi^) de se(3) -> SE(3).

    Args:
        xi_batch: Array (M, 6) com [vx, vy, vz, wx, wy, wz] em metros e radianos.

    Returns:
        Array (M, 4, 4) de transformações homogêneas em SE(3).
    """
    xi = np.asarray(xi_batch, dtype=np.float64)
    if xi.ndim != 2 or xi.shape[1] != 6:
        raise ValueError(f"xi_batch deve ter shape (M, 6), recebido: {xi.shape}")

    m = xi.shape[0]
    v = xi[:, :3]
    w = xi[:, 3:]

    theta = np.linalg.norm(w, axis=1)
    theta2 = theta ** 2

    # Matriz antissimétrica [w]_x de shape (M, 3, 3)
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    zeros = np.zeros(m, dtype=np.float64)
    k_mat = np.stack(
        [
            np.stack([zeros, -wz, wy], axis=-1),
            np.stack([wz, zeros, -wx], axis=-1),
            np.stack([-wy, wx, zeros], axis=-1),
        ],
        axis=-2,
    )
    k2 = k_mat @ k_mat

    small = theta < 1e-8
    safe_theta = np.where(small, 1.0, theta)
    safe_theta2 = safe_theta ** 2
    safe_theta3 = safe_theta2 * safe_theta

    a_coef = np.where(small, 1.0 - theta2 / 6.0, np.sin(safe_theta) / safe_theta)
    b_coef = np.where(small, 0.5 - theta2 / 24.0, (1.0 - np.cos(safe_theta)) / safe_theta2)
    c_coef = np.where(small, 1.0 / 6.0 - theta2 / 120.0, (safe_theta - np.sin(safe_theta)) / safe_theta3)

    eye3 = np.broadcast_to(np.eye(3, dtype=np.float64), (m, 3, 3))
    r_mat = eye3 + a_coef[:, None, None] * k_mat + b_coef[:, None, None] * k2
    v_mat = eye3 + b_coef[:, None, None] * k_mat + c_coef[:, None, None] * k2
    t_vec = (v_mat @ v[:, :, None])[:, :, 0]

    out = np.zeros((m, 4, 4), dtype=np.float64)
    out[:, :3, :3] = r_mat
    out[:, :3, 3] = t_vec
    out[:, 3, 3] = 1.0
    return out


def _invert_se3_batch(mats: np.ndarray) -> np.ndarray:
    """Inversa analítica vetorizada para lote (M, 4, 4) em SE(3)."""
    r_inv = np.swapaxes(mats[:, :3, :3], -1, -2)
    t = mats[:, :3, 3:4]
    t_inv = -(r_inv @ t)
    out = np.zeros_like(mats)
    out[:, :3, :3] = r_inv
    out[:, :3, 3:4] = t_inv
    out[:, 3, 3] = 1.0
    return out


def _rodrigues_rotate_vector_batch(vec: np.ndarray, omega_batch: np.ndarray) -> np.ndarray:
    """Rotaciona um vetor unitário (3,) por um lote de vetores de rotação (M, 3) em radianos."""
    m = omega_batch.shape[0]
    theta = np.linalg.norm(omega_batch, axis=1)
    small = theta < 1e-8
    safe_theta = np.where(small, 1.0, theta)

    k_axis = omega_batch / safe_theta[:, None]
    v_b = np.broadcast_to(vec[None, :], (m, 3))
    cos_t = np.cos(theta)[:, None]
    sin_t = np.sin(theta)[:, None]
    k_cross_v = np.cross(k_axis, v_b)
    k_dot_v = np.sum(k_axis * v_b, axis=1, keepdims=True)
    rotated = v_b * cos_t + k_cross_v * sin_t + k_axis * k_dot_v * (1.0 - cos_t)
    rotated = np.where(small[:, None], v_b + np.cross(omega_batch, v_b), rotated)
    norms = np.linalg.norm(rotated, axis=1, keepdims=True)
    return rotated / np.maximum(norms, 1e-12)


def get_central_roi_80_corners(resolution_px: Tuple[int, int]) -> np.ndarray:
    """Retorna os 4 cantos (x, y) da ROI central de 80% de P0 em pixels: shape (4, 2)."""
    w, h = float(resolution_px[0]), float(resolution_px[1])
    x0, x1 = 0.10 * w, 0.90 * w
    y0, y1 = 0.10 * h, 0.90 * h
    return np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        dtype=np.float64,
    )


def extract_base_plane_in_meters(
    calibration_profile: Dict[str, Any],
) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
    """Extrai (n_base, d_base_m, board_anchor_m) garantindo n_base^T * X_B = d_base_m >= 0."""
    he = calibration_profile.get("hand_eye", {})

    t_b_m = he.get("T_base_to_board_mean")
    if t_b_m is None and he.get("T_base_to_board_mean_mm") is not None:
        arr_mm = np.asarray(he["T_base_to_board_mean_mm"], dtype=np.float64).copy()
        arr_mm[:3, 3] /= 1000.0
        t_b_m = arr_mm

    if t_b_m is not None:
        mat = np.asarray(t_b_m, dtype=np.float64).reshape(4, 4)
        n_base = mat[:3, 2].copy()
        n_norm = float(np.linalg.norm(n_base))
        if n_norm > 1e-12:
            n_base /= n_norm
        anchor_m = mat[:3, 3].copy()
        d_base = float(np.dot(n_base, anchor_m))
        if d_base < 0.0:
            n_base = -n_base
            d_base = -d_base
        return n_base, d_base, anchor_m

    plane_eq = he.get("plane_equation_in_base")
    if plane_eq and "normal" in plane_eq and "distance_m" in plane_eq:
        n_base = np.asarray(plane_eq["normal"], dtype=np.float64).reshape(3)
        n_base = n_base / max(float(np.linalg.norm(n_base)), 1e-12)
        d_base = float(plane_eq["distance_m"])
        if d_base < 0.0:
            n_base = -n_base
            d_base = -d_base
        return n_base, d_base, None

    raise ValueError("calibration_profile não contém T_base_to_board_mean nem plane_equation_in_base.")


def compute_plane_in_cam0(
    t_b_c0_m: np.ndarray,
    n_base: np.ndarray,
    d_base_m: float,
    delta_thickness_m: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Expressa o plano calibrado no referencial C0 com orientação positiva (d1 > 0) e compensação de espessura.

    Equação:
        n_1^T X_{C0} = d_{1,cena}, onde d_{1,cena} = d_{1,charuco} - delta_e,
        com delta_e = e_cena - e_charuco (em metros).
    """
    r_bc0 = t_b_c0_m[:3, :3]
    t_bc0 = t_b_c0_m[:3, 3]

    n1 = r_bc0.T @ n_base
    n1 = n1 / max(float(np.linalg.norm(n1)), 1e-12)
    d1_charuco = float(d_base_m - np.dot(n_base, t_bc0))
    if d1_charuco < 0.0:
        n1 = -n1
        d1_charuco = -d1_charuco

    d1_scene = d1_charuco - float(delta_thickness_m)
    if d1_scene <= 1e-6:
        raise ValueError(
            f"Distância câmera-plano após compensação de espessura resultou não-positiva: "
            f"d1_charuco={d1_charuco:.6f} m, delta_e={delta_thickness_m:.6f} m."
        )
    return n1, d1_scene


def compute_rectified_homography_ref_to_cur(
    k_rect: np.ndarray,
    t_b_f0_m: np.ndarray,
    t_b_fk_m: np.ndarray,
    t_f_c_m: np.ndarray,
    n_base: np.ndarray,
    d_base_m: float,
    delta_thickness_m: float = 0.0,
) -> np.ndarray:
    """Calcula a homografia nominal retificada H_{ref -> cur} (normalizada por H_33 = 1).

    Convenção estrita:
        ^B T_{C0} = ^B T_F(0) * ^F T_C
        ^B T_{Ck} = ^B T_F(k) * ^F T_C
        ^{Ck} T_{C0} = (^B T_{Ck})^{-1} * ^B T_{C0} = [R_21, t_21; 0, 1]
        H_gt ~ K_rect * (R_21 + (t_21 * n_1^T) / d_{1,cena}) * K_rect^{-1}
    """
    k_mat = np.asarray(k_rect, dtype=np.float64).reshape(3, 3)
    k_inv = np.linalg.inv(k_mat)

    t_b_c0 = np.asarray(t_b_f0_m, dtype=np.float64).reshape(4, 4) @ np.asarray(t_f_c_m, dtype=np.float64).reshape(4, 4)
    t_b_ck = np.asarray(t_b_fk_m, dtype=np.float64).reshape(4, 4) @ np.asarray(t_f_c_m, dtype=np.float64).reshape(4, 4)

    t_ck_c0 = invert_se3(t_b_ck) @ t_b_c0
    r_21 = t_ck_c0[:3, :3]
    t_21 = t_ck_c0[:3, 3].reshape(3, 1)

    n1, d1_scene = compute_plane_in_cam0(t_b_c0, n_base, d_base_m, delta_thickness_m=delta_thickness_m)
    euclidean_h = r_21 + (t_21 @ n1.reshape(1, 3)) / d1_scene
    h_gt = k_mat @ euclidean_h @ k_inv
    if abs(float(h_gt[2, 2])) > 1e-12:
        h_gt = h_gt / float(h_gt[2, 2])
    return h_gt


def _resolve_uncertainty_sigmas(
    calibration_profile: Optional[Dict[str, Any]],
    uncertainty_cfg: UncertaintyConfig,
) -> Dict[str, Any]:
    """Extrai desvios-padrão reais da calibração Fase 0 com fallback para UncertaintyConfig."""
    intr = (calibration_profile or {}).get("intrinsics", {})
    std_intr = intr.get("std_deviations_intrinsics") or {}
    val_m = ((calibration_profile or {}).get("hand_eye", {}) or {}).get("validation_metrics", {}) or {}

    def _pos_float(val: Any, fallback: float) -> float:
        try:
            f = float(val)
            return f if (np.isfinite(f) and f > 0.0) else fallback
        except (TypeError, ValueError):
            return fallback

    def_intr = float(uncertainty_cfg.default_intrinsic_sigma_px)
    sigma_fx = _pos_float(std_intr.get("fx"), def_intr)
    sigma_fy = _pos_float(std_intr.get("fy"), def_intr)
    sigma_cx = _pos_float(std_intr.get("cx"), def_intr)
    sigma_cy = _pos_float(std_intr.get("cy"), def_intr)

    # Hand-Eye: dividir RMSE 3D por sqrt(3) para sigma isotrópico por eixo (em metros e radianos)
    he_trans_rmse_mm = _pos_float(
        val_m.get("board_translation_rmse_mm"),
        float(uncertainty_cfg.default_hand_eye_trans_sigma_mm),
    )
    he_rot_rmse_deg = _pos_float(
        val_m.get("board_rotation_rmse_deg"),
        float(uncertainty_cfg.default_hand_eye_rot_sigma_deg),
    )
    sigma_he_t_m = (he_trans_rmse_mm / np.sqrt(3.0)) / 1000.0
    sigma_he_r_rad = np.deg2rad(he_rot_rmse_deg / np.sqrt(3.0))

    # Plano: deriva angular do alvo e incerteza combinada com tolerância de espessura (paquímetro)
    plane_angle_deg = _pos_float(
        val_m.get("board_rotation_rmse_deg"),
        float(uncertainty_cfg.default_plane_angle_sigma_deg),
    )
    sigma_plane_theta_rad = np.deg2rad(plane_angle_deg / np.sqrt(2.0))

    t_std_mm = val_m.get("board_translation_std_mm")
    if isinstance(t_std_mm, list) and len(t_std_mm) == 3:
        plane_dist_sigma_m = float(np.linalg.norm(np.asarray(t_std_mm, dtype=np.float64)) / np.sqrt(3.0)) / 1000.0
        if plane_dist_sigma_m <= 0.0:
            plane_dist_sigma_m = float(uncertainty_cfg.default_plane_dist_sigma_m)
    else:
        plane_dist_sigma_m = float(uncertainty_cfg.default_plane_dist_sigma_m)

    sigma_plate_m = float(uncertainty_cfg.plate_thickness_tolerance_m)
    sigma_d_total_m = float(np.hypot(plane_dist_sigma_m, sigma_plate_m))

    return {
        "sigma_fx": sigma_fx,
        "sigma_fy": sigma_fy,
        "sigma_cx": sigma_cx,
        "sigma_cy": sigma_cy,
        "fix_aspect_ratio": bool(intr.get("fix_aspect_ratio_used", False)),
        "sigma_he_t_m": float(sigma_he_t_m),
        "sigma_he_r_rad": float(sigma_he_r_rad),
        "sigma_rob_t_m": (float(uncertainty_cfg.robot_pos_sigma_mm) / np.sqrt(3.0)) / 1000.0,
        "sigma_rob_r_rad": np.deg2rad(float(uncertainty_cfg.robot_rot_sigma_deg) / np.sqrt(3.0)),
        "sigma_plane_theta_rad": float(sigma_plane_theta_rad),
        "sigma_d_total_m": sigma_d_total_m,
    }


def propagate_homography_uncertainty_mc(
    k_rect: np.ndarray,
    t_b_f0_m: np.ndarray,
    t_b_fk_m: np.ndarray,
    t_f_c_m: np.ndarray,
    n_base: np.ndarray,
    d_base_m: float,
    resolution_px: Tuple[int, int],
    global_homography_valid: bool = True,
    delta_thickness_m: float = 0.0,
    board_anchor_m: Optional[np.ndarray] = None,
    sigmas: Optional[Dict[str, Any]] = None,
    uncertainty_cfg: Optional[UncertaintyConfig] = None,
    calibration_profile: Optional[Dict[str, Any]] = None,
    mc_samples: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Propaga numericamente incertezas via Monte Carlo (M amostras) até os 4 cantos da ROI 80%.

    Retorna explicitamente campos `None` quando `global_homography_valid == False`.
    """
    if not global_homography_valid:
        return {
            "H_ref_to_cur_rectified": None,
            "H_gt_corner_sigma_px": None,
            "H_gt_corner_mean_rmse_px": None,
            "H_gt_corner_p95_px": None,
        }

    cfg = uncertainty_cfg or UncertaintyConfig()
    m = int(mc_samples if mc_samples is not None else cfg.mc_samples)
    rng_seed = int(seed if seed is not None else cfg.mc_seed)
    eff_sigmas = sigmas if sigmas is not None else _resolve_uncertainty_sigmas(calibration_profile, cfg)

    k_mat = np.asarray(k_rect, dtype=np.float64).reshape(3, 3)
    t_f0 = np.asarray(t_b_f0_m, dtype=np.float64).reshape(4, 4)
    t_fk = np.asarray(t_b_fk_m, dtype=np.float64).reshape(4, 4)
    t_fc = np.asarray(t_f_c_m, dtype=np.float64).reshape(4, 4)
    n_b = np.asarray(n_base, dtype=np.float64).reshape(3)
    n_b = n_b / max(float(np.linalg.norm(n_b)), 1e-12)
    d_b = float(d_base_m)

    # Homografia nominal retificada
    h_nom = compute_rectified_homography_ref_to_cur(
        k_rect=k_mat,
        t_b_f0_m=t_f0,
        t_b_fk_m=t_fk,
        t_f_c_m=t_fc,
        n_base=n_b,
        d_base_m=d_b,
        delta_thickness_m=delta_thickness_m,
    )

    roi_corners = get_central_roi_80_corners(resolution_px)  # (4, 2)
    corners_h = np.hstack([roi_corners, np.ones((4, 1), dtype=np.float64)])  # (4, 3)
    proj_nom_h = (h_nom @ corners_h.T).T
    proj_nom = proj_nom_h[:, :2] / proj_nom_h[:, 2:3]  # (4, 2)

    if m <= 0:
        return {
            "H_ref_to_cur_rectified": matrix_to_row_major_list(h_nom),
            "H_gt_corner_sigma_px": [0.0, 0.0, 0.0, 0.0],
            "H_gt_corner_mean_rmse_px": 0.0,
            "H_gt_corner_p95_px": 0.0,
        }

    rng = np.random.default_rng(rng_seed)

    # 1. Perturbação de K_rect
    k_batch = np.broadcast_to(k_mat[None, :, :], (m, 3, 3)).copy()
    if eff_sigmas.get("fix_aspect_ratio", False):
        df = rng.normal(0.0, float(eff_sigmas["sigma_fy"]), size=m)
        k_batch[:, 0, 0] += df
        k_batch[:, 1, 1] += df
    else:
        k_batch[:, 0, 0] += rng.normal(0.0, float(eff_sigmas["sigma_fx"]), size=m)
        k_batch[:, 1, 1] += rng.normal(0.0, float(eff_sigmas["sigma_fy"]), size=m)
    k_batch[:, 0, 2] += rng.normal(0.0, float(eff_sigmas["sigma_cx"]), size=m)
    k_batch[:, 1, 2] += rng.normal(0.0, float(eff_sigmas["sigma_cy"]), size=m)
    k_inv_batch = np.linalg.inv(k_batch)

    # 2. Perturbação de ^F T_C em se(3)
    xi_he = np.zeros((m, 6), dtype=np.float64)
    xi_he[:, :3] = rng.normal(0.0, float(eff_sigmas["sigma_he_t_m"]), size=(m, 3))
    xi_he[:, 3:] = rng.normal(0.0, float(eff_sigmas["sigma_he_r_rad"]), size=(m, 3))
    t_fc_mc = t_fc[None, :, :] @ se3_exp_batch(xi_he)

    # 3. Perturbação de ^B T_F(0) e ^B T_F(k) pela repetibilidade do robô
    xi_f0 = np.zeros((m, 6), dtype=np.float64)
    xi_f0[:, :3] = rng.normal(0.0, float(eff_sigmas["sigma_rob_t_m"]), size=(m, 3))
    xi_f0[:, 3:] = rng.normal(0.0, float(eff_sigmas["sigma_rob_r_rad"]), size=(m, 3))
    t_f0_mc = t_f0[None, :, :] @ se3_exp_batch(xi_f0)

    xi_fk = np.zeros((m, 6), dtype=np.float64)
    xi_fk[:, :3] = rng.normal(0.0, float(eff_sigmas["sigma_rob_t_m"]), size=(m, 3))
    xi_fk[:, 3:] = rng.normal(0.0, float(eff_sigmas["sigma_rob_r_rad"]), size=(m, 3))
    t_fk_mc = t_fk[None, :, :] @ se3_exp_batch(xi_fk)

    t_b_c0_mc = t_f0_mc @ t_fc_mc
    t_b_ck_mc = t_fk_mc @ t_fc_mc
    t_ck_c0_mc = _invert_se3_batch(t_b_ck_mc) @ t_b_c0_mc
    r_21_mc = t_ck_c0_mc[:, :3, :3]
    t_21_mc = t_ck_c0_mc[:, :3, 3:4]  # (M, 3, 1)

    # 4. Perturbação da normal do plano n_base (rotação tangencial) e distância d_base
    helper_axis = np.array([1.0, 0.0, 0.0]) if abs(n_b[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u1 = np.cross(n_b, helper_axis)
    u1 /= max(float(np.linalg.norm(u1)), 1e-12)
    u2 = np.cross(n_b, u1)

    alpha1 = rng.normal(0.0, float(eff_sigmas["sigma_plane_theta_rad"]), size=m)
    alpha2 = rng.normal(0.0, float(eff_sigmas["sigma_plane_theta_rad"]), size=m)
    omega_plane = alpha1[:, None] * u1[None, :] + alpha2[:, None] * u2[None, :]
    n_base_mc = _rodrigues_rotate_vector_batch(n_b, omega_plane)  # (M, 3)

    # Ancorar rotação da normal sobre o plano do tabuleiro (evitando braço de alavanca artificial da origem)
    if board_anchor_m is not None:
        anchor_pt = np.asarray(board_anchor_m, dtype=np.float64).reshape(3)
    else:
        # Interseção do raio óptico de C0 com o plano nominal na base
        t_b_c0_nom = t_f0 @ t_fc
        c0_pos = t_b_c0_nom[:3, 3]
        c0_z = t_b_c0_nom[:3, 2]
        denom = float(np.dot(n_b, c0_z))
        if abs(denom) > 1e-6:
            s_ray = (d_b - float(np.dot(n_b, c0_pos))) / denom
            anchor_pt = c0_pos + s_ray * c0_z
        else:
            anchor_pt = d_b * n_b

    delta_d_mc = rng.normal(0.0, float(eff_sigmas["sigma_d_total_m"]), size=m)
    d_base_mc = np.einsum("ij,j->i", n_base_mc, anchor_pt) + delta_d_mc  # (M,)

    # Expressar plano em C0^{(m)} com d1 > 0 e compensação de espessura
    r_bc0_mc = t_b_c0_mc[:, :3, :3]
    t_bc0_mc = t_b_c0_mc[:, :3, 3]
    n1_mc = np.einsum("mji,mj->mi", r_bc0_mc, n_base_mc)  # R_bc0^T @ n_base
    n1_mc /= np.maximum(np.linalg.norm(n1_mc, axis=1, keepdims=True), 1e-12)
    d1_charuco_mc = d_base_mc - np.einsum("mi,mi->m", n_base_mc, t_bc0_mc)

    neg_mask = d1_charuco_mc < 0.0
    n1_mc = np.where(neg_mask[:, None], -n1_mc, n1_mc)
    d1_charuco_mc = np.where(neg_mask, -d1_charuco_mc, d1_charuco_mc)
    d1_scene_mc = np.maximum(d1_charuco_mc - float(delta_thickness_m), 1e-6)

    # 5. Homografias perturbadas e projeção dos 4 cantos da ROI 80%
    h_eucl_mc = r_21_mc + (t_21_mc @ n1_mc[:, None, :]) / d1_scene_mc[:, None, None]
    h_mc = k_batch @ h_eucl_mc @ k_inv_batch
    h_mc = h_mc / np.where(np.abs(h_mc[:, 2:3, 2:3]) > 1e-12, h_mc[:, 2:3, 2:3], 1.0)

    # Projetar cantos: corners_h (4, 3) -> (M, 4, 3)
    proj_mc_h = np.einsum("mij,kj->mki", h_mc, corners_h)
    proj_mc = proj_mc_h[:, :, :2] / proj_mc_h[:, :, 2:3]  # (M, 4, 2)

    diff_xy = proj_mc - proj_nom[None, :, :]  # (M, 4, 2)
    err_euclid = np.linalg.norm(diff_xy, axis=2)  # (M, 4)

    # Desvio padrão euclidiano 2D por canto: sqrt(Var(dx) + Var(dy))
    ddof = 1 if m > 1 else 0
    corner_sigma_px = np.sqrt(np.var(diff_xy[:, :, 0], axis=0, ddof=ddof) + np.var(diff_xy[:, :, 1], axis=0, ddof=ddof))
    mean_rmse_px = float(np.sqrt(np.mean(err_euclid ** 2)))
    p95_px = float(np.percentile(err_euclid, 95))

    return {
        "H_ref_to_cur_rectified": matrix_to_row_major_list(h_nom),
        "H_gt_corner_sigma_px": [round(float(s), 6) for s in corner_sigma_px],
        "H_gt_corner_mean_rmse_px": round(mean_rmse_px, 6),
        "H_gt_corner_p95_px": round(p95_px, 6),
    }


def _matrix_mm_to_m(mat_4x4: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(mat_4x4, dtype=np.float64).reshape(4, 4).copy()
    arr[:3, 3] /= 1000.0
    return arr


def format_uncertainty_report_markdown(
    session_dir: Path,
    summary_by_scene: Dict[str, Dict[str, Any]],
    mc_samples: int,
    mc_seed: int,
) -> str:
    """Gera `uncertainty_report.md` com mediana, p95 e máximo de incerteza (px) por família P1..P7."""
    lines: List[str] = [
        "# Orçamento de Incerteza Monte Carlo para $H_{gt}$ (`uncertainty.py`)",
        "",
        f"- **Sessão:** `{session_dir.as_posix()}`",
        f"- **Amostras Monte Carlo ($M$):** `{mc_samples}` | **Seed:** `{mc_seed}`",
        "",
    ]

    for sid, s_info in summary_by_scene.items():
        lines.append(f"## Cena `{sid}` (`{s_info.get('scene_category')}`)")
        lines.append("")
        if not s_info.get("global_homography_valid", False):
            lines.append(
                "- `global_homography_valid = false`: cena 3D / violação de planaridade — "
                "`H_ref_to_cur_rectified = null` e `H_gt_corner_sigma_px = null` (não computado)."
            )
            lines.append("")
            continue

        lines.extend([
            f"- **Compensação de espessura ($\\Delta e$):** `{s_info.get('delta_thickness_m', 0.0):.6f} m`",
            "",
            "| Família | N Poses | Mediana RMSE (px) | P95 (px) | Máximo RMSE (px) |",
            "|---|---:|---:|---:|---:|",
        ])
        fam_stats = s_info.get("families", {})
        for fam in ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7"):
            if fam not in fam_stats:
                continue
            st = fam_stats[fam]
            lines.append(
                f"| `{fam}` | {st['count']} | {st['median_rmse_px']:.4f} | "
                f"{st['p95_px']:.4f} | {st['max_rmse_px']:.4f} |"
            )
        lines.append("")

    return "\n".join(lines)


def compute_session_uncertainty(
    session_dir: Path,
    config: Optional[AppConfig] = None,
    calibration_file: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Path]:
    """Executa `--compute-uncertainty --session <dir>`, atualizando metadata/CSV e gerando uncertainty_report.md."""
    root = Path(session_dir)
    meta_path = root / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.json não encontrado na sessão: {meta_path}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    unc_cfg = config.uncertainty if config is not None else UncertaintyConfig()

    # Resolver perfil de calibração
    cal_profile: Optional[Dict[str, Any]] = None
    if calibration_file is not None and Path(calibration_file).exists():
        with open(calibration_file, "r", encoding="utf-8") as cf:
            cal_profile = json.load(cf)
    elif isinstance(meta.get("calibration"), dict) and isinstance(meta["calibration"].get("profile"), dict):
        cal_profile = meta["calibration"]["profile"]
    elif (root / "calibration_profile.json").exists():
        with open(root / "calibration_profile.json", "r", encoding="utf-8") as cf:
            cal_profile = json.load(cf)

    cfg_scenes_map = {s.name: s for s in config.scenes} if config is not None else {}
    charuco_thick_m = float(
        (cal_profile or {}).get(
            "charuco_plate_thickness_m",
            config.calibration.charuco_plate_thickness_m if config is not None else 0.0,
        )
    )

    sigmas = _resolve_uncertainty_sigmas(cal_profile, unc_cfg) if cal_profile else None
    k_rect: Optional[np.ndarray] = None
    t_f_c_m: Optional[np.ndarray] = None
    n_base: Optional[np.ndarray] = None
    d_base_m: Optional[float] = None
    board_anchor_m: Optional[np.ndarray] = None
    resolution_px = (1920, 1080)

    if cal_profile is not None:
        intr = cal_profile.get("intrinsics", {})
        he = cal_profile.get("hand_eye", {})
        k_rect = np.asarray(intr.get("K_rectified") or intr["K"], dtype=np.float64).reshape(3, 3)
        res_raw = cal_profile.get("resolution_px", [1920, 1080])
        resolution_px = (int(res_raw[0]), int(res_raw[1]))
        if "T_tcp_approx_to_camera" in he:
            t_f_c_m = np.asarray(he["T_tcp_approx_to_camera"], dtype=np.float64).reshape(4, 4)
        elif "T_tcp_approx_to_camera_mm" in he:
            t_f_c_m = _matrix_mm_to_m(he["T_tcp_approx_to_camera_mm"])
        elif "T_flange_to_camera" in he:
            t_f_c_m = np.asarray(he["T_flange_to_camera"], dtype=np.float64).reshape(4, 4)
        elif "T_flange_to_camera_mm" in he:
            t_f_c_m = _matrix_mm_to_m(he["T_flange_to_camera_mm"])
        n_base, d_base_m, board_anchor_m = extract_base_plane_in_meters(cal_profile)

    summary_by_scene: Dict[str, Any] = {}
    pair_unc_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for sid, s_data in meta.get("scenes", {}).items():
        cat = s_data.get("scene_category", "planar_core")
        phys = s_data.get("physical_properties") or {}
        if sid in cfg_scenes_map:
            h_valid = bool(cfg_scenes_map[sid].global_homography_valid)
            plate_thick_m = float(cfg_scenes_map[sid].plate_thickness_m)
        elif "global_homography_valid" in phys:
            h_valid = bool(phys["global_homography_valid"])
            plate_thick_m = float(phys.get("plate_thickness_m", 0.0))
        else:
            h_valid = bool(s_data.get("global_homography_valid", cat != "model_violation"))
            plate_thick_m = float(s_data.get("plate_thickness_m", 0.0))

        delta_e = plate_thick_m - charuco_thick_m
        p0_mat_mm = s_data.get("p0_base_matrix_4x4")
        t_b_f0_m = _matrix_mm_to_m(p0_mat_mm) if p0_mat_mm is not None else np.eye(4, dtype=np.float64)

        fam_rmse_lists: Dict[str, List[float]] = {}
        fam_p95_lists: Dict[str, List[float]] = {}

        for pair_idx, pair in enumerate(s_data.get("pairs", [])):
            geom = pair.setdefault("robot_geometry", {})
            pair_id = pair.get("pair_id", "")
            fam = pair.get("pose_family", "P0")

            if (not h_valid) or k_rect is None or t_f_c_m is None or n_base is None or d_base_m is None:
                unc_res = {
                    "H_ref_to_cur_rectified": None,
                    "H_gt_corner_sigma_px": None,
                    "H_gt_corner_mean_rmse_px": None,
                    "H_gt_corner_p95_px": None,
                }
                if not h_valid:
                    geom["homography_gt_from_p0_3x3"] = None
            else:
                pk_mat_mm = geom.get("pose_measured_before_matrix_4x4") or geom.get("target_matrix_4x4")
                t_b_fk_m = _matrix_mm_to_m(pk_mat_mm)
                unc_res = propagate_homography_uncertainty_mc(
                    k_rect=k_rect,
                    t_b_f0_m=t_b_f0_m,
                    t_b_fk_m=t_b_fk_m,
                    t_f_c_m=t_f_c_m,
                    n_base=n_base,
                    d_base_m=d_base_m,
                    resolution_px=resolution_px,
                    global_homography_valid=True,
                    delta_thickness_m=delta_e,
                    board_anchor_m=board_anchor_m,
                    sigmas=sigmas,
                    uncertainty_cfg=unc_cfg,
                    mc_samples=unc_cfg.mc_samples,
                    seed=unc_cfg.mc_seed + pair_idx,
                )
                geom["homography_gt_from_p0_3x3"] = unc_res["H_ref_to_cur_rectified"]
                fam_rmse_lists.setdefault(fam, []).append(float(unc_res["H_gt_corner_mean_rmse_px"]))
                fam_p95_lists.setdefault(fam, []).append(float(unc_res["H_gt_corner_p95_px"]))

            geom.update(unc_res)
            pair_unc_lookup[(sid, pair_id)] = unc_res

        fam_summary: Dict[str, Dict[str, Any]] = {}
        for fam, vals in fam_rmse_lists.items():
            p95_vals = fam_p95_lists.get(fam, vals)
            fam_summary[fam] = {
                "count": len(vals),
                "median_rmse_px": round(float(np.median(vals)), 6),
                "p95_px": round(float(np.percentile(p95_vals, 95)), 6),
                "max_rmse_px": round(float(np.max(vals)), 6),
            }

        summary_by_scene[sid] = {
            "scene_category": cat,
            "global_homography_valid": h_valid,
            "delta_thickness_m": round(delta_e, 6),
            "families": fam_summary,
        }

    meta["uncertainty_summary"] = {
        "mc_samples": unc_cfg.mc_samples,
        "mc_seed": unc_cfg.mc_seed,
        "scenes": summary_by_scene,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # Atualizar frames_metadata.csv caso exista
    csv_path = root / "frames_metadata.csv"
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", newline="") as cf:
            reader = csv.DictReader(cf)
            rows = list(reader)
            fieldnames = list(reader.fieldnames or [])
        for extra_col in ("H_gt_corner_sigma_px", "H_gt_corner_mean_rmse_px", "H_gt_corner_p95_px"):
            if extra_col not in fieldnames:
                fieldnames.append(extra_col)
        for row in rows:
            u = pair_unc_lookup.get((row.get("scene_id", ""), row.get("pair_id", "")))
            if u is not None:
                row["H_gt_corner_sigma_px"] = (
                    json.dumps(u["H_gt_corner_sigma_px"]) if u["H_gt_corner_sigma_px"] is not None else ""
                )
                row["H_gt_corner_mean_rmse_px"] = (
                    u["H_gt_corner_mean_rmse_px"] if u["H_gt_corner_mean_rmse_px"] is not None else ""
                )
                row["H_gt_corner_p95_px"] = (
                    u["H_gt_corner_p95_px"] if u["H_gt_corner_p95_px"] is not None else ""
                )
        with open(csv_path, "w", encoding="utf-8", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    report_path = root / "uncertainty_report.md"
    report_path.write_text(
        format_uncertainty_report_markdown(
            session_dir=root,
            summary_by_scene=summary_by_scene,
            mc_samples=unc_cfg.mc_samples,
            mc_seed=unc_cfg.mc_seed,
        ),
        encoding="utf-8",
    )
    logger.info(f"[Uncertainty] Relatório Monte Carlo salvo em: {report_path.resolve()}")
    return summary_by_scene, report_path
