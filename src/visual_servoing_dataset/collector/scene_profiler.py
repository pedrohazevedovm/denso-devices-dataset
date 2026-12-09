"""Bloco A4: Caracterização objetiva de cenas (8 métricas independentes de detectores/matchers)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.fft import next_fast_len

from ..config import AppConfig, SceneConfig
from ..utils.logger import logger


CONTROLLED_FACTORIAL_PAIRS: List[Tuple[str, str, str]] = [
    ("planar_01", "planar_07", "Textura rica vs. baixa textura / contraste"),
    ("planar_02", "planar_03", "Padrão repetitivo vs. controle não-repetitivo"),
    ("planar_01", "planar_11", "Referência Lambertiana/alta freq. vs. especular/baixa freq."),
]


def extract_central_roi_80(image: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    """Recorta a ROI central de 80%: [0.10*W : 0.90*W, 0.10*H : 0.90*H]."""
    if image is None or image.size == 0:
        raise ValueError("Imagem inválida ou vazia fornecida ao scene_profiler.")

    h, w = int(image.shape[0]), int(image.shape[1])
    x0 = int(round(0.10 * w))
    x1 = int(round(0.90 * w))
    y0 = int(round(0.10 * h))
    y1 = int(round(0.90 * h))

    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Resolução insuficiente para ROI 80%: ({w}x{h}).")

    roi = image[y0:y1, x0:x1]
    bounds = {
        "x0": x0,
        "x1": x1,
        "y0": y0,
        "y1": y1,
        "roi_width": x1 - x0,
        "roi_height": y1 - y0,
        "image_width": w,
        "image_height": h,
    }
    return roi, bounds


def compute_scene_texture_metrics(image: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Calcula as 7 métricas quantitativas de textura/especularidade sobre a ROI central de 80%.

    Independente de detectores/matchers (SIFT, SuperPoint, LightGlue) para evitar circularidade.
    """
    roi_raw, roi_bounds = extract_central_roi_80(image)
    if roi_raw.ndim == 2:
        roi_gray_u8 = roi_raw.astype(np.uint8, copy=False)
        roi_bgr = cv2.cvtColor(roi_gray_u8, cv2.COLOR_GRAY2BGR)
    else:
        roi_bgr = roi_raw[:, :, :3].astype(np.uint8, copy=False)
        roi_gray_u8 = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    roi_gray_f64 = roi_gray_u8.astype(np.float64)
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    roi_h, roi_w = roi_gray_u8.shape

    # 1. Entropia de Shannon (H_I, bits) — 256 bins na ROI
    hist = np.bincount(roi_gray_u8.ravel(), minlength=256).astype(np.float64)
    probs = hist / float(roi_gray_u8.size)
    probs_nz = probs[probs > 0.0]
    shannon_entropy_bits = float(-np.sum(probs_nz * np.log2(probs_nz)))

    # 2. Contraste RMS (C_RMS) em [0, 0.5]
    rms_contrast = float(np.std(roi_gray_f64) / 255.0)

    # 3. Densidade de Cantos Estruturais (rho_corner, cantos/MPx) com parâmetros congelados
    corners = cv2.goodFeaturesToTrack(
        roi_gray_u8,
        maxCorners=0,
        qualityLevel=0.01,
        minDistance=10,
        blockSize=3,
    )
    corners_count = 0 if corners is None else int(len(corners))
    roi_mpx = (roi_h * roi_w) / 1_000_000.0
    corner_density_per_mpx = float(corners_count / max(roi_mpx, 1e-12))

    # 4. Densidade de Bordas (rho_edge) e Razão Borda/Canto (R_EC)
    blurred = cv2.GaussianBlur(roi_gray_u8, (0, 0), sigmaX=1.0, sigmaY=1.0)
    edges = cv2.Canny(blurred, 50, 150)
    edge_density = float(np.count_nonzero(edges) / float(edges.size))
    edge_to_corner_ratio = float(edge_density / (corner_density_per_mpx + 1e-6))

    # 5. Energia de Alta Frequência (E_HF) e Variância do Laplaciano (V_Lap)
    hann_y = np.hanning(roi_h)
    hann_x = np.hanning(roi_w)
    hann_2d = np.outer(hann_y, hann_x)
    zm_windowed = (roi_gray_f64 - float(np.mean(roi_gray_f64))) * hann_2d
    fft_shift = np.fft.fftshift(np.fft.fft2(zm_windowed))
    psd = np.abs(fft_shift) ** 2

    cy, cx = roi_h // 2, roi_w // 2
    yy, xx = np.ogrid[:roi_h, :roi_w]
    radius_grid = np.hypot(yy - cy, xx - cx)
    r_max = min(roi_h, roi_w) / 2.0

    non_dc_mask = radius_grid > 0.0
    hf_mask = radius_grid > (0.15 * r_max)
    total_energy = float(np.sum(psd[non_dc_mask]))
    hf_energy = float(np.sum(psd[hf_mask]))
    high_freq_energy_ratio = float(hf_energy / total_energy) if total_energy > 1e-12 else 0.0

    laplacian_variance = float(np.var(cv2.Laplacian(roi_gray_u8, cv2.CV_64F)))

    # 6. Índice de Repetitividade (rho_rep) via autocorrelação 2D (Wiener-Khinchin com zero-padding >= 2x)
    zm = roi_gray_f64 - float(np.mean(roi_gray_f64))
    pad_h = int(next_fast_len(2 * roi_h))
    pad_w = int(next_fast_len(2 * roi_w))
    fft_pad = np.fft.fft2(zm, s=(pad_h, pad_w))
    ac_raw = np.fft.ifft2(np.abs(fft_pad) ** 2).real
    peak_val = float(ac_raw[0, 0])
    if peak_val <= 1e-12:
        repetitiveness_index = 0.0
    else:
        ac_norm = np.fft.fftshift(ac_raw) / peak_val
        p_cy, p_cx = pad_h // 2, pad_w // 2
        py, px = np.ogrid[:pad_h, :pad_w]
        ac_radius = np.hypot(py - p_cy, px - p_cx)
        central_disc_r = 0.05 * min(roi_h, roi_w)
        outside_disc = ac_radius > central_disc_r
        repetitiveness_index = float(np.max(ac_norm[outside_disc])) if np.any(outside_disc) else 0.0

    # 7. Especularidade Estática (f_sat e I_HL no espaço HSV do OpenCV 0-255)
    saturation_fraction = float(np.mean(roi_gray_u8 >= 250))
    hsv_s = roi_hsv[:, :, 1]
    hsv_v = roi_hsv[:, :, 2]
    highlight_index = float(np.mean((hsv_v >= 230) & (hsv_s <= 38)))

    metrics: Dict[str, Any] = {
        "shannon_entropy_bits": round(shannon_entropy_bits, 6),
        "rms_contrast": round(rms_contrast, 6),
        "corners_count": corners_count,
        "corner_density_per_mpx": round(corner_density_per_mpx, 4),
        "edge_density": round(edge_density, 6),
        "edge_to_corner_ratio": round(edge_to_corner_ratio, 8),
        "high_freq_energy_ratio": round(high_freq_energy_ratio, 6),
        "laplacian_variance": round(laplacian_variance, 4),
        "repetitiveness_index": round(repetitiveness_index, 6),
        "saturation_fraction": round(saturation_fraction, 6),
        "highlight_index": round(highlight_index, 6),
        "non_lambertian_delta_p95": None,
    }
    return metrics, roi_bounds


def compute_non_lambertian_index(
    p0_image_bgr: np.ndarray,
    p4_p5_views: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> Optional[float]:
    """Calcula o índice não-Lambertiano multi-vista (Delta_NL) sobre vistas retificadas de P4 e P5.

    Cada item de `p4_p5_views` é `(image_k_bgr, H_ref_to_cur)` onde `H_ref_to_cur` mapeia P0 -> vista k.
    Projeta cada imagem I_k de volta para P0 via `cv2.warpPerspective(..., WARP_INVERSE_MAP)`,
    restringe à interseção válida dentro da ROI central de 80% e retorna a média do percentil 95
    de |tilde(I)_k - I_0|.
    """
    if p0_image_bgr is None or p0_image_bgr.size == 0 or not p4_p5_views:
        return None

    h, w = int(p0_image_bgr.shape[0]), int(p0_image_bgr.shape[1])
    p0_gray = (
        cv2.cvtColor(p0_image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
        if p0_image_bgr.ndim == 3
        else p0_image_bgr.astype(np.float64)
    )
    _, roi_b = extract_central_roi_80(p0_image_bgr)
    roi_mask = np.zeros((h, w), dtype=bool)
    roi_mask[roi_b["y0"] : roi_b["y1"], roi_b["x0"] : roi_b["x1"]] = True

    ones_mask = np.full((h, w), 255, dtype=np.uint8)
    p95_values: List[float] = []

    for img_k, h_ref_to_cur in p4_p5_views:
        if img_k is None or h_ref_to_cur is None:
            continue
        h_mat = np.asarray(h_ref_to_cur, dtype=np.float64).reshape(3, 3)
        if not np.all(np.isfinite(h_mat)):
            continue
        img_k_gray = (
            cv2.cvtColor(img_k, cv2.COLOR_BGR2GRAY).astype(np.float64)
            if img_k.ndim == 3
            else img_k.astype(np.float64)
        )
        warped_k = cv2.warpPerspective(
            img_k_gray,
            h_mat,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        warped_valid = cv2.warpPerspective(
            ones_mask,
            h_mat,
            (w, h),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        valid_mask = roi_mask & (warped_valid == 255)
        if int(np.count_nonzero(valid_mask)) < 64:
            continue

        abs_diff = np.abs(warped_k[valid_mask] - p0_gray[valid_mask])
        p95_values.append(float(np.percentile(abs_diff, 95)))

    if not p95_values:
        return None
    return round(float(np.mean(p95_values)), 6)


def profile_single_scene(
    scene_id: str,
    image_path: Path,
    output_json_path: Optional[Path] = None,
    is_rectified: Optional[bool] = None,
    physical_properties: Optional[Dict[str, Any]] = None,
    p4_p5_views: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
) -> Tuple[Dict[str, Any], Path]:
    """Executa o perfilamento completo de uma cena e grava `scene.json`."""
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Imagem de referência não encontrada para perfilamento: {img_path}")

    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Falha ao ler imagem com OpenCV: {img_path}")

    if is_rectified is None:
        is_rectified = "rectified" in {part.lower() for part in img_path.parts}

    texture_metrics, roi_bounds = compute_scene_texture_metrics(img_bgr)
    if p4_p5_views:
        texture_metrics["non_lambertian_delta_p95"] = compute_non_lambertian_index(img_bgr, p4_p5_views)

    phys = {
        "scene_category": "planar_core",
        "global_homography_valid": True,
        "plate_thickness_m": 0.0,
        "planarity_deviation_mm": 0.0,
        "volumetric_fraction": 0.0,
    }
    if physical_properties:
        phys.update(physical_properties)

    scene_doc: Dict[str, Any] = {
        "schema_version": "2.0.0",
        "scene_id": scene_id,
        "profiled_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_image": str(img_path.as_posix()),
        "is_rectified": bool(is_rectified),
        "roi_policy": "central_80pct",
        "roi_bounds_px": roi_bounds,
        "texture_metrics": texture_metrics,
        "physical_properties": phys,
    }

    out_path = Path(output_json_path) if output_json_path else (img_path.parent / "scene.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(scene_doc, f, indent=2, ensure_ascii=False)

    logger.info(
        f"[SceneProfiler] '{scene_id}' perfilada (rectified={is_rectified}) | "
        f"H_I={texture_metrics['shannon_entropy_bits']:.2f} bits | "
        f"C_RMS={texture_metrics['rms_contrast']:.3f} | "
        f"rho_corner={texture_metrics['corner_density_per_mpx']:.1f}/MPx | "
        f"rho_rep={texture_metrics['repetitiveness_index']:.3f} | "
        f"E_HF={texture_metrics['high_freq_energy_ratio']:.3f} | "
        f"salvo em {out_path}"
    )
    return scene_doc, out_path


def _find_canonical_p0_image(scene_dir: Path) -> Tuple[Optional[Path], bool]:
    """Localiza a imagem canônica de P0 (priorizando rectified/manual_calibrado, fallback bruta)."""
    for cam_dir in sorted(scene_dir.iterdir()):
        if not cam_dir.is_dir():
            continue
        rect_p0 = cam_dir / "rectified" / "manual_calibrado" / "p0_reference_start.jpg"
        if rect_p0.exists():
            return rect_p0, True
        raw_p0 = cam_dir / "manual_calibrado" / "p0_reference_start.jpg"
        if raw_p0.exists():
            return raw_p0, False
        rect_auto = cam_dir / "rectified" / "auto" / "p0_reference_start.jpg"
        if rect_auto.exists():
            return rect_auto, True
        raw_auto = cam_dir / "auto" / "p0_reference_start.jpg"
        if raw_auto.exists():
            return raw_auto, False
    return None, False


def _collect_p4_p5_views_from_metadata(
    scene_meta: Dict[str, Any],
    dataset_dir: Path,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Extrai vistas retificadas `manual_calibrado` de P4 e P5 com H_gt para calcular Delta_NL."""
    views: List[Tuple[np.ndarray, np.ndarray]] = []
    for pair in scene_meta.get("pairs", []):
        if pair.get("pose_family") not in ("P4", "P5"):
            continue
        geom = pair.get("robot_geometry", {})
        h_raw = geom.get("H_ref_to_cur_rectified") or geom.get("homography_gt_from_p0_3x3")
        if h_raw is None:
            continue
        captures = pair.get("captures", {})
        for _, modes in captures.items():
            man = modes.get("manual_calibrado")
            if not man:
                continue
            rel = man.get("rectified_relative_path")
            if not rel:
                continue
            img_p = dataset_dir / rel
            if not img_p.exists():
                continue
            img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            if img is not None:
                views.append((img, np.asarray(h_raw, dtype=np.float64)))
            break
    return views


def format_scene_profile_report_markdown(
    profiles: Dict[str, Dict[str, Any]],
    dataset_dir: Optional[Path] = None,
) -> str:
    """Gera `scene_profile_report.md` com tabela comparativa e verificação de pares fatoriais controlados."""
    lines: List[str] = [
        "# Relatório de Caracterização Objetiva de Cenas (`scene_profiler.py`)",
        "",
        f"- **Diretório:** `{dataset_dir.as_posix() if dataset_dir else 'N/A'}`",
        f"- **Total de cenas perfiladas:** `{len(profiles)}`",
        "- **Política canônica:** ROI central de 80% sobre $P_0$ (`manual_calibrado`, retificada quando disponível).",
        "",
        "## 1. Tabela Comparativa de Métricas por Cena",
        "",
        "| Cena | Categoria | $H_{gt}$ Válida | Retif. | $H_I$ (bits) | $C_{\\text{RMS}}$ | $\\rho_{\\text{corner}}$ (/MPx) | $\\rho_{\\text{edge}}$ | $R_{\\text{EC}}$ | $E_{\\text{HF}}$ | $V_{\\text{Lap}}$ | $\\rho_{\\text{rep}}$ | $f_{\\text{sat}}$ | $I_{\\text{HL}}$ | $\\Delta_{\\text{NL}}$ |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for sid, doc in profiles.items():
        tm = doc.get("texture_metrics", {})
        pp = doc.get("physical_properties", {})
        delta_nl = tm.get("non_lambertian_delta_p95")
        delta_str = f"{delta_nl:.2f}" if delta_nl is not None else "null"
        lines.append(
            f"| `{sid}` | `{pp.get('scene_category')}` | "
            f"{'sim' if pp.get('global_homography_valid') else 'não'} | "
            f"{'sim' if doc.get('is_rectified') else 'não'} | "
            f"{tm.get('shannon_entropy_bits', 0.0):.3f} | "
            f"{tm.get('rms_contrast', 0.0):.4f} | "
            f"{tm.get('corner_density_per_mpx', 0.0):.1f} | "
            f"{tm.get('edge_density', 0.0):.4f} | "
            f"{tm.get('edge_to_corner_ratio', 0.0):.2e} | "
            f"{tm.get('high_freq_energy_ratio', 0.0):.4f} | "
            f"{tm.get('laplacian_variance', 0.0):.1f} | "
            f"{tm.get('repetitiveness_index', 0.0):.4f} | "
            f"{tm.get('saturation_fraction', 0.0):.4f} | "
            f"{tm.get('highlight_index', 0.0):.4f} | "
            f"{delta_str} |"
        )

    lines.extend([
        "",
        "## 2. Verificação Automática de Pares Fatoriais Controlados",
        "",
    ])

    found_any_pair = False
    for sid_a, sid_b, pair_desc in CONTROLLED_FACTORIAL_PAIRS:
        if sid_a in profiles and sid_b in profiles:
            found_any_pair = True
            ta = profiles[sid_a]["texture_metrics"]
            tb = profiles[sid_b]["texture_metrics"]
            dh = ta["shannon_entropy_bits"] - tb["shannon_entropy_bits"]
            corner_ratio = ta["corner_density_per_mpx"] / max(tb["corner_density_per_mpx"], 1e-6)
            rep_diff = tb["repetitiveness_index"] - ta["repetitiveness_index"]
            ehf_ratio = ta["high_freq_energy_ratio"] / max(tb["high_freq_energy_ratio"], 1e-6)
            hl_diff = tb["highlight_index"] - ta["highlight_index"]

            lines.extend([
                f"### Par `{sid_a}` vs. `{sid_b}` ({pair_desc})",
                "",
                f"- $\\Delta H_I$ (`{sid_a} - {sid_b}`): `{dh:+.3f}` bits",
                f"- Razão $\\rho_{{\\text{{corner}}}}$ (`{sid_a} / {sid_b}`): `{corner_ratio:.2f}x`",
                f"- $\\Delta \\rho_{{\\text{{rep}}}}$ (`{sid_b} - {sid_a}`): `{rep_diff:+.4f}`",
                f"- Razão $E_{{\\text{{HF}}}}$ (`{sid_a} / {sid_b}`): `{ehf_ratio:.2f}x`",
                f"- $\\Delta I_{{\\text{{HL}}}}$ (`{sid_b} - {sid_a}`): `{hl_diff:+.4f}`",
                "",
            ])

    if not found_any_pair:
        lines.append(
            "_Nenhum dos pares fatoriais controlados (`planar_01`/`planar_07`, `planar_02`/`planar_03`, "
            "`planar_01`/`planar_11`) foi encontrado simultaneamente neste diretório._"
        )
        lines.append("")

    return "\n".join(lines)


def profile_dataset_directory(
    dataset_dir: Path,
    config: Optional[AppConfig] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Path]:
    """Executa `--profile-dataset` sobre todas as cenas de um diretório de dataset."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Diretório de dataset não encontrado: {root}")

    metadata_scenes: Dict[str, Any] = {}
    meta_file = root / "metadata.json"
    if meta_file.exists():
        with open(meta_file, "r", encoding="utf-8") as f:
            metadata_scenes = json.load(f).get("scenes", {})

    cfg_scenes_map: Dict[str, SceneConfig] = (
        {s.name: s for s in config.scenes} if config is not None else {}
    )

    candidate_scene_ids: List[str] = []
    if metadata_scenes:
        candidate_scene_ids.extend(metadata_scenes.keys())
    for child in sorted(root.iterdir()):
        if child.is_dir() and child.name not in ("calibrations", "_test_captures"):
            if child.name not in candidate_scene_ids:
                candidate_scene_ids.append(child.name)

    profiles: Dict[str, Dict[str, Any]] = {}
    for sid in candidate_scene_ids:
        scene_dir = root / sid
        if not scene_dir.is_dir():
            continue

        p0_path, is_rect = _find_canonical_p0_image(scene_dir)
        if p0_path is None:
            logger.warning(f"[SceneProfiler] Nenhuma imagem P0 encontrada em '{scene_dir}'. Pulando cena.")
            continue

        s_meta = metadata_scenes.get(sid, {})
        phys: Dict[str, Any] = {}
        if sid in cfg_scenes_map:
            phys.update(cfg_scenes_map[sid].physical_properties_dict())
        elif isinstance(s_meta.get("physical_properties"), dict):
            phys.update(s_meta["physical_properties"])
        elif s_meta:
            cat = s_meta.get("scene_category", "planar_core")
            phys = {
                "scene_category": cat,
                "global_homography_valid": bool(s_meta.get("global_homography_valid", cat != "model_violation")),
                "plate_thickness_m": float(s_meta.get("plate_thickness_m", 0.0)),
                "planarity_deviation_mm": float(s_meta.get("planarity_deviation_mm", 0.0)),
                "volumetric_fraction": float(s_meta.get("volumetric_fraction", 0.0)),
            }

        p4_p5_views = (
            _collect_p4_p5_views_from_metadata(s_meta, root)
            if (s_meta and phys.get("global_homography_valid", True))
            else []
        )

        scene_doc, _ = profile_single_scene(
            scene_id=sid,
            image_path=p0_path,
            output_json_path=scene_dir / "scene.json",
            is_rectified=is_rect,
            physical_properties=phys,
            p4_p5_views=p4_p5_views,
        )
        profiles[sid] = scene_doc

    report_path = root / "scene_profile_report.md"
    report_path.write_text(
        format_scene_profile_report_markdown(profiles, dataset_dir=root),
        encoding="utf-8",
    )
    logger.info(f"[SceneProfiler] Relatório consolidado salvo em: {report_path.resolve()}")
    return profiles, report_path
