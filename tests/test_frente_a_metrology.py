"""Testes automatizados da Frente A (P0): Blocos A1 (Sincronismo), A2 (Fase 0), A3 (Térmico), A4 (Scene Profiler) e A5 (Incerteza MC)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any, Dict, List
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.visual_servoing_dataset.calibration.calibration_generator import (
    CharucoBoardSpec,
    SphericalDomeGenerator,
    compute_focal_plane_distance_mm,
    resolve_dome_radius_for_focus,
)
from src.visual_servoing_dataset.calibration.calibration_manager import CalibrationManager
from src.visual_servoing_dataset.calibration.calibration_solver import (
    CharucoCalibrationSolver,
    CharucoFrameDetection,
    format_calibration_report_markdown,
)
from src.visual_servoing_dataset.calibration.uncertainty import (
    compute_rectified_homography_ref_to_cur,
    compute_session_uncertainty,
    propagate_homography_uncertainty_mc,
)
from src.visual_servoing_dataset.collector.dataset_collector import DatasetCollector
from src.visual_servoing_dataset.collector.scene_profiler import (
    compute_non_lambertian_index,
    compute_scene_texture_metrics,
    profile_dataset_directory,
    profile_single_scene,
)
from src.visual_servoing_dataset.config import (
    AppConfig,
    BasePose,
    CalibrationConfig,
    DatasetConfig,
    Pose,
    PoseSamplingConfig,
    RobotConfig,
    SceneConfig,
    SmartphoneConfig,
    TCPOffset,
    ThermalConfig,
    UncertaintyConfig,
)
from src.visual_servoing_dataset.robot.kinematics import invert_se3, pose_to_matrix
from src.visual_servoing_dataset.smartphone.phone_controller import SmartphoneController
from src.visual_servoing_dataset.smartphone.thermal_manager import (
    ThermalManager,
    extract_thermal_from_dict,
    parse_adb_dumpsys_battery,
)


def _encode_dummy_jpeg(width: int = 320, height: int = 240) -> bytes:
    img = np.full((height, width, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return bytes(buf.tobytes())


class _FakeResponse:
    def __init__(self, status_code: int = 200, content: bytes = b"", headers: Dict[str, str] | None = None, json_data: Any = None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}
        self._json_data = json_data
        self.text = json.dumps(json_data) if json_data is not None else ""

    def json(self) -> Any:
        if self._json_data is None:
            raise ValueError("No JSON payload")
        return self._json_data


# ==============================================================================
# BLOCO A1: Sincronismo Ativo (Buffer Flush + Barreira de Convergência + Timeout)
# ==============================================================================
def test_a1_buffer_flush_and_convergence_barrier_achieves_100pct_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Simula 2 frames com lens_state=1 e 1 frame residual 'auto' antes de estabilizar em lens_state=0."""
    jpeg_bytes = _encode_dummy_jpeg()
    target_focus = 3.68
    target_iso = 800
    target_exp_ns = 16_000_000

    # Sequência de respostas de GET /capture após POST /config manual_calibrado:
    # 1 e 2: descartados pelo buffer flush (lens_state=1)
    # 3: frame residual com parâmetros antigos do modo auto (rejeitado na barreira ativa -> retry)
    # 4: frame estabilizado em manual_calibrado com lens_state=0 (aceito!)
    capture_sequence = [
        {
            "sensor_exposure_time": 12_000_000,
            "sensor_sensitivity": 500,
            "sensor_timestamp": 1001,
            "lens_focus_distance": 2.90,
            "lens_state": 1,
            "control_ae_mode": 1,
            "control_af_mode": 4,
            "control_awb_mode": 1,
            "lens_optical_stabilization_mode": 1,
            "control_video_stabilization_mode": 1,
        },
        {
            "sensor_exposure_time": target_exp_ns,
            "sensor_sensitivity": target_iso,
            "sensor_timestamp": 1002,
            "lens_focus_distance": 3.20,
            "lens_state": 1,
            "control_ae_mode": 0,
            "control_af_mode": 0,
            "control_awb_mode": 0,
            "lens_optical_stabilization_mode": 0,
            "control_video_stabilization_mode": 0,
        },
        {
            # Frame antigo ainda em modo auto (parâmetros e modos 3A divergentes)
            "sensor_exposure_time": 10_000_000,
            "sensor_sensitivity": 400,
            "sensor_timestamp": 1003,
            "lens_focus_distance": 2.50,
            "lens_state": 0,
            "control_ae_mode": 1,
            "control_af_mode": 4,
            "control_awb_mode": 1,
            "lens_optical_stabilization_mode": 1,
            "control_video_stabilization_mode": 0,
        },
        {
            # Frame finalmente convergido em manual_calibrado
            "sensor_exposure_time": target_exp_ns,
            "sensor_sensitivity": target_iso,
            "sensor_timestamp": 1004,
            "lens_focus_distance": target_focus,
            "lens_state": 0,
            "control_ae_mode": 0,
            "control_af_mode": 0,
            "control_awb_mode": 0,
            "lens_optical_stabilization_mode": 0,
            "control_video_stabilization_mode": 0,
        },
    ]
    call_idx = {"get": 0}

    def fake_post(url: str, json: Dict[str, Any] | None = None, timeout: float = 3.0) -> _FakeResponse:
        return _FakeResponse(
            status_code=200,
            json_data={"status": "success", "applied_settings": dict(json or {})},
        )

    def fake_get(url: str, timeout: float = 3.0) -> _FakeResponse:
        if url.endswith("/status"):
            return _FakeResponse(status_code=200, json_data={"device_model": "MockPhone", "android_version": "15"})
        meta = capture_sequence[min(call_idx["get"], len(capture_sequence) - 1)]
        call_idx["get"] += 1
        return _FakeResponse(
            status_code=200,
            content=jpeg_bytes,
            headers={"X-Camera-Metadata": json.dumps(meta)},
        )

    cfg = SmartphoneConfig(
        ips=["127.0.0.1"],
        manual_settle_sec=0.0,
        auto_3a_settle_sec=0.0,
        transition_flush_frames=2,
        max_convergence_retries=8,
        retry_delay_sec=0.0,
        focus_tolerance_diopters=0.05,
        focus_tolerance_pct=2.0,
        iso_tolerance=0,
        exposure_tolerance_pct=1.0,
    )
    cfg.presets["manual_calibrado"].update({
        "focus_distance": target_focus,
        "iso": target_iso,
        "exposure_time_ns": target_exp_ns,
        "ois_enabled": False,
        "eis_enabled": False,
    })

    ctrl = SmartphoneController(cfg, dry_run=False)
    monkeypatch.setattr(ctrl.session, "post", fake_post)
    monkeypatch.setattr(ctrl.session, "get", fake_get)

    assert ctrl.connect() is True
    assert ctrl.apply_preset("manual_calibrado", device_id="127.0.0.1") is True

    saved = ctrl.capture_and_save_photo("127.0.0.1", tmp_path, "p0_reference_start.jpg")
    assert saved is not None and saved.exists()
    assert call_idx["get"] == 4  # 2 flush + 1 retry (auto residual) + 1 convergido

    meta = ctrl.get_last_telemetry("127.0.0.1")
    trans = ctrl.get_last_transition_telemetry("127.0.0.1")
    assert meta is not None
    assert meta["lens_state"] == 0
    assert meta["sensor_sensitivity"] == target_iso
    assert meta["lens_focus_distance"] == pytest.approx(target_focus)
    assert trans["flush_frames_discarded"] == 2
    assert trans["convergence_retries"] == 1
    assert trans["audit_passed"] is True
    assert trans["quality_flags"] == []


def test_a1_convergence_timeout_flags_frame_without_marking_compliant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Se lens_state permanecer 1 até max_convergence_retries, registra CONVERGENCE_TIMEOUT e audit_passed=False."""
    jpeg_bytes = _encode_dummy_jpeg()
    moving_meta = {
        "sensor_exposure_time": 16_000_000,
        "sensor_sensitivity": 800,
        "sensor_timestamp": 2001,
        "lens_focus_distance": 3.68,
        "lens_state": 1,
        "control_ae_mode": 0,
        "control_af_mode": 0,
        "control_awb_mode": 0,
        "lens_optical_stabilization_mode": 0,
        "control_video_stabilization_mode": 0,
    }

    def fake_post(url: str, json: Dict[str, Any] | None = None, timeout: float = 3.0) -> _FakeResponse:
        return _FakeResponse(status_code=200, json_data={"status": "success", "applied_settings": dict(json or {})})

    def fake_get(url: str, timeout: float = 3.0) -> _FakeResponse:
        if url.endswith("/status"):
            return _FakeResponse(status_code=200, json_data={"device_model": "MockPhone"})
        return _FakeResponse(
            status_code=200,
            content=jpeg_bytes,
            headers={"X-Camera-Metadata": json.dumps(moving_meta)},
        )

    cfg = SmartphoneConfig(
        ips=["127.0.0.1"],
        manual_settle_sec=0.0,
        transition_flush_frames=2,
        max_convergence_retries=3,
        retry_delay_sec=0.0,
    )
    cfg.presets["manual_calibrado"].update({
        "focus_distance": 3.68,
        "iso": 800,
        "exposure_time_ns": 16_000_000,
    })

    ctrl = SmartphoneController(cfg, dry_run=False)
    monkeypatch.setattr(ctrl.session, "post", fake_post)
    monkeypatch.setattr(ctrl.session, "get", fake_get)
    assert ctrl.connect() is True

    ctrl.apply_preset("manual_calibrado", device_id="127.0.0.1")
    trans = ctrl.get_last_transition_telemetry("127.0.0.1")
    assert trans["flush_frames_discarded"] == 2
    assert trans["convergence_retries"] == 2  # 3 tentativas => 2 retries após tentativa inicial
    assert trans["audit_passed"] is False
    assert "CONVERGENCE_TIMEOUT" in trans["quality_flags"]


def test_a1_capture_order_mode_alternating_and_manual_first(tmp_path: Path):
    """Valida suporte a capture_order_mode ('manual_first' e 'alternating') no DatasetCollector."""
    for mode, expected_first, expected_second in (
        ("manual_first", ["manual_calibrado", "auto"], ["manual_calibrado", "auto"]),
        ("alternating", ["auto", "manual_calibrado"], ["manual_calibrado", "auto"]),
    ):
        out_dir = tmp_path / f"order_{mode}"
        cfg = AppConfig(
            dry_run=True,
            smartphone=SmartphoneConfig(ips=["192.168.155.44"], capture_order_mode=mode),
            sampling=PoseSamplingConfig(isolated_fractions=[-1.0, 1.0], lhs_samples=2),
            scenes=[SceneConfig(name="s1", scene_category="rich_texture")],
            dataset=DatasetConfig(output_dir=str(out_dir)),
        )
        collector = DatasetCollector(cfg)
        assert collector.run(skip_warmup=True) is True
        meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
        pairs = meta["scenes"]["s1"]["pairs"]
        assert pairs[0]["capture_order_used"] == expected_first
        assert pairs[1]["capture_order_used"] == expected_second
        assert meta["camera_info"]["capture_order_mode"] == mode


# ==============================================================================
# BLOCO A2: Rigor Metrológico da Fase 0 (d0 focal, calibrateCameraExtended, Gate 2)
# ==============================================================================
def test_a2_focal_dome_alignment_and_calibrate_camera_extended_gate2(tmp_path: Path):
    """Valida alinhamento d0=1000/D, calibrateCameraExtended, CALIB_FIX_ASPECT_RATIO e Gate 2."""
    # 1. Alinhamento focal por dioptria (3.68 D => 271.7391 mm)
    assert compute_focal_plane_distance_mm(3.68) == pytest.approx(271.7391, abs=1e-3)
    eff_d0, info_align = resolve_dome_radius_for_focus(
        configured_d0_mm=240.0,
        focus_distance_diopters=3.68,
        align_dome_radius_to_focus=True,
        mismatch_warn_mm=20.0,
    )
    assert info_align["mismatch_warning"] is True
    assert info_align["adjusted"] is True
    assert eff_d0 == pytest.approx(271.7391, abs=1e-3)

    eff_d0_no_adj, info_no_adj = resolve_dome_radius_for_focus(
        configured_d0_mm=240.0,
        focus_distance_diopters=3.68,
        align_dome_radius_to_focus=False,
        mismatch_warn_mm=20.0,
    )
    assert info_no_adj["mismatch_warning"] is True
    assert info_no_adj["adjusted"] is False
    assert eff_d0_no_adj == pytest.approx(240.0)

    # 2. calibrateCameraExtended + CALIB_FIX_ASPECT_RATIO + stdDeviationsIntrinsics + Gate 2
    p0 = Pose(440.0, 60.0, 585.0, 16.0, -22.0, 150.0, 1)
    spec = CharucoBoardSpec(squares_x=7, squares_y=5, square_length_m=0.030, marker_length_m=0.022)
    dome_gen = SphericalDomeGenerator(d0_mm=350.0, euler_convention="xyz")
    dome_poses, t_b_pivot = dome_gen.generate_dome_poses(p0)

    resolution_px = (1920, 1080)
    k_gt = np.array([[1450.0, 0.0, 960.0], [0.0, 1450.0, 540.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d_gt = np.array([-0.04, 0.11, -0.0002, 0.0003, -0.05], dtype=np.float64)
    t_tc_gt = np.eye(4, dtype=np.float64)
    t_tc_gt[:3, :3] = Rotation.from_euler("xyz", [1.0, -0.8, 2.0], degrees=True).as_matrix()
    t_tc_gt[:3, 3] = [3.0, -2.0, 5.0]
    board_shift = np.eye(4, dtype=np.float64)
    board_shift[:3, 3] = [-spec.board_width_mm / 2.0, -spec.board_height_mm / 2.0, 0.0]
    t_b_board_gt = t_b_pivot @ board_shift

    solver_ok = CharucoCalibrationSolver(
        spec,
        fix_aspect_ratio=True,
        max_view_rmse_px=1.5,
        max_accepted_reprojection_rmse_px=0.60,
        max_accepted_hand_eye_rmse_mm=4.5,
    )
    rng = np.random.default_rng(7)
    obj_pts_mm = solver_ok.board_corners_3d_mm
    all_ids = np.arange(len(obj_pts_mm), dtype=np.int32)

    dets_clean: List[CharucoFrameDetection] = []
    dets_noisy: List[CharucoFrameDetection] = []
    for dp in dome_poses:
        t_b_tk = np.asarray(dp.target_matrix_4x4, dtype=np.float64)
        t_ck_m = invert_se3(t_b_tk @ t_tc_gt) @ t_b_board_gt
        rvec, _ = cv2.Rodrigues(t_ck_m[:3, :3])
        tvec = t_ck_m[:3, 3].reshape(3, 1)
        pts_2d, _ = cv2.projectPoints(obj_pts_mm.reshape(-1, 1, 3), rvec, tvec, k_gt, d_gt)
        pts_clean = pts_2d.reshape(-1, 2) + rng.normal(0.0, 0.10, size=(len(all_ids), 2))
        pts_bad = pts_2d.reshape(-1, 2) + rng.normal(0.0, 1.80, size=(len(all_ids), 2))

        dets_clean.append(
            CharucoFrameDetection(
                pose_id=dp.pose_id,
                valid=True,
                corners_count=len(all_ids),
                charuco_corners_2d=pts_clean,
                charuco_ids=all_ids,
                object_points_3d_mm=obj_pts_mm,
                t_base_to_tcp_mm=t_b_tk,
                lens_state=0,
                inter_capture_drift_mm=0.001,
            )
        )
        dets_noisy.append(
            CharucoFrameDetection(
                pose_id=dp.pose_id,
                valid=True,
                corners_count=len(all_ids),
                charuco_corners_2d=pts_bad,
                charuco_ids=all_ids,
                object_points_3d_mm=obj_pts_mm,
                t_base_to_tcp_mm=t_b_tk,
                lens_state=0,
                inter_capture_drift_mm=0.002,
            )
        )

    sol_ok = solver_ok.solve_from_detections(dets_clean, resolution_px=resolution_px)
    assert sol_ok.fix_aspect_ratio_used is True
    assert sol_ok.k_matrix[0, 0] == pytest.approx(sol_ok.k_matrix[1, 1], rel=1e-6)
    assert sol_ok.unconstrained_fx_fy_ratio is not None
    assert 0.98 < sol_ok.unconstrained_fx_fy_ratio < 1.02
    assert len(sol_ok.per_view_diagnostics) == 24
    assert all(k in sol_ok.std_deviations_intrinsics for k in ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"))
    assert sol_ok.std_deviations_intrinsics["fx"] > 0.0
    assert sol_ok.gate_2_status["passed"] is True
    assert sol_ok.gate_2_status["reasons"] == []

    # Cenário com ruído alto deve reprovar Gate 2 e marcar outliers
    sol_bad = solver_ok.solve_from_detections(dets_noisy, resolution_px=resolution_px)
    assert sol_bad.gate_2_status["passed"] is False
    assert len(sol_bad.gate_2_status["reasons"]) >= 1
    assert any(v["is_outlier"] for v in sol_bad.per_view_diagnostics)

    # Validar geração de calibration_report.md via CalibrationManager dry-run
    cal_dir = tmp_path / "calibrations_a2"
    cfg = AppConfig(
        dry_run=True,
        calibration=CalibrationConfig(
            calibration_id="calib_a2_test",
            output_dir=str(cal_dir),
            d0_mm=350.0,
            align_dome_radius_to_focus=True,
            fix_aspect_ratio=True,
        ),
    )
    prof_doc, _ = CalibrationManager(cfg).run_calibration(skip_warmup=True)
    report_md = cal_dir / "calib_a2_test" / "calibration_report.md"
    assert report_md.exists()
    md_text = report_md.read_text(encoding="utf-8")
    assert "Ranking das 5 Piores Vistas" in md_text
    assert prof_doc.gate_2_status is not None
    assert prof_doc.gate_2_status["passed"] is True
    assert len(prof_doc.per_view_diagnostics) == 24
    assert "Relatório Metrológico da Fase 0" in format_calibration_report_markdown(prof_doc.to_dict())


# ==============================================================================
# BLOCO A3: Controle Térmico (Parser /status + ADB fallback + --skip-warmup / --dry-run)
# ==============================================================================
def test_a3_thermal_parsers_adb_fallback_and_warmup_bypass(monkeypatch: pytest.MonkeyPatch):
    """Valida parser de temperatura/bateria (/status, ADB fallback, falha silenciosa, --skip-warmup e --dry-run)."""
    # 1. Parser de /status e X-Camera-Metadata
    t1, b1 = extract_thermal_from_dict({"device_temp_c": 36.4, "battery_level_pct": 88})
    assert t1 == pytest.approx(36.4)
    assert b1 == 88

    t2, b2 = extract_thermal_from_dict({"temperature": 352, "level": 79})
    assert t2 == pytest.approx(35.2)
    assert b2 == 79

    # 2. Parser de saída real do `adb shell dumpsys battery`
    dumpsys_sample = (
        "Current Battery Service state:\n"
        "  AC powered: false\n"
        "  USB powered: true\n"
        "  level: 84\n"
        "  scale: 100\n"
        "  voltage: 4120\n"
        "  temperature: 348\n"
    )
    adb_t, adb_b = parse_adb_dumpsys_battery(dumpsys_sample)
    assert adb_t == pytest.approx(34.8)
    assert adb_b == 84

    # 3. Mock de subprocess.run para fallback ADB no ThermalManager
    thermal_mgr = ThermalManager(ThermalConfig(read_telemetry_via_adb=True), dry_run=False)
    fake_phone = MagicMock()
    fake_phone.get_device_status.return_value = {"status": "online"}  # Sem temp/bateria no /status

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(args=a[0], returncode=0, stdout=dumpsys_sample, stderr=""),
    )
    tel = thermal_mgr.sample_telemetry(phone=fake_phone, device_id="127.0.0.1")
    assert tel["device_temp_c"] == pytest.approx(34.8)
    assert tel["battery_level_pct"] == 84
    assert tel["telemetry_source"] == "adb_dumpsys"

    # 4. Se ADB não existir, deve retornar None sem lançar exceção
    def raise_not_found(*a, **kw):
        raise FileNotFoundError("adb not found")

    monkeypatch.setattr(subprocess, "run", raise_not_found)
    tel_null = thermal_mgr.sample_telemetry(phone=fake_phone, device_id="127.0.0.1")
    assert tel_null["device_temp_c"] is None
    assert tel_null["battery_level_pct"] is None

    # 5. Comportamento de --skip-warmup e --dry-run (sem sleep)
    res_skip = thermal_mgr.run_warmup(fake_phone, "127.0.0.1", skip_warmup=True)
    assert res_skip["warmup_executed"] is False
    assert res_skip["skip_reason"] == "cli_skip_warmup"
    assert "warmup_start" in res_skip and "warmup_end" in res_skip

    dry_mgr = ThermalManager(ThermalConfig(warmup_enabled=True, warmup_duration_sec=600.0), dry_run=True)
    dry_phone = SmartphoneController(SmartphoneConfig(ips=["127.0.0.1"]), dry_run=True)
    dry_phone.connect()
    res_dry = dry_mgr.run_warmup(dry_phone, "127.0.0.1", skip_warmup=False)
    assert res_dry["warmup_executed"] is False
    assert res_dry["skip_reason"] == "dry_run"
    assert res_dry["warmup_start"]["device_temp_c"] is not None


# ==============================================================================
# BLOCO A4: Caracterização Objetiva de Cenas (`scene_profiler.py`)
# ==============================================================================
def _make_synthetic_scenes() -> Dict[str, np.ndarray]:
    """Gera 4 imagens sintéticas 800x600 BGR: rich_texture, repetitive, low_texture e low_frequency."""
    h, w = 600, 800
    rng = np.random.default_rng(1234)

    # 1. Textura rica não-repetitiva (ruído de alta entropia + micro-estruturas aleatórias < 12 px)
    rich_gray = rng.integers(15, 240, size=(h, w), dtype=np.uint8)
    for _ in range(450):
        cx = int(rng.integers(20, w - 20))
        cy = int(rng.integers(20, h - 20))
        sz = int(rng.integers(3, 10))
        val = int(rng.integers(0, 255))
        cv2.rectangle(rich_gray, (cx - sz, cy - sz), (cx + sz, cy + sz), val, thickness=-1)
    rich_bgr = cv2.cvtColor(rich_gray, cv2.COLOR_GRAY2BGR)

    # 2. Grade periódica repetitiva (xadrez regular com período = 64 px > 0.05 * 480 = 24 px)
    yy, xx = np.indices((h, w))
    checker = (((xx // 32) + (yy // 32)) % 2 == 0).astype(np.uint8) * 210 + 25
    rep_bgr = cv2.cvtColor(checker, cv2.COLOR_GRAY2BGR)

    # 3. Polígonos amplos de baixa textura (poucos níveis de intensidade e raros cantos)
    low_tex_gray = np.full((h, w), 120, dtype=np.uint8)
    cv2.fillPoly(low_tex_gray, [np.array([[120, 120], [380, 120], [360, 420], [140, 400]])], 145)
    cv2.fillPoly(low_tex_gray, [np.array([[420, 150], [680, 160], [660, 460], [430, 440]])], 100)
    low_tex_bgr = cv2.cvtColor(low_tex_gray, cv2.COLOR_GRAY2BGR)

    # 4. Degradê gaussiano de baixa frequência
    gx = (xx - w / 2.0) / (w * 0.35)
    gy = (yy - h / 2.0) / (h * 0.35)
    gauss = np.exp(-0.5 * (gx ** 2 + gy ** 2))
    low_freq_gray = np.clip(np.round(30.0 + 195.0 * gauss), 0, 255).astype(np.uint8)
    low_freq_bgr = cv2.cvtColor(low_freq_gray, cv2.COLOR_GRAY2BGR)

    return {
        "rich_texture": rich_bgr,
        "repetitive": rep_bgr,
        "low_texture": low_tex_bgr,
        "low_frequency": low_freq_bgr,
    }


def test_a4_scene_profiler_separates_four_synthetic_classes_and_delta_nl(tmp_path: Path):
    """Valida todas as desigualdades entre rich_texture, repetitive, low_texture e low_frequency + Delta_NL."""
    imgs = _make_synthetic_scenes()
    metrics = {name: compute_scene_texture_metrics(img)[0] for name, img in imgs.items()}

    # 1. repetitive tem rho_rep significativamente maior que rich_texture
    assert metrics["repetitive"]["repetitiveness_index"] > 0.50
    assert metrics["repetitive"]["repetitiveness_index"] > 3.0 * metrics["rich_texture"]["repetitiveness_index"]

    # 2. low_texture tem H_I e rho_corner menores que rich_texture
    assert metrics["low_texture"]["shannon_entropy_bits"] < metrics["rich_texture"]["shannon_entropy_bits"]
    assert metrics["low_texture"]["corner_density_per_mpx"] < metrics["rich_texture"]["corner_density_per_mpx"]

    # 3. low_frequency tem E_HF e V_Lap drasticamente menores que rich_texture
    assert metrics["low_frequency"]["high_freq_energy_ratio"] < 0.05 * metrics["rich_texture"]["high_freq_energy_ratio"]
    assert metrics["low_frequency"]["laplacian_variance"] < 0.01 * metrics["rich_texture"]["laplacian_variance"]

    # 4. Validar índice não-Lambertiano multi-vista (Delta_NL) com warp conhecido
    h_warp = np.array([[1.0, 0.02, 12.0], [-0.01, 1.0, -8.0], [1e-5, -1e-5, 1.0]], dtype=np.float64)
    p0_img = imgs["rich_texture"]
    p4_lambertian = cv2.warpPerspective(p0_img, h_warp, (p0_img.shape[1], p0_img.shape[0]))
    p4_specular = np.clip(p4_lambertian.astype(np.int32) + 45, 0, 255).astype(np.uint8)

    delta_lamb = compute_non_lambertian_index(p0_img, [(p4_lambertian, h_warp)])
    delta_spec = compute_non_lambertian_index(p0_img, [(p4_specular, h_warp)])
    assert delta_lamb is not None and delta_spec is not None
    assert delta_spec > delta_lamb + 20.0

    # 5. Exportação de scene.json e scene_profile_report.md com par fatorial controlado (planar_01 vs planar_07)
    ds_dir = tmp_path / "ds_prof"
    for sid, img_key, cat in (
        ("planar_01", "rich_texture", "rich_texture"),
        ("planar_07", "low_texture", "low_texture"),
    ):
        p = ds_dir / sid / "cam_01" / "rectified" / "manual_calibrado" / "p0_reference_start.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), imgs[img_key])
        profile_single_scene(sid, p, output_json_path=ds_dir / sid / "scene.json", physical_properties={"scene_category": cat})

    profiles, report_path = profile_dataset_directory(ds_dir)
    assert "planar_01" in profiles and "planar_07" in profiles
    assert (ds_dir / "planar_01" / "scene.json").exists()
    assert report_path.exists()
    rep_txt = report_path.read_text(encoding="utf-8")
    assert "planar_01" in rep_txt and "planar_07" in rep_txt
    assert "Verificação Automática de Pares Fatoriais Controlados" in rep_txt


# ==============================================================================
# BLOCO A5: Orçamento de Incerteza Monte Carlo para H_gt (`uncertainty.py`)
# ==============================================================================
def test_a5_homography_sign_thickness_compensation_and_mc_propagation(tmp_path: Path):
    """Valida erro < 1e-4 px com ruído zero + Delta_e, reprodutibilidade MC, monotonicidade e null em 3D."""
    resolution_px = (1920, 1080)
    k_rect = np.array([[1460.0, 0.0, 960.0], [0.0, 1460.0, 540.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Pose do flange F0 e Hand-Eye ^F T_C (em metros)
    t_b_f0 = np.eye(4, dtype=np.float64)
    t_b_f0[:3, :3] = Rotation.from_euler("xyz", [12.0, -18.0, 25.0], degrees=True).as_matrix()
    t_b_f0[:3, 3] = [0.35, -0.15, 0.50]

    t_f_c = np.eye(4, dtype=np.float64)
    t_f_c[:3, :3] = Rotation.from_euler("xyz", [1.5, -1.0, 2.0], degrees=True).as_matrix()
    t_f_c[:3, 3] = [-0.015, 0.065, 0.125]

    # Movimento 6-DoF conhecido até Fk
    delta_f = np.eye(4, dtype=np.float64)
    delta_f[:3, :3] = Rotation.from_euler("xyz", [-8.0, 11.0, -14.0], degrees=True).as_matrix()
    delta_f[:3, 3] = [0.045, -0.032, -0.025]
    t_b_fk = t_b_f0 @ delta_f

    t_b_c0 = t_b_f0 @ t_f_c
    t_b_ck = t_b_fk @ t_f_c

    # Plano inclinado do ChArUco na base, situado ~0.32 m à frente de C0
    r_plane = Rotation.from_euler("xyz", [6.0, -9.0, 0.0], degrees=True).as_matrix()
    t_c0_charuco = np.eye(4, dtype=np.float64)
    t_c0_charuco[:3, :3] = r_plane
    t_c0_charuco[:3, 3] = [0.0, 0.0, 0.32]
    t_b_charuco = t_b_c0 @ t_c0_charuco

    n_base = t_b_charuco[:3, 2].copy()
    d_base = float(np.dot(n_base, t_b_charuco[:3, 3]))
    if d_base < 0.0:
        n_base = -n_base
        d_base = -d_base

    # Placa de cena mais espessa que o ChArUco por Delta_e = +0.005 m (5 mm mais próxima da câmera)
    delta_e = 0.005
    # Normal voltada da câmera para o plano em C0 (n1_z > 0): superfície frontal da placa está em z_local = -delta_e
    pts_plate_local = np.array(
        [
            [-0.08, -0.05, -delta_e],
            [+0.08, -0.05, -delta_e],
            [+0.08, +0.05, -delta_e],
            [-0.08, +0.05, -delta_e],
        ],
        dtype=np.float64,
    )
    pts_plate_h = np.hstack([pts_plate_local, np.ones((4, 1))])
    pts_base = (t_b_charuco @ pts_plate_h.T).T
    pts_c0 = (invert_se3(t_b_c0) @ pts_base.T).T[:, :3]
    pts_ck = (invert_se3(t_b_ck) @ pts_base.T).T[:, :3]

    # Projeção pinhole exata dos 4 pontos da superfície compensada em C0 e Ck
    uv_c0_h = (k_rect @ pts_c0.T).T
    uv_c0 = uv_c0_h[:, :2] / uv_c0_h[:, 2:3]
    uv_ck_h = (k_rect @ pts_ck.T).T
    uv_ck = uv_ck_h[:, :2] / uv_ck_h[:, 2:3]

    # 1. Com Delta_e correto, erro de mapeamento deve ser < 1e-4 px
    h_gt = compute_rectified_homography_ref_to_cur(
        k_rect=k_rect,
        t_b_f0_m=t_b_f0,
        t_b_fk_m=t_b_fk,
        t_f_c_m=t_f_c,
        n_base=n_base,
        d_base_m=d_base,
        delta_thickness_m=delta_e,
    )
    mapped_h = (h_gt @ np.hstack([uv_c0, np.ones((4, 1))]).T).T
    mapped_ck = mapped_h[:, :2] / mapped_h[:, 2:3]
    max_err_px = float(np.max(np.linalg.norm(mapped_ck - uv_ck, axis=1)))
    assert max_err_px < 1e-4, f"Erro nominal H_gt excedeu 1e-4 px: {max_err_px}"

    # Sem compensação de espessura, o erro deve ser expressivamente maior (prova sinal de Delta_e)
    h_no_comp = compute_rectified_homography_ref_to_cur(
        k_rect=k_rect,
        t_b_f0_m=t_b_f0,
        t_b_fk_m=t_b_fk,
        t_f_c_m=t_f_c,
        n_base=n_base,
        d_base_m=d_base,
        delta_thickness_m=0.0,
    )
    mapped_no_comp_h = (h_no_comp @ np.hstack([uv_c0, np.ones((4, 1))]).T).T
    mapped_no_comp = mapped_no_comp_h[:, :2] / mapped_no_comp_h[:, 2:3]
    assert float(np.max(np.linalg.norm(mapped_no_comp - uv_ck, axis=1))) > 1.0

    # 2. Propagação Monte Carlo: sigma > 0, determinismo sob mesma seed, monotonicidade ao dobrar incerteza
    sigmas_1x = {
        "sigma_fx": 0.5,
        "sigma_fy": 0.5,
        "sigma_cx": 0.5,
        "sigma_cy": 0.5,
        "fix_aspect_ratio": True,
        "sigma_he_t_m": 0.001,
        "sigma_he_r_rad": np.deg2rad(0.15),
        "sigma_rob_t_m": 0.00002,
        "sigma_rob_r_rad": np.deg2rad(0.005),
        "sigma_plane_theta_rad": np.deg2rad(0.15),
        "sigma_d_total_m": 0.0004,
    }
    sigmas_2x = {
        k: (v * 2.0 if isinstance(v, float) else v)
        for k, v in sigmas_1x.items()
    }

    mc_a = propagate_homography_uncertainty_mc(
        k_rect=k_rect,
        t_b_f0_m=t_b_f0,
        t_b_fk_m=t_b_fk,
        t_f_c_m=t_f_c,
        n_base=n_base,
        d_base_m=d_base,
        resolution_px=resolution_px,
        global_homography_valid=True,
        delta_thickness_m=delta_e,
        board_anchor_m=t_b_charuco[:3, 3],
        sigmas=sigmas_1x,
        mc_samples=1000,
        seed=42,
    )
    mc_a_repeat = propagate_homography_uncertainty_mc(
        k_rect=k_rect,
        t_b_f0_m=t_b_f0,
        t_b_fk_m=t_b_fk,
        t_f_c_m=t_f_c,
        n_base=n_base,
        d_base_m=d_base,
        resolution_px=resolution_px,
        global_homography_valid=True,
        delta_thickness_m=delta_e,
        board_anchor_m=t_b_charuco[:3, 3],
        sigmas=sigmas_1x,
        mc_samples=1000,
        seed=42,
    )
    mc_2x = propagate_homography_uncertainty_mc(
        k_rect=k_rect,
        t_b_f0_m=t_b_f0,
        t_b_fk_m=t_b_fk,
        t_f_c_m=t_f_c,
        n_base=n_base,
        d_base_m=d_base,
        resolution_px=resolution_px,
        global_homography_valid=True,
        delta_thickness_m=delta_e,
        board_anchor_m=t_b_charuco[:3, 3],
        sigmas=sigmas_2x,
        mc_samples=1000,
        seed=42,
    )

    assert len(mc_a["H_gt_corner_sigma_px"]) == 4
    assert all(s > 0.0 for s in mc_a["H_gt_corner_sigma_px"])
    assert mc_a["H_gt_corner_mean_rmse_px"] > 0.0
    assert mc_a["H_gt_corner_p95_px"] > 0.0
    assert mc_a == mc_a_repeat
    assert all(s2 > s1 for s1, s2 in zip(mc_a["H_gt_corner_sigma_px"], mc_2x["H_gt_corner_sigma_px"]))
    assert mc_2x["H_gt_corner_mean_rmse_px"] > mc_a["H_gt_corner_mean_rmse_px"]

    # 3. Cenas com global_homography_valid == False devem retornar explicitamente None
    mc_3d = propagate_homography_uncertainty_mc(
        k_rect=k_rect,
        t_b_f0_m=t_b_f0,
        t_b_fk_m=t_b_fk,
        t_f_c_m=t_f_c,
        n_base=n_base,
        d_base_m=d_base,
        resolution_px=resolution_px,
        global_homography_valid=False,
        mc_samples=1000,
        seed=42,
    )
    assert mc_3d["H_ref_to_cur_rectified"] is None
    assert mc_3d["H_gt_corner_sigma_px"] is None
    assert mc_3d["H_gt_corner_mean_rmse_px"] is None
    assert mc_3d["H_gt_corner_p95_px"] is None

    # 4. Integração de sessão: cena planar vs cena model_violation em --collect + --compute-uncertainty
    out_dir = tmp_path / "session_a5"
    cal_dir = out_dir / "calibrations"
    cfg = AppConfig(
        dry_run=True,
        robot=RobotConfig(
            euler_convention="xyz",
            tcp_offset=TCPOffset(x=0.0, y=0.0, z=0.0),
        ),
        smartphone=SmartphoneConfig(ips=["192.168.155.44"]),
        sampling=PoseSamplingConfig(isolated_fractions=[-1.0, 1.0], lhs_samples=3),
        calibration=CalibrationConfig(
            calibration_id="calib_a5_sess",
            output_dir=str(cal_dir),
            d0_mm=350.0,
            charuco_plate_thickness_m=0.002,
        ),
        uncertainty=UncertaintyConfig(mc_samples=200, mc_seed=42),
        scenes=[
            SceneConfig(
                name="planar_01",
                scene_category="rich_texture",
                global_homography_valid=True,
                plate_thickness_m=0.004,
                p0_pose=BasePose([440.0, 60.0, 585.0, 16.0, -22.0, 150.0, 1]),
            ),
            SceneConfig(
                name="obj_3d",
                scene_category="model_violation",
                global_homography_valid=False,
                p0_pose=BasePose([440.0, 60.0, 585.0, 16.0, -22.0, 150.0, 1]),
            ),
        ],
        dataset=DatasetConfig(output_dir=str(out_dir)),
    )
    _, prof_path = CalibrationManager(cfg).run_calibration(skip_warmup=True)
    assert DatasetCollector(cfg, calibration_file=prof_path).run(skip_warmup=True) is True

    summary, report_path = compute_session_uncertainty(out_dir, config=cfg, calibration_file=prof_path)
    assert report_path.exists()
    assert summary["planar_01"]["global_homography_valid"] is True
    assert summary["obj_3d"]["global_homography_valid"] is False

    meta_updated = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    planar_geom = meta_updated["scenes"]["planar_01"]["pairs"][1]["robot_geometry"]
    obj_geom = meta_updated["scenes"]["obj_3d"]["pairs"][1]["robot_geometry"]
    assert planar_geom["H_ref_to_cur_rectified"] is not None
    assert planar_geom["H_gt_corner_sigma_px"] is not None
    assert all(s > 0.0 for s in planar_geom["H_gt_corner_sigma_px"])
    assert obj_geom["H_ref_to_cur_rectified"] is None
    assert obj_geom["H_gt_corner_sigma_px"] is None
    assert "Orçamento de Incerteza Monte Carlo" in report_path.read_text(encoding="utf-8")
