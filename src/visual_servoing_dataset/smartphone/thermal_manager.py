"""Bloco A3: Controle térmico de sessão (warm-up padronizado e telemetria de temperatura/bateria)."""

from __future__ import annotations

from datetime import datetime, timezone
import re
import subprocess
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..config import ThermalConfig
from ..utils.logger import logger
from .phone_controller import SmartphoneController


_ADB_TEMP_RE = re.compile(r"^\s*temperature\s*:\s*(-?\d+)\s*$", re.IGNORECASE | re.MULTILINE)
_ADB_LEVEL_RE = re.compile(r"^\s*level\s*:\s*(\d+)\s*$", re.IGNORECASE | re.MULTILINE)


def parse_adb_dumpsys_battery(output: str) -> Tuple[Optional[float], Optional[int]]:
    """Extrai temperatura (°C) e nível de bateria (%) da saída de `adb shell dumpsys battery`."""
    if not output:
        return None, None

    temp_c: Optional[float] = None
    level_pct: Optional[int] = None

    m_temp = _ADB_TEMP_RE.search(output)
    if m_temp:
        try:
            temp_c = round(int(m_temp.group(1)) / 10.0, 2)
        except ValueError:
            temp_c = None

    m_lvl = _ADB_LEVEL_RE.search(output)
    if m_lvl:
        try:
            level_pct = int(m_lvl.group(1))
        except ValueError:
            level_pct = None

    return temp_c, level_pct


def extract_thermal_from_dict(
    payload: Optional[Mapping[str, Any]],
) -> Tuple[Optional[float], Optional[int]]:
    """Extrai device_temp_c (°C) e battery_level_pct (%) de /status ou X-Camera-Metadata."""
    if not payload or not isinstance(payload, Mapping):
        return None, None

    temp_c: Optional[float] = None
    for key in (
        "device_temp_c",
        "battery_temp_c",
        "battery_temperature_c",
        "temperature_c",
        "battery_temperature",
        "temperature",
    ):
        raw = payload.get(key)
        if raw is not None:
            try:
                val = float(raw)
                # Alguns dispositivos/dumpsys expõem décimos de grau (ex: 345 = 34.5 °C)
                if key in ("battery_temperature", "temperature") and val > 100.0:
                    val /= 10.0
                temp_c = round(val, 2)
                break
            except (TypeError, ValueError):
                continue

    battery_pct: Optional[int] = None
    for key in ("battery_level_pct", "battery_pct", "battery_level", "battery", "level"):
        raw = payload.get(key)
        if raw is not None:
            try:
                val_f = float(raw)
                if 0.0 < val_f <= 1.0 and key in ("battery_level", "battery"):
                    val_f *= 100.0
                battery_pct = int(round(val_f))
                break
            except (TypeError, ValueError):
                continue

    return temp_c, battery_pct


class ThermalManager:
    """Gerencia aquecimento térmico pré-sessão (warm-up) e coleta de telemetria de temperatura/bateria."""

    def __init__(self, config: ThermalConfig, dry_run: bool = False):
        self.config = config
        self.dry_run = bool(dry_run)
        self._session_start_monotonic: float = time.monotonic()

    def reset_session_clock(self) -> None:
        self._session_start_monotonic = time.monotonic()

    def elapsed_session_sec(self) -> float:
        return round(time.monotonic() - self._session_start_monotonic, 3)

    def read_adb_battery_telemetry(self) -> Tuple[Optional[float], Optional[int]]:
        """Executa `adb shell dumpsys battery` como fallback opcional sem interromper a coleta em falhas."""
        if self.dry_run or not self.config.read_telemetry_via_adb:
            return None, None

        cmd: List[str] = ["adb"]
        if self.config.adb_serial:
            cmd.extend(["-s", self.config.adb_serial])
        cmd.extend(["shell", "dumpsys", "battery"])

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(0.5, float(self.config.adb_timeout_sec)),
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout:
                logger.debug(f"[ThermalManager] ADB fallback retornou código {proc.returncode}.")
                return None, None
            return parse_adb_dumpsys_battery(proc.stdout)
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
            logger.debug(f"[ThermalManager] ADB indisponível ou expirou ({exc}); gravando telemetria como null.")
            return None, None

    def sample_telemetry(
        self,
        phone: Optional[SmartphoneController] = None,
        device_id: Optional[str] = None,
        extra_metadata: Optional[Mapping[str, Any]] = None,
        query_status: bool = True,
    ) -> Dict[str, Any]:
        """Lê temperatura (°C), bateria (%) e tempo decorrido da sessão com fallback gracioso."""
        temp_c, batt_pct = extract_thermal_from_dict(extra_metadata)
        sources: List[str] = []
        if temp_c is not None or batt_pct is not None:
            sources.append("camera_metadata")

        if (temp_c is None or batt_pct is None) and phone is not None and device_id is not None and query_status:
            status_payload = phone.get_device_status(device_id)
            st_temp, st_batt = extract_thermal_from_dict(status_payload)
            used_status = False
            if temp_c is None and st_temp is not None:
                temp_c = st_temp
                used_status = True
            if batt_pct is None and st_batt is not None:
                batt_pct = st_batt
                used_status = True
            if used_status:
                tag = "simulated" if self.dry_run else "cam_app_status"
                if tag not in sources:
                    sources.append(tag)

        if (temp_c is None or batt_pct is None) and not self.dry_run and self.config.read_telemetry_via_adb:
            adb_temp, adb_batt = self.read_adb_battery_telemetry()
            used_adb = False
            if temp_c is None and adb_temp is not None:
                temp_c = adb_temp
                used_adb = True
            if batt_pct is None and adb_batt is not None:
                batt_pct = adb_batt
                used_adb = True
            if used_adb and "adb_dumpsys" not in sources:
                sources.append("adb_dumpsys")

        if self.dry_run:
            if temp_c is None:
                temp_c = 32.5
            if batt_pct is None:
                batt_pct = 95
            sources = ["simulated"]

        source: Optional[str] = "+".join(sources) if sources else None

        return {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "device_temp_c": temp_c,
            "battery_level_pct": batt_pct,
            "elapsed_session_sec": self.elapsed_session_sec(),
            "telemetry_source": source,
        }

    def run_warmup(
        self,
        phone: SmartphoneController,
        device_id: str,
        target_preset: str = "manual_calibrado",
        skip_warmup: bool = False,
    ) -> Dict[str, Any]:
        """Executa rotina padronizada de warm-up térmico mantendo o Cam-App em regime operacional."""
        warmup_start = self.sample_telemetry(phone=phone, device_id=device_id, query_status=True)

        skip_reason: Optional[str] = None
        if self.dry_run:
            skip_reason = "dry_run"
        elif skip_warmup:
            skip_reason = "cli_skip_warmup"
        elif not self.config.warmup_enabled or self.config.warmup_duration_sec <= 0:
            skip_reason = "config_disabled"

        if skip_reason is not None:
            logger.info(
                f"[ThermalManager] Warm-up ignorado ({skip_reason}) | "
                f"Temp={warmup_start['device_temp_c']} °C | Bateria={warmup_start['battery_level_pct']}%"
            )
            warmup_end = self.sample_telemetry(phone=phone, device_id=device_id, query_status=False)
            return {
                "warmup_executed": False,
                "skip_reason": skip_reason,
                "configured_duration_sec": float(self.config.warmup_duration_sec),
                "actual_duration_sec": 0.0,
                "discarded_warmup_captures": 0,
                "warmup_start": warmup_start,
                "warmup_end": warmup_end,
                "samples": [warmup_start],
            }

        duration_sec = float(self.config.warmup_duration_sec)
        poll_interval = max(1.0, float(self.config.warmup_poll_interval_sec))
        logger.info(
            f"[ThermalManager] Iniciando warm-up térmico de {duration_sec:.0f}s "
            f"(intervalo={poll_interval:.1f}s, preset='{target_preset}') | "
            f"Temp inicial={warmup_start['device_temp_c']} °C | Bateria={warmup_start['battery_level_pct']}%"
        )

        # Ativar perfil alvo sem exigir convergência rígida durante aquecimento
        if target_preset in phone.get_device_presets(device_id):
            phone.apply_preset(target_preset, device_id=device_id, run_convergence=False)

        t0 = time.monotonic()
        samples: List[Dict[str, Any]] = [warmup_start]
        discarded_captures = 0

        while True:
            elapsed = time.monotonic() - t0
            remaining = duration_sec - elapsed
            if remaining <= 0:
                break

            sleep_step = min(poll_interval, remaining)
            time.sleep(sleep_step)

            # Manter o pipeline Camera2 termicamente ativo com captura descartada
            _, _, cap_meta = phone._capture_raw(device_id)
            discarded_captures += 1
            sample = self.sample_telemetry(
                phone=phone,
                device_id=device_id,
                extra_metadata=cap_meta,
                query_status=True,
            )
            samples.append(sample)
            logger.info(
                f"[ThermalManager] Warm-up {min(duration_sec, time.monotonic() - t0):.0f}/{duration_sec:.0f}s | "
                f"Temp={sample['device_temp_c']} °C | Bateria={sample['battery_level_pct']}%"
            )

        actual_duration = round(time.monotonic() - t0, 2)
        warmup_end = samples[-1]
        logger.info(
            f"[ThermalManager] Warm-up concluído ({actual_duration:.1f}s, {discarded_captures} capturas descartadas) | "
            f"Temp final={warmup_end['device_temp_c']} °C | Bateria={warmup_end['battery_level_pct']}%"
        )
        return {
            "warmup_executed": True,
            "skip_reason": None,
            "configured_duration_sec": duration_sec,
            "actual_duration_sec": actual_duration,
            "discarded_warmup_captures": discarded_captures,
            "warmup_start": warmup_start,
            "warmup_end": warmup_end,
            "samples": samples,
        }
