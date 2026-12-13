"""
AirBeat Studio — Kiosk Yapılandırma Yöneticisi (Kalıcı Ayarlar)
---------------------------------------------------------------
Kiosk dikey/yatay ekran modu (9:16 Portrait vs 16:9 Landscape), tam ekran durumu,
zorluk seviyesi, kamera optikleri ve ses seviyelerini diskte saklar; elektrik kesintisi
veya yeniden başlatma sonrasında kiosk aynı ayarlarla açılır.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict


DEFAULT_CONFIG: Dict[str, Any] = {
    "orientation": "auto",       # "auto", "landscape" (1280x720), "portrait" (720x1280)
    "fullscreen": False,
    "difficulty": "orta",        # "kolay" (Çocuk), "orta" (Standart), "zor" (Usta/Hızlı)
    "camera_index": 0,
    "camera_zoom": 1.0,
    "camera_rotation": 0,
    "camera_mirror": True,
    "visual_mode": 1,
    "master_volume": 1.0,
    "backing_volume": 0.90,
    "sensitivity": 1.0,
}


def _config_path() -> str:
    if getattr(sys, "frozen", False):
        base = os.path.dirname(os.path.abspath(sys.executable))
    else:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "kiosk_config.json")


def load_kiosk_config() -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    p = _config_path()
    if os.path.isfile(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                cfg.update(raw)
        except Exception as e:
            print(f"[KioskConfig] Okuma hatasi: {e}")
    return cfg


def save_kiosk_config(cfg: Dict[str, Any]) -> None:
    p = _config_path()
    try:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[KioskConfig] Yazma hatasi: {e}")
