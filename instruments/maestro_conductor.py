"""
AirBeat Studio — Pro Maestro Orchestra Conductor Stage (1. Referans Video Tarzı!)
--------------------------------------------------------------------------------
- Kaba yarım daire çizgileri ve sahte MIDI orkestra sesi yoktur.
- Doğrudan sahne üzerinde süzülen 2 zarif altın zamanlama halkası + uzun tutuşlarda
  1. videodaki gibi yukarıdan inen altın sahne spot ışığı konisi (Golden Spotlight)!
- Sol el yüksekliği doğrudan gerçek Suno orkestra stem'inin gürlüğünü (pp -> ff) yönetir.
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple
import cv2
import numpy as np
import pygame

from core.audio_engine import AudioEngine
from core.hand_tracker import HandPhysicsState
from core.looper import LiveLooper
from core.rhythm_game import RhythmGameEngine
from core.scale_quantizer import ScaleQuantizer
from ui.pro_ui import Palette
from ui.vfx_renderer import VFXRenderer


class MaestroConductorInstrument:
    NAME = "MAESTRO"

    TARGETS: List[Tuple[str, float, float, Tuple[int, int, int]]] = [
        ("YAYLILAR & KORO", 0.34, 0.48, Palette.GOLD),
        ("BAKIR & TİMPANİ", 0.66, 0.48, Palette.SKY),
    ]

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.crescendo_level: float = 0.78
        self.last_beat_time: float = 0.0
        self.target_flashes: List[float] = [0.0, 0.0]

    def resize(self, width: int, height: int) -> None:
        self.width = width
        self.height = height

    def _draw_spotlight_cone(
        self,
        screen: pygame.Surface,
        cx: int,
        cy: int,
        color: Tuple[int, int, int],
        intensity: float,
    ) -> None:
        """1. videodaki gibi sahne tavanından yumuşakça süzülüp zeminde eriyen hacimsel ışık konisi."""
        surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        top_y = 0
        bot_y = min(self.height, cy + 220)
        pts = np.array(
            [[cx - 18, top_y], [cx + 18, top_y], [cx + 165, bot_y], [cx - 165, bot_y]],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], int(95 * intensity), lineType=cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (31, 31), 0)
        # Üstte ve altta doğal dikey erime (sert yatay kesik çizgisi olmaz!)
        y_norm = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None]
        v_env = np.maximum(0.0, np.sin(np.clip(y_norm * 1.15, 0.0, 1.0) * np.pi)) ** 1.1
        mask_faded = (mask.astype(np.float32) * v_env).astype(np.uint8)

        rgb = pygame.surfarray.pixels3d(surf)
        alp = pygame.surfarray.pixels_alpha(surf)
        rgb[:, :, 0] = color[0]
        rgb[:, :, 1] = color[1]
        rgb[:, :, 2] = color[2]
        alp[:, :] = mask_faded.T
        del rgb, alp
        screen.blit(surf, (0, 0))

    def update_and_render(
        self,
        screen: pygame.Surface,
        active_hands: List[HandPhysicsState],
        audio: AudioEngine,
        quantizer: ScaleQuantizer,
        vfx: VFXRenderer,
        looper: LiveLooper,
        dt: float,
        rhythm: Optional[RhythmGameEngine] = None,
    ) -> None:
        if rhythm is None or not rhythm.enabled:
            return

        now = time.perf_counter()
        pro = vfx.pro
        self.target_flashes[0] = max(0.0, self.target_flashes[0] - dt * 3.2)
        self.target_flashes[1] = max(0.0, self.target_flashes[1] - dt * 3.2)

        left_hand: Optional[HandPhysicsState] = None
        right_hand: Optional[HandPhysicsState] = None
        for h in active_hands:
            if h.label == "Left" or h.palm_x < 0.46:
                left_hand = h
            else:
                right_hand = h
        if right_hand is None and left_hand is not None and len(active_hands) == 1:
            right_hand = left_hand

        # 1. Sol El Yüksekliği -> Gerçek Suno Orkestra Stem Gürlüğü (Crescendo)
        if left_hand is not None:
            raw_c = max(0.25, min(1.0, 1.12 - left_hand.palm_y * 1.18))
            self.crescendo_level = 0.88 * self.crescendo_level + 0.12 * raw_c
        audio.stem_player.orchestra_expression = 0.52 + 0.62 * self.crescendo_level

        # Sol Kenar Zarif İnce Crescendo Ölçeği
        meter_rect = pygame.Rect(34, int(self.height * 0.28), 44, int(self.height * 0.44))
        pro.draw_card(screen, meter_rect, bg_rgba=(12, 16, 24, 195), radius=22)
        fill_h = int((meter_rect.h - 16) * self.crescendo_level)
        if fill_h > 8:
            fill_r = pygame.Rect(meter_rect.x + 10, meter_rect.bottom - 8 - fill_h, meter_rect.w - 20, fill_h)
            pygame.draw.rect(screen, Palette.GOLD, fill_r, border_radius=12)
        dyn_tag = "ff" if self.crescendo_level > 0.75 else ("mf" if self.crescendo_level > 0.45 else "p")
        pro.draw_text(screen, dyn_tag, (meter_rect.centerx, meter_rect.y - 16), size=15, weight="bold", color=Palette.GOLD, align="center")

        # 2. Video-1 Tarzı İki Sahne Hedefi + Altın Halkalar + Spot Konileri
        lookahead = rhythm.recommended_lookahead
        visible = rhythm.get_visible_notes(2, lookahead_beats=lookahead, past_beats=0.30)
        holding = rhythm.update_sustain_holds(None, 2, bool(active_hands), dt)

        for idx, (sec_lbl, nx_f, ny_f, col) in enumerate(self.TARGETS):
            cx = int(nx_f * self.width)
            cy = int(ny_f * self.height)
            fl = self.target_flashes[idx]

            is_holding_here = (holding is not None and rhythm.map_lane(holding.event, 2) == idx)
            if is_holding_here or fl > 0.15:
                self._draw_spotlight_cone(screen, cx, cy, col, max(fl, 0.85 if is_holding_here else 0.0))

            pro.draw_ring(
                screen,
                cx,
                cy,
                56,
                (255, 255, 255) if fl > 0.25 else col,
                thickness=3 if (fl > 0.2 or is_holding_here) else 2,
                alpha=225,
                fill_alpha=int(30 + 100 * fl + (45 if is_holding_here else 0)),
                glow=(fl > 0.2 or is_holding_here),
                fill_color=col,
            )
            pro.draw_ring(screen, cx, cy, 10, col, thickness=2, fill_alpha=180)
            pro.draw_text(screen, sec_lbl, (cx, cy + 78), size=12, weight="semibold", color=Palette.TEXT_SECONDARY, align="center")

        for st, beats_left, t_idx in visible:
            if st.status != "pending":
                continue
            _, nx_f, ny_f, col = self.TARGETS[t_idx]
            cx, cy = int(nx_f * self.width), int(ny_f * self.height)
            t_ratio = max(0.0, min(1.0, beats_left / lookahead))
            app_r = int(56 + t_ratio * 135)
            in_win = beats_left <= 0.75
            pro.draw_ring(
                screen,
                cx,
                cy,
                app_r,
                (255, 255, 255) if beats_left <= 0.35 else col,
                thickness=4 if in_win else 2,
                alpha=int(80 + (1.0 - t_ratio) * 170),
                glow=in_win,
            )

        # 3. Sakin Şef Vuruşu Algılama (Sahte nota çalmaz!)
        if rhythm.is_playing and (now - self.last_beat_time) > 0.26:
            for h in active_hands:
                gentle_conduct = h.is_downstroke_strike or (abs(h.vy) > 0.28) or (h.speed > 0.42)
                if gentle_conduct:
                    pref_lane = 0 if h.palm_x < 0.5 else 1
                    ok, _, matched = rhythm.evaluate_hit(pref_lane, 2, require_lane_match=False)
                    if ok and matched is not None:
                        hit_idx = rhythm.map_lane(matched.event, 2)
                        _, nx_f, ny_f, col = self.TARGETS[hit_idx]
                        hx, hy = int(nx_f * self.width), int(ny_f * self.height)
                        self.target_flashes[hit_idx] = 1.0
                        vfx.spawn_hit_vfx(hx, hy, col, intensity=0.92)
                        self.last_beat_time = now
                        break
