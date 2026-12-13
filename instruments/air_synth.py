"""
AirBeat Studio — Pro Cyber DJ & Ableton Handtracking Stage (2. Referans Video Tarzı!)
------------------------------------------------------------------------------------
- Sahte synth MIDI sesi çalmaz; gerçek Suno elektronik/synth parçasını canlı yönetir!
- Sol el yüksekliği şarkının tamamına gerçek zamanlı stüdyo DJ Low-Pass Filter uygular
  ve 2. videodaki gibi keskin minimalist efekt başlığı gösterir (FILTER SWEEP / SUB BASS / FULL DROP).
- Sağ el (veya herhangi el) 4 yüzen enerji halkasını sakin hareketlerle yakalar.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple
import pygame

from core.audio_engine import AudioEngine
from core.hand_tracker import HandPhysicsState
from core.looper import LiveLooper
from core.rhythm_game import RhythmGameEngine
from core.scale_quantizer import ScaleQuantizer
from ui.pro_ui import Palette
from ui.vfx_renderer import VFXRenderer


class AirSynthInstrument:
    NAME = "SYNTH"

    NODES: List[Tuple[str, float, float, Tuple[int, int, int]]] = [
        ("PULSE", 0.30, 0.42, Palette.EMERALD),
        ("SYNTH", 0.46, 0.58, Palette.SKY),
        ("DRIVE", 0.62, 0.58, Palette.CORAL),
        ("DROP",  0.76, 0.42, Palette.GOLD),
    ]

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.filter_cutoff: float = 0.92
        self.node_flashes: List[float] = [0.0] * 4
        self.hand_last_hit: Dict[str, float] = {}

    def resize(self, width: int, height: int) -> None:
        self.width = width
        self.height = height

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
        for i in range(4):
            self.node_flashes[i] = max(0.0, self.node_flashes[i] - dt * 3.6)

        left_hand: Optional[HandPhysicsState] = None
        for h in active_hands:
            if h.label == "Left" or h.palm_x < 0.32:
                left_hand = h
                break

        # 1. SOL EL -> Gerçek Zamanlı DJ Low-Pass Filter (Video 2 Ableton Kontrolcüsü!)
        fx_top = int(self.height * 0.26)
        fx_bot = int(self.height * 0.74)
        fx_h = fx_bot - fx_top
        if left_hand is not None and left_hand.palm_x < 0.36:
            raw_c = (fx_bot - left_hand.palm_y * self.height) / max(1, fx_h)
            target_c = float(max(0.14, min(1.0, raw_c)))
            self.filter_cutoff = 0.80 * self.filter_cutoff + 0.20 * target_c
        else:
            self.filter_cutoff = 0.94 * self.filter_cutoff + 0.06 * 0.98

        audio.stem_player.dj_filter_cutoff = self.filter_cutoff

        # Sol İnce DJ Filter Kapsülü
        f_rect = pygame.Rect(34, fx_top, 46, fx_h)
        pro.draw_card(screen, f_rect, bg_rgba=(12, 16, 24, 195), radius=23)
        fill_h = int((fx_h - 16) * self.filter_cutoff)
        f_col = Palette.EMERALD if self.filter_cutoff > 0.72 else (Palette.GOLD if self.filter_cutoff > 0.40 else Palette.CORAL)
        if fill_h > 8:
            pygame.draw.rect(screen, f_col, (f_rect.x + 11, f_rect.bottom - 8 - fill_h, f_rect.w - 22, fill_h), border_radius=12)
        pro.draw_text(screen, "FX", (f_rect.centerx, f_rect.y - 16), size=13, weight="bold", color=f_col, align="center")

        # Video-2 Tarzı Minimalist Merkez Efekt Başlığı
        if self.filter_cutoff < 0.42:
            fx_label = "DEEP SUB FILTER"
        elif self.filter_cutoff < 0.82:
            fx_label = "FILTER SWEEP"
        else:
            fx_label = "FULL SPECTRUM"
        pro.draw_text(
            screen,
            fx_label,
            (self.width // 2, int(self.height * 0.83)),
            size=18,
            weight="bold",
            color=f_col,
            align="center",
            glow_color=f_col if self.filter_cutoff < 0.85 else None,
        )

        # 2. 4 Yüzen Enerji Halkası (Zorluk seviyesine göre hız + Dikey Kiosk uyumu)
        is_p = self.height > self.width
        node_r = 52 if is_p else 62
        lookahead = rhythm.recommended_lookahead
        upcoming = set()
        visible = rhythm.get_visible_notes(4, lookahead_beats=lookahead, past_beats=0.30)
        for st, beats_left, n_idx in visible:
            if st.status != "pending":
                continue
            _, nx_f, ny_f, col = self.NODES[n_idx]
            cx, cy = int(nx_f * self.width), int(ny_f * self.height)
            t_ratio = max(0.0, min(1.0, beats_left / lookahead))
            app_r = int(node_r + t_ratio * (105 if is_p else 130))
            in_win = beats_left <= 0.75
            if in_win:
                upcoming.add(n_idx)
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

        for idx, (lbl, nx_f, ny_f, col) in enumerate(self.NODES):
            cx, cy = int(nx_f * self.width), int(ny_f * self.height)
            fl = self.node_flashes[idx]
            ready = idx in upcoming

            if rhythm.is_playing:
                for h in active_hands:
                    if len(h.landmarks_px) <= 9:
                        continue
                    ix, iy = h.landmarks_px[8]
                    px, py = h.landmarks_px[9]
                    dist = min(((ix - cx) ** 2 + (iy - cy) ** 2) ** 0.5, ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5)
                    last_h = self.hand_last_hit.get(h.label, 0.0)
                    if dist <= 84 and h.speed > 0.12 and (now - last_h) > 0.22:
                        ok, _, matched = rhythm.evaluate_hit(idx, 4, require_lane_match=True, max_lane_distance=1)
                        if ok and matched is not None:
                            hit_i = rhythm.map_lane(matched.event, 4)
                            _, hxf, hyf, hcol = self.NODES[hit_i]
                            self.node_flashes[hit_i] = 1.0
                            vfx.spawn_hit_vfx(int(hxf * self.width), int(hyf * self.height), hcol, intensity=0.92)
                        else:
                            self.node_flashes[idx] = max(self.node_flashes[idx], 0.45)
                        self.hand_last_hit[h.label] = now

            if fl > 0.12 or ready:
                pro.draw_glow(screen, cx, cy, 84, col, alpha=int(75 + 130 * fl))
            pro.draw_ring(
                screen,
                cx,
                cy,
                node_r,
                (255, 255, 255) if fl > 0.25 else col,
                thickness=3 if (fl > 0.2 or ready) else 2,
                alpha=235,
                fill_alpha=int(32 + 115 * fl + (26 if ready else 0)),
                glow=(fl > 0.2),
                fill_color=col,
            )
            pro.draw_text(screen, lbl, (cx, cy), size=13, weight="bold", color=Palette.TEXT_PRIMARY, align="center")
