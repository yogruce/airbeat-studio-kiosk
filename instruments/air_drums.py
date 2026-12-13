"""
AirBeat Studio — Pro Spatial Drums Stage (Sıfır Baget + Yavaş Daralan Halkalar + Saf Suno Stem)
-----------------------------------------------------------------------------------------------
- Sanal baget çizimi kesinlikle yoktur.
- Sahte davul sample'ı çalmaz; doğrudan gerçek Suno drums.wav stem'ini yönetir.
- 4 geniş ergonomik hedef + 3.5 saniyelik sakin yaklaşma halkaları (Video 1 Maestro hissi).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple
import pygame

from core.audio_engine import AudioEngine
from core.hand_tracker import HandPhysicsState
from core.looper import LiveLooper
from core.rhythm_game import RhythmGameEngine
from ui.pro_ui import Palette
from ui.vfx_renderer import VFXRenderer


@dataclass
class DrumPad:
    name: str
    norm_x: float
    norm_y: float
    radius_px: int
    color: Tuple[int, int, int]
    flash_timer: float = 0.0


class AirDrumsInstrument:
    NAME = "BATERI"

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.hand_inside: Dict[Tuple[str, int], float] = {}
        self._build_pads()

    def resize(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._build_pads()

    def _build_pads(self) -> None:
        is_p = self.height > self.width
        r_side = 58 if is_p else 76
        r_mid = 64 if is_p else 84
        self.pads: List[DrumPad] = [
            DrumPad("HI-HAT", 0.18 if is_p else 0.22, 0.44 if is_p else 0.46, r_side, Palette.SKY),
            DrumPad("SNARE",  0.37 if is_p else 0.39, 0.62 if is_p else 0.66, r_mid,  Palette.CORAL),
            DrumPad("TOM",    0.63 if is_p else 0.61, 0.62 if is_p else 0.66, r_mid,  Palette.EMERALD),
            DrumPad("CRASH",  0.82 if is_p else 0.78, 0.44 if is_p else 0.46, r_side, Palette.GOLD),
        ]

    def trigger_kick_pedal(
        self,
        audio: AudioEngine,
        vfx: VFXRenderer,
        looper: LiveLooper,
        rhythm: Optional[RhythmGameEngine] = None,
    ) -> None:
        if rhythm is None or not rhythm.is_playing:
            return
        ok, _, matched = rhythm.evaluate_hit(1, len(self.pads), require_lane_match=False, use_drum_pad=True)
        pad_idx = rhythm.map_lane(matched.event, len(self.pads), use_drum_pad=True) if (ok and matched) else 1
        pad = self.pads[pad_idx]
        px, py = int(pad.norm_x * self.width), int(pad.norm_y * self.height)
        pad.flash_timer = 1.0
        vfx.spawn_hit_vfx(px, py, pad.color, intensity=0.9)

    def update_and_render(
        self,
        screen: pygame.Surface,
        active_hands: List[HandPhysicsState],
        audio: AudioEngine,
        vfx: VFXRenderer,
        looper: LiveLooper,
        dt: float,
        rhythm: Optional[RhythmGameEngine] = None,
    ) -> None:
        if rhythm is None or not rhythm.enabled:
            return

        now = time.perf_counter()
        pro = vfx.pro

        # 1. El Vuruş Noktaları (Baget çizimi yok)
        hit_points: List[Tuple[str, int, int, float, float]] = []
        for hand in active_hands:
            if len(hand.landmarks_px) <= 9:
                continue
            palm_x, palm_y = hand.landmarks_px[9]
            idx_x, idx_y = hand.landmarks_px[8]
            eff_vy = max(hand.vy, hand.fingers[1].vy)
            eff_spd = max(hand.speed, hand.fingers[1].speed)
            hit_points.append((f"{hand.label}_idx", idx_x, idx_y, eff_vy, eff_spd))
            hit_points.append((f"{hand.label}_palm", palm_x, palm_y, eff_vy, eff_spd))

        # 2. Zorluk Seviyesine Göre Yaklaşan Zamanlama Halkaları
        lookahead = rhythm.recommended_lookahead
        upcoming_pads = set()
        visible = rhythm.get_visible_notes(len(self.pads), lookahead_beats=lookahead, past_beats=0.30, use_drum_pad=True)
        for st, beats_left, pad_idx in visible:
            if st.status != "pending":
                continue
            pad = self.pads[pad_idx]
            px, py = int(pad.norm_x * self.width), int(pad.norm_y * self.height)
            t_ratio = max(0.0, min(1.0, beats_left / lookahead))
            app_r = int(pad.radius_px + t_ratio * 135)
            in_window = beats_left <= 0.75
            if in_window:
                upcoming_pads.add(pad_idx)
            ring_col = (255, 255, 255) if beats_left <= 0.35 else pad.color
            ring_alpha = int(85 + (1.0 - t_ratio) * 165)
            pro.draw_ring(screen, px, py, app_r, ring_col, thickness=4 if in_window else 2, alpha=ring_alpha, glow=in_window)

        # 3. 4 Ergonomik Cam Hedef Padi & Sakin Hareket Algılama
        for pad_idx, pad in enumerate(self.pads):
            px = int(pad.norm_x * self.width)
            py = int(pad.norm_y * self.height)
            pad.flash_timer = max(0.0, pad.flash_timer - dt * 4.0)

            if rhythm.is_playing:
                for pt_id, tx, ty, vy, spd in hit_points:
                    dist = ((tx - px) ** 2 + (ty - py) ** 2) ** 0.5
                    hand_key = (pt_id[:4], pad_idx)
                    was_inside = (pt_id, pad_idx) in self.hand_inside
                    last_hit = self.hand_inside.get(hand_key, 0.0)

                    # Geniş ve rahat vuruş alanı (hızlı kol savurma gerekmez!)
                    if dist <= pad.radius_px * 1.25:
                        gentle_enter = (not was_inside) and (vy > 0.05 or spd > 0.14)
                        gentle_tap = (vy > 0.24) and ((now - last_hit) > 0.22)
                        if (gentle_enter or gentle_tap) and ((now - last_hit) > 0.18):
                            ok, _, matched = rhythm.evaluate_hit(
                                pad_idx,
                                len(self.pads),
                                require_lane_match=True,
                                max_lane_distance=1,
                                use_drum_pad=True,
                            )
                            if ok and matched is not None:
                                hit_p = self.pads[rhythm.map_lane(matched.event, len(self.pads), use_drum_pad=True)]
                                hx, hy = int(hit_p.norm_x * self.width), int(hit_p.norm_y * self.height)
                                hit_p.flash_timer = 1.0
                                vfx.spawn_hit_vfx(hx, hy, hit_p.color, intensity=0.9)
                            else:
                                pad.flash_timer = max(pad.flash_timer, 0.55)

                            self.hand_inside[hand_key] = now
                            self.hand_inside[(pt_id, pad_idx)] = now
                        elif not was_inside:
                            self.hand_inside[(pt_id, pad_idx)] = last_hit
                    else:
                        if was_inside:
                            del self.hand_inside[(pt_id, pad_idx)]

            is_ready = pad_idx in upcoming_pads
            r = int(pad.radius_px * (1.0 + 0.10 * pad.flash_timer))
            if pad.flash_timer > 0.1 or is_ready:
                pro.draw_glow(screen, px, py, int(r * 1.35), pad.color, alpha=int(80 + 130 * pad.flash_timer))

            pro.draw_ring(
                screen,
                px,
                py,
                r,
                (255, 255, 255) if pad.flash_timer > 0.25 else pad.color,
                thickness=3 if (pad.flash_timer > 0.2 or is_ready) else 2,
                alpha=235,
                fill_alpha=int(38 + 115 * pad.flash_timer + (28 if is_ready else 0)),
                glow=(pad.flash_timer > 0.2),
                fill_color=pad.color,
            )
            pro.draw_ring(screen, px, py, int(r * 0.62), pad.color, thickness=1, alpha=95)
            pro.draw_text(screen, pad.name, (px, py), size=14, weight="bold", color=Palette.TEXT_PRIMARY, align="center")
