"""
AirBeat Studio — Pro 3D Guitar Hero Stage (4 Ergonomik Şerit + Saf Suno Stem)
-----------------------------------------------------------------------------
- Sahte MIDI/nota sesi çalmaz; doğrudan gerçek Suno gitar stem'ini yönetir.
- 4 geniş ergonomik şerit, yavaş ve okunaklı akış (lookahead = 7.2 beat ~ 3.6 sn).
- Pillow 2x SSAA mücevher notalar, OpenCV LINE_AA pürüzsüz 3D perspektif yol.
"""

from __future__ import annotations

import math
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


class AirGuitarInstrument:
    NAME = "GITAR"
    NUM_LANES = 4
    ZONE_LABELS = ["1", "2", "3", "4"]

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.selected_lane: int = 0
        self._smooth_left_y: float = 0.5
        self.prev_right_y: Optional[float] = None
        self.prev_right_vy: float = 0.0
        self.last_strum_time: float = 0.0
        self.string_vibration: float = 0.0
        self.lane_flashes: List[float] = [0.0] * self.NUM_LANES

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
        n_lanes = self.NUM_LANES
        lane_colors = Palette.LANES
        self.string_vibration = max(0.0, self.string_vibration - dt * 2.6)
        for i in range(n_lanes):
            self.lane_flashes[i] = max(0.0, self.lane_flashes[i] - dt * 3.8)

        left_hand: Optional[HandPhysicsState] = None
        right_hand: Optional[HandPhysicsState] = None
        for h in active_hands:
            if h.label == "Left" or h.palm_x < 0.45:
                left_hand = h
            else:
                right_hand = h

        one_hand_mode = False
        if right_hand is None and left_hand is not None and len(active_hands) == 1:
            right_hand = left_hand
            one_hand_mode = True

        # 1. SOL EL: Yumuşatılmış (titreşimsiz) 4 Geniş Ergonomik Bölge Seçimi
        is_portrait = self.height > self.width
        fret_x = 18 if is_portrait else 32
        fret_w = 68 if is_portrait else 94
        fret_top = int(self.height * (0.28 if is_portrait else 0.24))
        fret_bot = int(self.height * (0.74 if is_portrait else 0.78))
        slot_h = (fret_bot - fret_top) // n_lanes

        if left_hand is not None and not one_hand_mode:
            hy_norm = left_hand.palm_y
            self._smooth_left_y = 0.72 * self._smooth_left_y + 0.28 * hy_norm
            rel = (self._smooth_left_y * self.height - fret_top) / max(1, (fret_bot - fret_top))
            self.selected_lane = max(0, min(n_lanes - 1, int(rel * n_lanes)))

        # Sol Zarif Dikey Perde Kapsülü
        rail_card = pygame.Rect(fret_x, fret_top - 10, fret_w, (fret_bot - fret_top) + 20)
        pro.draw_card(screen, rail_card, bg_rgba=(12, 16, 24, 195), radius=20)
        for i in range(n_lanes):
            ry = fret_top + i * slot_h
            pill = pygame.Rect(fret_x + 10, ry + 6, fret_w - 20, slot_h - 12)
            is_sel = (i == self.selected_lane)
            col = lane_colors[i]
            if is_sel:
                pro.draw_card(
                    screen,
                    pill,
                    bg_rgba=(col[0] // 3, col[1] // 3, col[2] // 3, 235),
                    border_rgba=(*col, 220),
                    radius=14,
                    shadow=False,
                    accent_glow=col,
                )
            else:
                pro.draw_card(screen, pill, bg_rgba=(20, 26, 38, 150), radius=14, shadow=False)
            pro.draw_ring(screen, pill.centerx, pill.centery, 12 if is_sel else 9, col, thickness=3 if is_sel else 2, fill_alpha=190 if is_sel else 40)

        # 2. 3D PERSPEKTİFLİ OBSİDYEN GUITAR HERO YOLU (Yatay & Dikey Kiosk Uyumlu)
        hw_cx = int(self.width * (0.56 if is_portrait else 0.52))
        hw_top = int(self.height * (0.14 if is_portrait else 0.17))
        hit_y = int(self.height * (0.78 if is_portrait else 0.77))
        top_w = 165 if is_portrait else 200
        bot_w = min(560, int(self.width * (0.74 if is_portrait else 0.45)))
        strum_y_norm = 0.78 if is_portrait else 0.74

        def project(lane_f: float, depth_t: float) -> Tuple[int, int, float]:
            tp = (max(0.0, depth_t) ** 1.48) if depth_t >= 0.0 else depth_t
            w_now = top_w + (bot_w - top_w) * tp
            y_now = hw_top + (hit_y - hw_top) * tp
            x_left = hw_cx - w_now * 0.5
            x_now = x_left + (lane_f / float(n_lanes)) * w_now
            scale = 0.38 + 0.68 * max(0.0, min(1.2, tp))
            return int(x_now), int(y_now), scale

        # Yarı saydam koyu cam yol gövdesi
        x_tl, _, _ = project(0.0, 0.0)
        x_tr, _, _ = project(float(n_lanes), 0.0)
        x_bl, y_bl, _ = project(0.0, 1.10)
        x_br, y_br, _ = project(float(n_lanes), 1.10)

        road_surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        road_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        poly_pts = np.array([[x_tl, hw_top], [x_tr, hw_top], [x_br, y_br], [x_bl, y_bl]], dtype=np.int32)
        cv2.fillPoly(road_mask, [poly_pts], 195, lineType=cv2.LINE_AA)

        # Seçili şerit hafif ışık koridoru
        sx_tl, _, _ = project(float(self.selected_lane), 0.0)
        sx_tr, _, _ = project(float(self.selected_lane + 1), 0.0)
        sx_bl, _, _ = project(float(self.selected_lane), 1.10)
        sx_br, _, _ = project(float(self.selected_lane + 1), 1.10)
        lane_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        cv2.fillPoly(lane_mask, [np.array([[sx_tl, hw_top], [sx_tr, hw_top], [sx_br, y_br], [sx_bl, y_bl]], dtype=np.int32)], 38, lineType=cv2.LINE_AA)

        rgb = pygame.surfarray.pixels3d(road_surf)
        alp = pygame.surfarray.pixels_alpha(road_surf)
        rgb[:, :, 0] = 10
        rgb[:, :, 1] = 14
        rgb[:, :, 2] = 22
        alp[:, :] = road_mask.T
        del rgb, alp
        screen.blit(road_surf, (0, 0))

        sel_col = lane_colors[self.selected_lane]
        hl_surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        rgb2 = pygame.surfarray.pixels3d(hl_surf)
        alp2 = pygame.surfarray.pixels_alpha(hl_surf)
        rgb2[:, :, 0] = sel_col[0]
        rgb2[:, :, 1] = sel_col[1]
        rgb2[:, :, 2] = sel_col[2]
        alp2[:, :] = lane_mask.T
        del rgb2, alp2
        screen.blit(hl_surf, (0, 0))

        # Yan raylar ve ölçü çizgileri (zorluk seviyesine göre dinamik okuma hızı!)
        lookahead = rhythm.recommended_lookahead
        pro.draw_aa_line(screen, (x_tl, hw_top), (x_bl, y_bl), (120, 145, 185), width=2, alpha=140)
        pro.draw_aa_line(screen, (x_tr, hw_top), (x_br, y_br), (120, 145, 185), width=2, alpha=140)

        cur_b = rhythm.get_current_beat()
        first_bar = int(math.floor(cur_b / 2.0)) * 2
        for gb in range(first_bar, first_bar + 10, 2):
            bl = gb - cur_b
            if -0.2 <= bl <= lookahead:
                dt_p = 1.0 - (bl / lookahead)
                gx1, gy1, _ = project(0.0, dt_p)
                gx2, gy2, _ = project(float(n_lanes), dt_p)
                is_measure = (gb % 4 == 0)
                pro.draw_aa_line(screen, (gx1, gy1), (gx2, gy2), (140, 165, 205), width=1, alpha=75 if is_measure else 35)

        # Şerit telleri ve Alt Hedef Halkaları (Receptors)
        for li in range(n_lanes):
            tx, ty, _ = project(li + 0.5, 0.0)
            bx, by, _ = project(li + 0.5, 1.08)
            hx, hy, _ = project(li + 0.5, 1.0)
            l_col = lane_colors[li]
            pro.draw_aa_line(screen, (tx, ty), (bx, by), l_col, width=1, alpha=85)

            is_held = (li == self.selected_lane) or (self.lane_flashes[li] > 0.15)
            fl = self.lane_flashes[li]
            if is_held:
                pro.draw_glow(screen, hx, hy, 42 + int(fl * 14), l_col, alpha=95 + int(fl * 90))
            pro.draw_ring(
                screen,
                hx,
                hy,
                26 if is_held else 22,
                (255, 255, 255) if fl > 0.25 else l_col,
                thickness=3 if is_held else 2,
                alpha=240,
                fill_alpha=95 if is_held else 25,
                glow=is_held,
                fill_color=l_col,
            )

        # 3. SAKİN SÜZÜLEN 3D MÜCEVHER NOTALAR & UZUN IŞIK KUYRUKLARI (Nota yazısı YOK!)
        visible = rhythm.get_visible_notes(n_lanes, lookahead_beats=lookahead, past_beats=0.35)
        for st, beats_left, lane in visible:
            if st.status == "hit":
                continue
            depth_t = 1.0 - (beats_left / lookahead)
            if depth_t < 0.0 or depth_t > 1.10:
                continue
            nx, ny, sc_n = project(lane + 0.5, depth_t)
            l_col = lane_colors[lane]

            if st.event.duration_beats >= 0.8:
                tail_depth = max(0.0, 1.0 - ((beats_left + st.event.duration_beats) / lookahead))
                tx_t, ty_t, _ = project(lane + 0.5, tail_depth)
                pro.draw_aa_line(screen, (nx, ny), (tx_t, ty_t), l_col, width=max(4, int(12 * sc_n)), alpha=185 if st.status != "missed" else 60)
                pro.draw_aa_line(screen, (nx, ny), (tx_t, ty_t), (255, 255, 255), width=max(2, int(4 * sc_n)), alpha=170 if st.status != "missed" else 40)

            rad = max(9, int((25 if st.event.is_accent else 22) * sc_n))
            pro.draw_gem(screen, nx, ny, rad, l_col, missed=(st.status == "missed"))

        # Zarif Pena Çizgisi (Sağ taraf ince ışıklı tel)
        sx1, sy1, _ = project(0.0, 1.0)
        vib = int(math.sin(now * 54.0) * self.string_vibration * 9.0) if self.string_vibration > 0.04 else 0
        str_col = Palette.GOLD if self.string_vibration > 0.15 else (140, 165, 205)
        pro.draw_aa_line(screen, (sx1 - 24, hit_y), (int(self.width * 0.90), hit_y + vib), str_col, width=2, alpha=165)

        # 4. SAĞ EL SAKİN PENA ALGILAMA (Sahte ses çalmaz -> yalnızca gerçek Suno gitar stem'ini yönetir!)
        if right_hand is not None and rhythm.is_playing:
            cur_y = right_hand.tip_y
            in_strum_zone = 0.22 <= right_hand.tip_x <= 0.96 and 0.24 <= cur_y <= 0.95

            if self.prev_right_y is not None and in_strum_zone and (now - self.last_strum_time) > 0.18:
                crossed_down = (self.prev_right_y < strum_y_norm <= cur_y) and right_hand.vy > 0.14
                crossed_up = (self.prev_right_y > strum_y_norm >= cur_y) and right_hand.vy < -0.14
                gentle_swing = abs(right_hand.vy) > 0.34 and (self.prev_right_vy * right_hand.vy <= 0 or right_hand.is_downstroke_strike)

                if crossed_down or crossed_up or gentle_swing:
                    max_dist = 3 if one_hand_mode else 1
                    ok, judg, matched = rhythm.evaluate_hit(
                        self.selected_lane,
                        n_lanes,
                        require_lane_match=not one_hand_mode,
                        max_lane_distance=max_dist,
                    )
                    if ok and matched is not None:
                        hit_lane = rhythm.map_lane(matched.event, n_lanes)
                        hx, hy, _ = project(hit_lane + 0.5, 1.0)
                        self.lane_flashes[hit_lane] = 1.0
                        vfx.spawn_hit_vfx(hx, hy, lane_colors[hit_lane], intensity=0.9)
                    else:
                        hx, hy, _ = project(self.selected_lane + 0.5, 1.0)
                        self.lane_flashes[self.selected_lane] = 0.45

                    self.last_strum_time = now
                    self.string_vibration = 1.0

            self.prev_right_y = cur_y
            self.prev_right_vy = right_hand.vy
        else:
            self.prev_right_y = None
            self.prev_right_vy = 0.0

        is_holding = (self.string_vibration > 0.1) or (left_hand is not None)
        rhythm.update_sustain_holds(self.selected_lane, n_lanes, is_holding, dt)
