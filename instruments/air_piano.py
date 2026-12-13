"""
AirBeat Studio — Pro Synthesia Glass Piano Stage (4 Geniş Cam Bölge + Saf Suno Stem)
-----------------------------------------------------------------------------------
- 12 dar tuş yerine kamera ergonomisine uygun 4 geniş buzlu cam piyano bölgesi.
- Sahte MIDI/nota sesi veya Do-Re-Mi yazısı yoktur; doğrudan gerçek Suno piano.wav stem'ini yönetir.
- 3.8 saniyelik (7.4 beat) sakin ve akıcı Synthesia ışık blokları.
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


class AirPianoInstrument:
    NAME = "PIYANO"
    NUM_ZONES = 4

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.zone_flashes: List[float] = [0.0] * self.NUM_ZONES
        self.zone_hovered: List[bool] = [False] * self.NUM_ZONES
        self.hand_in_zone: Dict[Tuple[str, int], float] = {}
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
        n_zones = self.NUM_ZONES
        colors = Palette.LANES

        is_portrait = self.height > self.width
        stage_w = int(self.width * (0.88 if is_portrait else 0.68))
        stage_x = (self.width - stage_w) // 2
        fall_top = int(self.height * (0.13 if is_portrait else 0.16))
        key_top = int(self.height * (0.68 if is_portrait else 0.64))
        key_h = int(self.height * (0.18 if is_portrait else 0.22))
        gap = 10 if is_portrait else 14
        zone_w = (stage_w - gap * (n_zones - 1)) // n_zones

        # 1. Yarı Saydam Koyu Synthesia Sahne Arka Planı
        backdrop = pygame.Rect(stage_x - 16, fall_top, stage_w + 32, (key_top - fall_top) + key_h + 16)
        pro.draw_card(screen, backdrop, bg_rgba=(10, 13, 21, 172), border_rgba=(255, 255, 255, 28), radius=24)

        # Dikey şerit kılavuz çizgileri
        for i in range(1, n_zones):
            div_x = stage_x + i * (zone_w + gap) - gap // 2
            pro.draw_aa_line(screen, (div_x, fall_top + 14), (div_x, key_top - 6), (130, 150, 185), width=1, alpha=45)

        # Parlayan İnce Vuruş (Hit) Ufuk Çizgisi
        pro.draw_aa_line(screen, (stage_x, key_top - 4), (stage_x + stage_w, key_top - 4), Palette.SKY, width=2, alpha=190)

        # 2. SYNTHESIA IŞIK BLOKLARI (Zorluk seviyesine göre hız)
        lookahead = rhythm.recommended_lookahead
        upcoming_zones = set()
        visible = rhythm.get_visible_notes(n_zones, lookahead_beats=lookahead, past_beats=0.30)
        for st, beats_left, lane in visible:
            if st.status == "hit":
                continue
            if -0.20 <= beats_left <= 0.85:
                upcoming_zones.add(lane)

            zx = stage_x + lane * (zone_w + gap) + 8
            bw = zone_w - 16
            by = int(key_top - 4 - (beats_left / lookahead) * (key_top - fall_top - 16))
            bh = max(30, int(max(0.45, st.event.duration_beats) * 44))
            col = colors[lane] if st.status != "missed" else (82, 92, 108)

            top_y = max(fall_top + 10, by - bh)
            bot_y = min(key_top + 8, by)
            if bot_y - top_y >= 12:
                b_rect = pygame.Rect(zx, top_y, bw, bot_y - top_y)
                pro.draw_card(
                    screen,
                    b_rect,
                    bg_rgba=(*col, 220 if st.status != "missed" else 110),
                    border_rgba=(255, 255, 255, 210 if st.status != "missed" else 70),
                    radius=12,
                    shadow=False,
                    accent_glow=col if (st.status != "missed" and beats_left <= 1.1) else None,
                )

        # 3. 4 GENİŞ BUZLU CAM TUŞ BÖLGESİ & YUMUŞAK EL DOKUNUŞU ALGILAMA
        self.zone_hovered = [False] * n_zones
        for z in range(n_zones):
            self.zone_flashes[z] = max(0.0, self.zone_flashes[z] - dt * 3.5)
            zx = stage_x + z * (zone_w + gap)
            z_rect = pygame.Rect(zx, key_top, zone_w, key_h)
            col = colors[z]

            if rhythm.is_playing:
                for hand in active_hands:
                    if len(hand.landmarks_px) <= 9:
                        continue
                    # Hem işaret parmağı hem avuç merkezi kabul edilir (tek parmak zorunluluğu yok!)
                    ix, iy = hand.landmarks_px[8]
                    px, py = hand.landmarks_px[9]
                    hit_rect = z_rect.inflate(10, 22)
                    inside = hit_rect.collidepoint(ix, iy) or hit_rect.collidepoint(px, py)
                    hk = (hand.label, z)
                    was_inside = hk in self.hand_in_zone
                    last_h = self.hand_last_hit.get(hand.label, 0.0)

                    if inside:
                        self.zone_hovered[z] = True
                        eff_vy = max(hand.vy, hand.fingers[1].vy)
                        gentle_press = (not was_inside and (eff_vy > 0.06 or hand.speed > 0.12)) or (eff_vy > 0.22)
                        if gentle_press and (now - last_h) > 0.20:
                            ok, _, matched = rhythm.evaluate_hit(z, n_zones, require_lane_match=True, max_lane_distance=1)
                            if ok and matched is not None:
                                hit_z = rhythm.map_lane(matched.event, n_zones)
                                hzx = stage_x + hit_z * (zone_w + gap) + zone_w // 2
                                self.zone_flashes[hit_z] = 1.0
                                vfx.spawn_hit_vfx(hzx, key_top + 18, colors[hit_z], intensity=0.88)
                            else:
                                self.zone_flashes[z] = max(self.zone_flashes[z], 0.5)
                            self.hand_last_hit[hand.label] = now
                            self.hand_in_zone[hk] = now
                        elif not was_inside:
                            self.hand_in_zone[hk] = now
                    else:
                        if was_inside:
                            del self.hand_in_zone[hk]

            fl = self.zone_flashes[z]
            hov = self.zone_hovered[z]
            ready = z in upcoming_zones
            active_vis = (fl > 0.1) or hov or ready

            bg_a = int(36 + 145 * fl + (30 if hov else 0) + (32 if ready else 0))
            bg_rgba = (col[0] // 2, col[1] // 2, col[2] // 2, min(230, bg_a + 60)) if active_vis else (18, 24, 36, 175)
            border_rgba = (255, 255, 255, 220) if fl > 0.2 else ((*col, 190) if (hov or ready) else (255, 255, 255, 42))

            pro.draw_card(
                screen,
                z_rect,
                bg_rgba=bg_rgba,
                border_rgba=border_rgba,
                radius=16,
                border_w=2 if active_vis else 1,
                shadow=False,
                accent_glow=col if (fl > 0.2 or ready) else None,
            )
            # Alt zarif renk çizgisi
            bar_r = pygame.Rect(z_rect.x + 28, z_rect.bottom - 14, z_rect.w - 56, 4)
            pygame.draw.rect(screen, (255, 255, 255) if fl > 0.25 else col, bar_r, border_radius=2)

        rhythm.update_sustain_holds(None, n_zones, any(self.zone_hovered), dt)
