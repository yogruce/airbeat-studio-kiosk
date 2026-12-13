"""
KIOSK EDITION - HANDPAN / MARİMBA MODÜLÜ (Saksafon Yerine Seçenek 3)
- Vurmalı ama melodik akustik enstrüman! Ping-pong sustain bozulması yoktur; her vuruşta
  sıcak ve kristal netliğinde Handpan/Marimba çınlaması üretir.
- Ekran ortasında 8 büyük dairesel ton bölgesi (1 merkez Ding + 7 dairesel nota yaprağı).
- İki elin işaret parmağı/avucuyla vurmalı şekilde çok kolay çalınır; Oyun Modunda hedef
  bölme üzerine daralan altın/turkuaz ritim halkası gelir!
"""

import math
import time
from typing import Dict, List, Optional, Tuple
import pygame

from core.audio_engine import AudioEngine
from core.hand_tracker import HandPhysicsState
from core.looper import LiveLooper
from core.rhythm_game import RhythmGameEngine
from core.scale_quantizer import ScaleQuantizer
from ui.vfx_renderer import VFXRenderer, VisualMode


class AirHandpanInstrument:
    NAME = "HANDPAN"

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.num_fields = 8
        self.flashes: List[float] = [0.0] * self.num_fields
        self.hand_inside: Dict[Tuple[str, int], float] = {}
        self.hand_last_hit: Dict[str, float] = {}
        self.hovered: List[bool] = [False] * self.num_fields

    def _get_field_layout(self) -> List[Tuple[int, int, int, Tuple[int, int, int]]]:
        """Merkez Ding (0) + etrafında 7 geniş dairesel Handpan ton alanı döndürür."""
        cx = self.width // 2
        cy = int(self.height * 0.52)
        ring_r = 205
        colors = [
            (255, 205, 65),   # 0: Merkez Ding (Kalın Kök Nota)
            (0, 235, 255),    # 1
            (80, 250, 165),   # 2
            (255, 110, 190),  # 3
            (130, 175, 255),  # 4
            (255, 155, 55),   # 5
            (195, 120, 255),  # 6
            (255, 240, 100),  # 7
        ]
        fields: List[Tuple[int, int, int, Tuple[int, int, int]]] = [(cx, cy, 78, colors[0])]
        for i in range(7):
            ang = -math.pi * 0.5 + i * (math.tau / 7.0)
            fx = int(cx + math.cos(ang) * ring_r * 1.18)
            fy = int(cy + math.sin(ang) * ring_r * 0.84)
            fields.append((fx, fy, 64, colors[i + 1]))
        return fields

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
        now = time.perf_counter()
        fields = self._get_field_layout()
        game_on = rhythm is not None and rhythm.enabled

        # Handpan dış gövde çemberi
        cx = self.width // 2
        cy = int(self.height * 0.52)
        if vfx.visual_mode != VisualMode.PERFORMANCE_MINIMAL:
            body_s = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            pygame.draw.ellipse(body_s, (30, 38, 56, 130), (cx - 320, cy - 245, 640, 490))
            pygame.draw.ellipse(body_s, (255, 200, 90, 190), (cx - 320, cy - 245, 640, 490), 3)
            screen.blit(body_s, (0, 0))

        self.hovered = [False] * self.num_fields

        # 1. Ton Bölgelerini Güncelle (Yalnızca kasıtlı aşağı vuruşla çal, üzerinden geçerken çalma!)
        for f_idx, (fx, fy, rad, f_col) in enumerate(fields):
            self.flashes[f_idx] = max(0.0, self.flashes[f_idx] - dt * 3.8)
            _, note_name, midi_note = quantizer.get_note_by_index(f_idx, octave_shift=0)
            pan = float(max(0.15, min(0.85, fx / float(self.width))))

            for hand in active_hands:
                if len(hand.landmarks_px) <= 8:
                    continue
                tx, ty = hand.landmarks_px[8]
                dist = math.hypot(tx - fx, ty - fy)
                key = (hand.label, f_idx)
                was_inside = key in self.hand_inside
                last_t = self.hand_inside.get(key, 0.0)
                last_hand_hit = self.hand_last_hit.get(hand.label, 0.0)

                if dist <= rad * 1.05:
                    self.hovered[f_idx] = True
                    # Yanal gecislerde (vx buyukse) asla tetikleme; dikey asagi vurus gerektir
                    f1_vy = hand.fingers[1].vy if len(hand.fingers) > 1 else 0.0
                    eff_vy = max(hand.vy, f1_vy)
                    downward_tap = (eff_vy > 0.36) and (eff_vy > abs(hand.vx) * 1.15)
                    strike_tap = (hand.is_downstroke_strike or (len(hand.fingers) > 1 and hand.fingers[1].is_downstroke_strike)) and (eff_vy > 0.18) and (abs(hand.vx) < 0.70)

                    if (downward_tap or strike_tap) and ((now - last_t) > 0.16) and ((now - last_hand_hit) > 0.11):
                        vel = float(min(1.0, max(0.58, eff_vy / 2.0)))

                        played_chart = False
                        if game_on:
                            ok, judg, matched = rhythm.evaluate_hit(f_idx, self.num_fields, require_lane_match=True)
                            if ok and matched is not None:
                                played_chart = True
                                ev = matched.event
                                audio.trigger_handpan_note(ev.midi, velocity=vel, pan=pan)
                                vfx.spawn_hit_vfx(fx, fy, f_col, intensity=vel, label=f"{ev.label} {judg}")

                        if not played_chart:
                            audio.trigger_handpan_note(midi_note, velocity=vel, pan=pan)
                            vfx.spawn_hit_vfx(fx, fy, f_col, intensity=vel, label=note_name)

                        self.flashes[f_idx] = 1.0
                        self.hand_inside[key] = now
                        self.hand_last_hit[hand.label] = now
                    elif not was_inside:
                        self.hand_inside[key] = last_t
                else:
                    if was_inside:
                        del self.hand_inside[key]

            flash = self.flashes[f_idx]
            is_hov = self.hovered[f_idx]
            r_draw = int(rad * (1.0 + 0.12 * flash + (0.04 if is_hov else 0.0)))
            if vfx.visual_mode != VisualMode.PERFORMANCE_MINIMAL:
                fs = pygame.Surface((r_draw * 2 + 10, r_draw * 2 + 10), pygame.SRCALPHA)
                alpha = int(50 + 150 * flash + (45 if is_hov else 0))
                pygame.draw.circle(fs, (f_col[0], f_col[1], f_col[2], min(230, alpha)), (r_draw + 5, r_draw + 5), r_draw)
                screen.blit(fs, (fx - r_draw - 5, fy - r_draw - 5))

            border_c = (255, 255, 255) if (flash > 0.25 or is_hov) else f_col
            pygame.draw.circle(screen, border_c, (fx, fy), r_draw, 4 if flash > 0.2 else (3 if is_hov else 2))
            lbl = vfx.font_md.render(note_name, True, (255, 255, 255))
            screen.blit(lbl, (fx - lbl.get_width() // 2, fy - lbl.get_height() // 2))

        # 2. OYUN MODU: Hedef Ton Bölgesine Daralan Altın/Turkuaz Halkalar
        if game_on:
            lookahead = 2.5
            visible = rhythm.get_visible_notes(self.num_fields, lookahead_beats=lookahead, past_beats=0.25)
            for st, beats_left, f_idx in visible:
                if st.status != "pending":
                    continue
                fx, fy, rad, f_col = fields[f_idx]
                ratio = max(0.0, min(1.0, beats_left / lookahead))
                app_r = int(rad + ratio * 92)
                ring_col = (255, 255, 255) if beats_left <= 0.28 else f_col
                pygame.draw.circle(screen, ring_col, (fx, fy), app_r, 5 if beats_left <= 0.28 else 3)

        h_msg = (
            "OYUN MODU: Halkanin daraldigi Handpan dairesine parmak/avuc ile vur!"
            if game_on
            else "HANDPAN / MARIMBA SERBEST | Iki elinle dairelere vurarak kristal melodi cal"
        )
        hs = vfx.font_sm.render(h_msg, True, (255, 235, 130))
        screen.blit(hs, (self.width // 2 - hs.get_width() // 2, int(self.height * 0.88)))
