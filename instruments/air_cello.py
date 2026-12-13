"""
KIOSK EDITION - ÇELLO MODÜLÜ (Air Cello - Sakin Merkez Çello Sahnesi & Derin Yay)
Kemandan tamamen ayrı tasarım:
- Sol tarafta 4 geniş BAS / HARMONİ kutusu (octave_shift = -1).
- Ekran merkezinde dikey 4 telli sıcak Çello gövdesi + pürüzsüz yatay yay çekme çubuğu.
- Oyun Modunda çello köprüsü üzerinde yatay akan ritim/yay barı görünür; karışık dikey şerit yığını yoktur.
"""

import math
import time
from typing import List, Optional
import pygame

from core.audio_engine import AudioEngine
from core.hand_tracker import HandPhysicsState
from core.rhythm_game import RhythmGameEngine
from core.scale_quantizer import PlayMode, ScaleQuantizer
from ui.vfx_renderer import VFXRenderer


class AirCelloInstrument:
    NAME = "CELLO"

    LANE_LABELS = ["1. DERIN BAS", "2. ALT BAS", "3. ORTA BAS", "4. HARMONI"]

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.current_note_name: str = "Do2"
        self.selected_lane: int = 0
        self.sustain_energy: float = 0.0
        self.active_midi: int = 48
        self.bow_hit_cooldown: float = 0.0

    def update_and_render(
        self,
        screen: pygame.Surface,
        active_hands: List[HandPhysicsState],
        audio: AudioEngine,
        quantizer: ScaleQuantizer,
        vfx: VFXRenderer,
        dt: float,
        rhythm: Optional[RhythmGameEngine] = None,
    ) -> None:
        now = time.perf_counter()
        n_lanes = 4
        left_hand: Optional[HandPhysicsState] = None
        right_hand: Optional[HandPhysicsState] = None
        for h in active_hands:
            if h.label == "Left" or h.palm_x < 0.45:
                left_hand = h
            else:
                right_hand = h

        if right_hand is None and left_hand is not None and len(active_hands) == 1:
            right_hand = left_hand

        # 1. SOL TARAF: 4 Genis Cello Bas/Harmoni Kutusu
        fret_x = 34
        fret_w = 235
        fret_top = int(self.height * 0.24)
        fret_bot = int(self.height * 0.84)
        slot_h = (fret_bot - fret_top) // n_lanes

        pitch_hand = left_hand if left_hand is not None else right_hand
        if pitch_hand is not None:
            hy = pitch_hand.landmarks_px[8][1] if len(pitch_hand.landmarks_px) > 8 else int(pitch_hand.palm_y * self.height)
            rel = (fret_bot - hy) / max(1, (fret_bot - fret_top))
            self.selected_lane = max(0, min(n_lanes - 1, int(rel * n_lanes)))

        # Derin Cello Oktavi (-1 oktav)
        note_idx = self.selected_lane * 2
        freq, note_name, base_midi = quantizer.get_note_by_index(note_idx, octave_shift=-1)
        chord_label, chord_midis = quantizer.get_diatonic_chord_by_index(note_idx, octave_shift=-1)
        use_chord = quantizer.play_mode != PlayMode.NOTE_ONLY or (pitch_hand is not None and pitch_hand.open_fingers >= 4)
        self.current_note_name = f"Cello {chord_label}" if use_chord else note_name

        cello_colors = [
            (255, 125, 55),
            (255, 175, 65),
            (235, 130, 210),
            (130, 210, 255),
        ]

        game_on = rhythm is not None and rhythm.enabled
        # Oyun modunda siradaki hedef bas kutusunu bul (parlatmak icin)
        next_target_lane = -1
        if game_on:
            for st, beats_left, lane in rhythm.get_visible_notes(n_lanes, lookahead_beats=2.5, past_beats=0.25):
                if st.status in ("pending", "holding"):
                    next_target_lane = lane
                    break

        title_s = vfx.font_sm.render("CELLO · DERIN BAS & HARMONI", True, (255, 195, 110))
        screen.blit(title_s, (fret_x, fret_top - 26))

        for i in range(n_lanes):
            draw_i = (n_lanes - 1) - i
            ry = fret_top + draw_i * slot_h
            rect = pygame.Rect(fret_x, ry + 5, fret_w, slot_h - 10)
            is_sel = i == self.selected_lane
            is_target = i == next_target_lane
            c_col = cello_colors[i]
            bg_rgba = (*c_col, 85) if is_sel else ((42, 34, 24, 200) if is_target else (18, 22, 38, 190))
            vfx.draw_glass_panel(
                screen,
                rect,
                bg_rgba=bg_rgba,
                border_rgb=(255, 255, 255) if is_sel else ((255, 225, 95) if is_target else c_col),
                radius=12,
                border_w=3 if (is_sel or is_target) else 1,
            )
            _, cn_name, _ = quantizer.get_note_by_index(i * 2, octave_shift=-1)
            t1 = vfx.font_md.render(self.LANE_LABELS[i], True, (255, 255, 255) if is_sel else c_col)
            t2 = vfx.font_xs.render(f"Bas Nota: {cn_name}", True, (235, 225, 210))
            screen.blit(t1, (rect.x + 14, rect.y + 12))
            screen.blit(t2, (rect.x + 14, rect.y + 44))

        # 2. YATAY YAY CEKME FIZIGI
        bow_motion = 0.0
        if right_hand is not None:
            bow_motion = float(math.hypot(right_hand.vx * 1.15, right_hand.vy * 0.55))
        if left_hand is not None and left_hand is not right_hand:
            bow_motion = max(bow_motion, float(left_hand.speed * 0.35))

        is_bowing = bool(active_hands) and bow_motion > 0.055
        if is_bowing:
            self.sustain_energy = max(self.sustain_energy * 0.96, min(1.0, 0.50 + bow_motion / 1.15))
        else:
            self.sustain_energy = max(0.0, self.sustain_energy - dt * 0.65)

        play_freq = freq
        active_harm = chord_midis if use_chord else [base_midi, base_midi + 7]

        # 3. SAKIN MERKEZ CELLO GOVDESI & 4 KALIN TEL (Kemanla veya highway ile karismaz)
        cello_cx = int(self.width * 0.62)
        cello_top = int(self.height * 0.20)
        cello_bot = int(self.height * 0.80)
        body_rect = pygame.Rect(cello_cx - 175, cello_top, 350, cello_bot - cello_top)
        vfx.draw_glass_panel(screen, body_rect, bg_rgba=(32, 20, 18, 130), border_rgb=(215, 145, 75), radius=48, border_w=2)

        # 4 kalin cello teli (C-G-D-A gorunumu)
        for s_i in range(4):
            sx = cello_cx - 72 + s_i * 48
            is_act_str = (s_i == self.selected_lane)
            s_col = (255, 235, 140) if (is_act_str and self.sustain_energy > 0.08) else cello_colors[s_i]
            w_s = 5 if is_act_str else 3
            vib_x = int(math.sin(now * 42.0 + s_i) * self.sustain_energy * 6.0) if is_act_str else 0
            pygame.draw.line(screen, s_col, (sx, cello_top + 22), (sx + vib_x, cello_bot - 22), w_s)

        # Yatay Cello Koprusu & Yay Enerjisi Bari
        bridge_y = int(self.height * 0.54)
        bar_rect = pygame.Rect(cello_cx - 210, bridge_y - 18, 420, 36)
        vfx.draw_glass_panel(screen, bar_rect, bg_rgba=(16, 20, 36, 205), border_rgb=(255, 185, 85), radius=12, border_w=2)
        fill_w = int((bar_rect.w - 8) * self.sustain_energy)
        if fill_w > 4:
            pygame.draw.rect(screen, (255, 175, 60), (bar_rect.x + 4, bar_rect.y + 4, fill_w, bar_rect.h - 8), border_radius=9)
        e_lbl = vfx.font_xs.render(f"YAY CEKIS ENERJISI · %{int(self.sustain_energy * 100)}", True, (255, 255, 255))
        screen.blit(e_lbl, (bar_rect.centerx - e_lbl.get_width() // 2, bar_rect.centery - e_lbl.get_height() // 2))

        # 4. OYUN MODU: Yatay Kopru Ritim Seridi (Karisik dikey şerit yok!)
        if game_on:
            if is_bowing and (now - self.bow_hit_cooldown) > 0.22:
                ok, judg, matched = rhythm.evaluate_hit(self.selected_lane, n_lanes, require_lane_match=True)
                if not ok:
                    ok, judg, matched = rhythm.evaluate_hit(self.selected_lane, n_lanes, require_lane_match=False)
                if ok and matched is not None:
                    self.active_midi = max(36, matched.event.midi - 12)
                    self.bow_hit_cooldown = now
                    vfx.spawn_hit_vfx(cello_cx, bridge_y, cello_colors[self.selected_lane], intensity=0.85, label=f"Cello {judg}")

            holding = rhythm.update_sustain_holds(self.selected_lane, n_lanes, is_bowing, dt)
            if holding is not None:
                self.active_midi = max(36, holding.event.midi - 12)

            play_freq = quantizer.midi_to_freq(self.active_midi)
            active_harm = [self.active_midi, self.active_midi + 7]

            # Yatay akan kopru ritim bandi (sagdan sola merkeze gelir)
            cue_rect = pygame.Rect(cello_cx - 210, cello_top + 18, 420, 56)
            vfx.draw_glass_panel(screen, cue_rect, bg_rgba=(14, 18, 34, 215), border_rgb=(0, 210, 255), radius=12, border_w=1)
            hit_x = cue_rect.x + 76
            pygame.draw.line(screen, (255, 235, 120), (hit_x, cue_rect.y + 6), (hit_x, cue_rect.bottom - 6), 3)

            lookahead = 3.5
            for st, beats_left, lane in rhythm.get_visible_notes(n_lanes, lookahead_beats=lookahead, past_beats=0.30):
                if st.status == "hit":
                    continue
                nx = int(hit_x + (beats_left / lookahead) * (cue_rect.right - hit_x - 24))
                c_col = cello_colors[lane % n_lanes] if st.status != "missed" else (90, 90, 105)
                tail_w = max(24, int((max(0.45, st.event.duration_beats) / lookahead) * (cue_rect.right - hit_x - 24)))
                pill_x = max(cue_rect.x + 8, nx)
                pill_end = min(cue_rect.right - 8, nx + tail_w)
                if pill_end > cue_rect.x + 12:
                    pygame.draw.rect(screen, c_col, (pill_x, cue_rect.centery - 12, max(20, pill_end - pill_x), 24), border_radius=8)
                    pygame.draw.rect(screen, (255, 255, 255), (pill_x, cue_rect.centery - 12, max(20, pill_end - pill_x), 24), 2, border_radius=8)
                    lbl_n = vfx.font_xs.render(f"{lane + 1}:{st.event.label}", True, (12, 16, 26))
                    screen.blit(lbl_n, (pill_x + 8, cue_rect.centery - lbl_n.get_height() // 2))

        if self.sustain_energy > 0.04:
            audio.update_continuous(
                active=True,
                freq=play_freq,
                volume=self.sustain_energy,
                timbre="cello",
                chord_midis=active_harm if use_chord else None,
                vibrato=0.22,
            )
            vfx.last_hit_note = self.current_note_name
        else:
            audio.update_continuous(active=False)

        h_msg = (
            "OYUN MODU: Sol elle yanan bas kutusunu sec, sag elle yatay yayi cek!"
            if game_on
            else f"CELLO SERBEST | {self.current_note_name} | Sol: Bas Kutusu · Sag: Yatay Yay"
        )
        hs = vfx.font_sm.render(h_msg, True, (255, 215, 130))
        screen.blit(hs, (self.width // 2 - hs.get_width() // 2, int(self.height * 0.88)))
