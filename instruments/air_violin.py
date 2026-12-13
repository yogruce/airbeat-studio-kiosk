"""
KIOSK EDITION - KEMAN MODÜLÜ (Air Violin - Yüksek Oktav Solo + Çift Yönlü Arşe Darbeleri)
Çellodan tamamen ayrıştırılmış yapı:
- Sol üst bölgede 4 geniş TİZ melodi şeridi (Sol - Re - La - Mi / +1 Oktav parlak keman sesi).
- Sağ elde keskin yön değiştiren arşe (yay itme ← / yay çekme →) darbeleri net atak tetikler;
  yay hareket ettikçe ses kesintisiz uzar ve sol el titretmesiyle vibrato eklenir.
- Oyun Modunda ok işaretli (← İT / → ÇEK) 4 şerit akar!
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


class AirViolinInstrument:
    NAME = "KEMAN"

    LANE_LABELS = ["SOL (G)", "RE (D)", "LA (A)", "MI (E)"]

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.current_note_name: str = "Do"
        self.selected_lane: int = 1
        self.sustain_energy: float = 0.0
        self.prev_bow_vx: float = 0.0
        self.last_bow_attack: float = 0.0
        self.active_bow_dir: int = 0
        self.active_midi: int = 69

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
            if h.label == "Left" or h.palm_x < 0.46:
                left_hand = h
            else:
                right_hand = h

        if right_hand is None and left_hand is not None and len(active_hands) == 1:
            right_hand = left_hand

        # 1. SOL ÜST: 4 Geniş Tiz Keman Perde Şeridi (Aşağıdan Yukarıya Kalından İnceye)
        fret_x = 38
        fret_w = 210
        fret_top = int(self.height * 0.22)
        fret_bot = int(self.height * 0.72)
        slot_h = (fret_bot - fret_top) // n_lanes

        pitch_hand = left_hand if left_hand is not None else right_hand
        vibrato_amount = 0.18
        if pitch_hand is not None:
            hy = pitch_hand.landmarks_px[8][1] if len(pitch_hand.landmarks_px) > 8 else int(pitch_hand.palm_y * self.height)
            rel = (fret_bot - hy) / max(1, (fret_bot - fret_top))
            self.selected_lane = max(0, min(n_lanes - 1, int(rel * n_lanes)))
            vibrato_amount = float(min(1.0, 0.18 + pitch_hand.speed * 0.50))

        # Keman yüksek tiz register (+1 oktav, 2'şerli adım)
        note_idx = self.selected_lane * 2 + 2
        freq, note_name, solo_midi = quantizer.get_note_by_index(note_idx, octave_shift=1)
        chord_label, chord_midis = quantizer.get_diatonic_chord_by_index(note_idx, octave_shift=1)
        use_chord = quantizer.play_mode == PlayMode.CHORD_ONLY or (
            quantizer.play_mode == PlayMode.HYBRID and pitch_hand is not None and pitch_hand.open_fingers >= 4
        )
        self.current_note_name = f"Akor {chord_label}" if use_chord else note_name

        lane_colors = RhythmGameEngine.LANE_COLORS
        title_s = vfx.font_sm.render("KEMAN (OMUZ TIZ MELODI)", True, (255, 225, 110))
        screen.blit(title_s, (fret_x, fret_top - 26))
        for i in range(n_lanes):
            draw_i = (n_lanes - 1) - i
            ry = fret_top + draw_i * slot_h
            rect = pygame.Rect(fret_x, ry + 4, fret_w, slot_h - 8)
            is_sel = i == self.selected_lane
            l_col = lane_colors[i]
            pygame.draw.rect(screen, (l_col[0] // 3, l_col[1] // 3, l_col[2] // 3) if is_sel else (20, 26, 44), rect, border_radius=10)
            pygame.draw.rect(screen, (255, 255, 255) if is_sel else l_col, rect, width=4 if is_sel else 2, border_radius=10)
            _, ln_name, _ = quantizer.get_note_by_index(i * 2 + 2, octave_shift=1)
            t1 = vfx.font_md.render(f"{self.LANE_LABELS[i]} | {ln_name}", True, (255, 255, 255) if is_sel else l_col)
            screen.blit(t1, (rect.x + 14, rect.centery - t1.get_height() // 2))

        # 2. SAĞ EL ARŞE (YAY) FİZİĞİ VE HIZLI YÖN DEĞİŞİM ATAĞI
        game_on = rhythm is not None and rhythm.enabled
        bow_motion = 0.0
        bow_dir_now = 0
        bow_stroke_triggered = False

        if right_hand is not None:
            bow_motion = float(math.hypot(right_hand.vx, right_hand.vy))
            if abs(right_hand.vx) > 0.24:
                bow_dir_now = 1 if right_hand.vx > 0 else -1
                if (self.prev_bow_vx * right_hand.vx <= 0 or abs(right_hand.vx - self.prev_bow_vx) > 0.55) and (now - self.last_bow_attack) > 0.13:
                    bow_stroke_triggered = True
                    self.last_bow_attack = now
                    self.active_bow_dir = bow_dir_now
            self.prev_bow_vx = right_hand.vx

        if active_hands and bow_motion > 0.08:
            self.sustain_energy = max(self.sustain_energy * 0.94, min(1.0, 0.45 + bow_motion / 1.35))
        else:
            self.sustain_energy = max(0.0, self.sustain_energy - dt * 0.95)

        # Oyun Modu Değerlendirmesi (4 Tiz Şerit + Yay Yönü)
        play_freq = freq
        if game_on and bow_stroke_triggered:
            ok, judg, matched = rhythm.evaluate_hit(
                self.selected_lane, n_lanes, require_lane_match=True, bow_dir=bow_dir_now
            )
            if ok and matched is not None:
                self.active_midi = matched.event.midi + 12 if matched.event.midi < 68 else matched.event.midi
                play_freq = quantizer.midi_to_freq(self.active_midi)
                audio.trigger_violin_bow_attack(self.active_midi, velocity=0.92, pan=0.55)
                if right_hand is not None and len(right_hand.landmarks_px) > 8:
                    rx, ry = right_hand.landmarks_px[8]
                    vfx.spawn_hit_vfx(rx, ry, lane_colors[self.selected_lane], intensity=0.9, label=f"{matched.event.label} {judg}")
            else:
                audio.trigger_violin_bow_attack(solo_midi, velocity=0.45, pan=0.55)
        elif bow_stroke_triggered:
            self.active_midi = solo_midi
            audio.trigger_violin_bow_attack(solo_midi, velocity=0.85, pan=0.55)

        if not game_on:
            self.active_midi = solo_midi
            play_freq = freq
        elif self.active_midi > 0:
            play_freq = quantizer.midi_to_freq(self.active_midi)

        if self.sustain_energy > 0.04:
            audio.update_continuous(
                active=True,
                freq=play_freq,
                volume=self.sustain_energy * (0.65 if game_on else 1.0),
                timbre="violin",
                chord_midis=chord_midis if (use_chord and not game_on) else None,
                vibrato=vibrato_amount,
            )
            vfx.last_hit_note = self.current_note_name
        else:
            audio.update_continuous(active=False)

        # 3. OYUN MODU: 4 Keman Şeridi & Ok İşaretli Arşe Notaları
        if game_on:
            hw_x = int(self.width * 0.34)
            hw_w = int(self.width * 0.42)
            hw_top = int(self.height * 0.16)
            hit_y = int(self.height * 0.72)

            hw_s = pygame.Surface((hw_w, hit_y - hw_top + 55), pygame.SRCALPHA)
            hw_s.fill((14, 18, 34, 165))
            screen.blit(hw_s, (hw_x, hw_top))
            pygame.draw.rect(screen, (255, 205, 75), (hw_x, hw_top, hw_w, hit_y - hw_top + 55), 2, border_radius=12)

            col_w = hw_w // n_lanes
            for li in range(n_lanes):
                lx_c = hw_x + li * col_w + col_w // 2
                l_col = lane_colors[li]
                pygame.draw.line(screen, (l_col[0] // 2, l_col[1] // 2, l_col[2] // 2), (lx_c, hw_top + 10), (lx_c, hit_y + 36), 2)
                is_held = li == self.selected_lane
                pygame.draw.circle(screen, (255, 255, 255) if is_held else l_col, (lx_c, hit_y), 25 if is_held else 20, 4 if is_held else 2)

            lookahead = 4.0
            for st, beats_left, lane in rhythm.get_visible_notes(n_lanes, lookahead_beats=lookahead, past_beats=0.30):
                if st.status == "hit":
                    continue
                lx_c = hw_x + lane * col_w + col_w // 2
                ny = int(hit_y - (beats_left / lookahead) * (hit_y - hw_top - 20))
                l_col = lane_colors[lane] if st.status != "missed" else (90, 90, 105)
                if hw_top <= ny <= hit_y + 34:
                    pygame.draw.circle(screen, l_col, (lx_c, ny), 21)
                    pygame.draw.circle(screen, (255, 255, 255), (lx_c, ny), 21, 3)
                    arrow = "CEK ->" if st.event.bow_dir >= 0 else "<- IT"
                    a_txt = vfx.font_xs.render(arrow, True, (10, 15, 25))
                    screen.blit(a_txt, (lx_c - a_txt.get_width() // 2, ny - a_txt.get_height() // 2))

        # 4. Sağ El Keman Yayı Çizimi (El uzerinde takip dairesi yok)
        if right_hand is not None and len(right_hand.landmarks_px) > 8 and vfx.show_hand_skeleton:
            rx, ry = right_hand.landmarks_px[8]
            bow_col = (255, 235, 90) if self.sustain_energy > 0.1 else (140, 190, 235)
            pygame.draw.line(screen, (180, 110, 45), (rx - 140, ry - 45), (rx + 180, ry + 55), 8)
            pygame.draw.line(screen, bow_col, (rx - 140, ry - 45), (rx + 180, ry + 55), 3)

        h_msg = (
            "OYUN MODU: Sol elle teli tut, sag elle <- IT / -> CEK yay darbesi vur!"
            if game_on
            else f"KEMAN SERBEST | Nota: {self.current_note_name} | Yay Enerjisi: %{int(self.sustain_energy * 100)}"
        )
        hs = vfx.font_sm.render(h_msg, True, (255, 230, 130))
        screen.blit(hs, (self.width // 2 - hs.get_width() // 2, int(self.height * 0.88)))
