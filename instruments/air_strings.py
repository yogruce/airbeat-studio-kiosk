"""
LAZER TEL / SANAL ARP-GİTAR MODÜLÜ (Air Strings — Pinch-to-String, Live Pitch-Bend & Multi-Finger Pluck)
---------------------------------------------------------------------------------------------------------
Videodaki "Havaya Tel Germe ve Çalma" (Pinch & Stretch Air Strings) sisteminin birebir fizik motoru:
1. İKİ EL ÇİMDİK (Pinch & Stretch) İLE HAVAYA TEL GERME:
   - Her iki elinizin Başparmak (4) ve İşaret Parmağı (8) uçlarını birleştirip (çimdik/pinch)
     iki yana çektiğinizde ellerinizin arasında cetvel çentikli bir tel uzar.
   - Çimdiği bıraktığınız anda tel havada asılı kalır! İstediğiniz açıda ve boyutta
     istediğiniz kadar (1'den 16'ya kadar) tel çizebilirsiniz.
2. UÇ NOKTADAN TUTUP BOYUNU / NOTASINI CANLI DEĞİŞTİRME (Live Pitch-Bend & Resize):
   - Havada asılı duran herhangi bir telin uç noktalarından birini tek elinizle çimdikleyip
     çektiğinizde veya kısalttığınızda telin boyu ve frekansı (notası) canlı olarak değişir:
     * Kısa Tel = İnce / Yüksek Frekanslı Nota
     * Uzun Tel = Kalın / Düşük Frekanslı Nota
   - Bir elinizle telin ucunu tutup boyunu değiştirirken diğer elinizin parmaklarıyla teli
     çekerek tek tel üzerinde gerçek zamanlı solo melodi çalabilirsiniz!
3. 10 PARMAKLA ÇOKLU TEL ÇEKME (Multi-Finger Pluck), DALGA FİZİĞİ VE KIVILCIM YAĞMURU:
   - Herhangi bir parmak ucunuz (10 parmak bağımsız kesişim testi) bir telin üzerinden geçtiğinde
     tel çekilir (pluck), neon duran dalga (standing wave) formunda titreşir ve yerçekimli
     akustik kıvılcımlar saçarak gerçek çelik telli gitar/arp sesi üretir.
"""

from dataclasses import dataclass, field
import math
import random
import time
from typing import Dict, List, Optional, Tuple
import pygame

from core.audio_engine import AudioEngine
from core.hand_tracker import FINGER_TIP_IDS, HAND_CONNECTIONS, HandPhysicsState
from core.looper import LiveLooper
from core.scale_quantizer import ScaleQuantizer
from ui.vfx_renderer import VFXRenderer


# Videodaki neon tel titreşim renk paleti (Pembe/Magenta, Elektrik Cyan, Lazer Lime, Altın, Mor)
STRING_NEON_PALETTE: List[Tuple[int, int, int]] = [
    (255, 110, 230),  # Neon Pembe / Magenta
    (95, 245, 255),   # Elektrik Cyan
    (195, 255, 95),   # Lazer Lime / Sarı-Yeşil
    (255, 220, 95),   # Sıcak Altın / Kehribar
    (185, 130, 255),  # Neon Mor / Violet
    (110, 255, 185),  # Zümrüt Turkuaz
]


@dataclass
class SparkParticle:
    """Tel çekildiğinde (pluck) tel boyunca saçılan yerçekimli parlak kıvılcım taneciği."""
    x: float
    y: float
    vx: float
    vy: float
    color: Tuple[int, int, int]
    size: float
    life: float = 1.0
    max_life: float = 1.0


@dataclass
class FloatingAirString:
    """Havada asılı duran, uçlarından tutulup uzatılabilen ve parmakla çekilebilen sanal tel."""
    uid: int
    p1: Tuple[float, float]
    p2: Tuple[float, float]
    color: Tuple[int, int, int]
    vibration: float = 0.0
    pluck_t: float = 0.5         # Telin hangi noktasından çekildiği (0.0 .. 1.0)
    pluck_sign: float = 1.0      # Çekilme yönü (+1 veya -1)
    phase: float = 0.0
    last_pluck_time: float = 0.0
    last_midi: float = 60.0
    last_note_label: str = "Do"
    # Hangi el hangi ucu tutuyor? ("Left" veya "Right" -> endpoint 1 veya 2)
    grabbed_end_by_hand: Dict[str, int] = field(default_factory=dict)

    @property
    def length_px(self) -> float:
        return float(math.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]))


class AirStringsInstrument:
    NAME = "LAZER TEL"

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.strings: List[FloatingAirString] = []
        self.next_uid: int = 1
        self.sparks: List[SparkParticle] = []

        # Çimdik (Pinch) durumu ve histerezis takibi
        self.hand_pinching: Dict[str, bool] = {"Left": False, "Right": False}
        self.hand_pinch_pt: Dict[str, Tuple[float, float]] = {
            "Left": (width * 0.3, height * 0.5),
            "Right": (width * 0.7, height * 0.5),
        }

        # İki el çimdikle yeni tel oluşturma önizleme durumu
        self.creating_new_string: bool = False
        self.create_p1: Tuple[float, float] = (0.0, 0.0)
        self.create_p2: Tuple[float, float] = (0.0, 0.0)

        # Parmak uçlarının önceki karedeki piksel koordinatları: (hand_label, finger_idx) -> (x, y)
        self.prev_finger_pts: Dict[Tuple[str, int], Tuple[float, float]] = {}
        # Aynı parmağın aynı teli milisaniyeler içinde tekrar tetiklemesini önleyen soğuma tablosu
        self.pluck_cooldowns: Dict[Tuple[int, str, int], float] = {}

        # Frekans modu: False = Gam Kilitli (Her boy her zaman uyumlu nota), True = Serbest Akustik Frekans (Pitch-Bend)
        self.continuous_pitch_mode: bool = False
        self.show_video_skeleton: bool = True

        # Üst aksiyon butonları
        self.action_rects: Dict[str, pygame.Rect] = {}
        self.last_btn_trigger: float = 0.0

    def clear_strings(self) -> None:
        self.strings.clear()
        self.creating_new_string = False

    def undo_last_string(self) -> None:
        if self.strings:
            self.strings.pop()

    def spawn_preset_harp(self, quantizer: ScaleQuantizer) -> None:
        """Kullanıcı tek tuşla hazır çoklu tel dizilimi isterse 7 adet açılı tel yerleştirir."""
        self.strings.clear()
        preset_coords = [
            ((370, 185), (840, 220)),   # Üst kısa/orta tel
            ((280, 275), (960, 240)),   # Üst-orta uzun çapraz tel
            ((350, 355), (890, 310)),   # Orta tel
            ((220, 445), (995, 295)),   # Büyük diyagonal tel
            ((430, 465), (885, 535)),   # Alt çapraz kısa tel
            ((260, 560), (950, 515)),   # Alt geniş tel
            ((190, 625), (1040, 595)),  # En alt bas tel
        ]
        for idx, (p1, p2) in enumerate(preset_coords):
            col = STRING_NEON_PALETTE[idx % len(STRING_NEON_PALETTE)]
            s = FloatingAirString(
                uid=self.next_uid,
                p1=(float(p1[0]), float(p1[1])),
                p2=(float(p2[0]), float(p2[1])),
                color=col,
            )
            self.next_uid += 1
            midi_f, lbl = self._compute_string_pitch(s.length_px, quantizer)
            s.last_midi = midi_f
            s.last_note_label = lbl
            self.strings.append(s)

    def _compute_string_pitch(self, length_px: float, quantizer: ScaleQuantizer) -> Tuple[float, str]:
        """
        Telin piksel uzunluğuna (length_px) göre nota ve MIDI frekansını hesaplar.
        Kısa tel -> İnce (yüksek) nota, Uzun tel -> Kalın (düşük) nota (Tıpkı gerçek tel fiziği ve videodaki gibi!).
        """
        min_len = 95.0
        max_len = 880.0
        clamped_l = max(min_len, min(max_len, length_px))
        shortness = 1.0 - ((clamped_l - min_len) / (max_len - min_len))
        curve = shortness ** 1.08

        scale = quantizer.current_scale
        intervals = scale["intervals"]
        n_steps = len(intervals)

        if self.continuous_pitch_mode:
            midi_low = float(scale["root"] - 7)
            midi_high = float(scale["root"] + 28)
            midi_float = midi_low + curve * (midi_high - midi_low)
            nearest_midi = int(round(midi_float))
            base_name = quantizer.midi_to_name(nearest_midi, show_octave=True)
            return midi_float, base_name
        else:
            idx = int(round(curve * (n_steps - 1)))
            idx = max(0, min(n_steps - 1, idx))
            _, note_name, midi_int = quantizer.get_note_by_index(idx, octave_shift=0)
            return float(midi_int), note_name

    def _update_pinch_states(self, active_hands: List[HandPhysicsState]) -> Dict[str, HandPhysicsState]:
        """Her iki el için çimdik (Başparmak #4 + İşaret #8 birleşimi) durumunu histerezis ile günceller."""
        seen_labels = set()
        hand_map: Dict[str, HandPhysicsState] = {}

        for h in active_hands:
            if len(h.landmarks_px) <= 8:
                continue
            seen_labels.add(h.label)
            hand_map[h.label] = h
            p4 = h.landmarks_px[4]
            p8 = h.landmarks_px[8]
            dist_px = math.hypot(p4[0] - p8[0], p4[1] - p8[1])
            mid_pt = ((p4[0] + p8[0]) * 0.5, (p4[1] + p8[1]) * 0.5)

            prev_pt = self.hand_pinch_pt.get(h.label, mid_pt)
            smooth_pt = (prev_pt[0] * 0.30 + mid_pt[0] * 0.70, prev_pt[1] * 0.30 + mid_pt[1] * 0.70)
            self.hand_pinch_pt[h.label] = smooth_pt

            was_pinching = self.hand_pinching.get(h.label, False)
            if not was_pinching:
                is_now = (h.pinch_distance < 0.068) or (dist_px < 58.0)
            else:
                is_now = (h.pinch_distance < 0.095) or (dist_px < 84.0)
            self.hand_pinching[h.label] = is_now

        for lbl in ("Left", "Right"):
            if lbl not in seen_labels:
                self.hand_pinching[lbl] = False

        return hand_map

    def _spawn_pluck_sparks(
        self,
        string_obj: FloatingAirString,
        pluck_x: float,
        pluck_y: float,
        finger_vx: float,
        finger_vy: float,
        intensity: float,
    ) -> None:
        """Videodaki gibi tel çekildiğinde tel boyunca ve çekilme noktasından aşağı süzülen kıvılcımlar üretir."""
        count = int(28 + 32 * intensity)
        dx = string_obj.p2[0] - string_obj.p1[0]
        dy = string_obj.p2[1] - string_obj.p1[1]

        for i in range(count):
            if i < int(count * 0.65):
                t = max(0.05, min(0.95, string_obj.pluck_t + random.gauss(0.0, 0.08)))
            else:
                t = random.uniform(0.08, 0.92)

            sx = string_obj.p1[0] + dx * t + random.uniform(-4.0, 4.0)
            sy = string_obj.p1[1] + dy * t + random.uniform(-4.0, 4.0)

            ang = random.uniform(0.0, math.tau)
            spd = random.uniform(45.0, 260.0) * intensity
            vx = math.cos(ang) * spd + finger_vx * 0.18
            vy = math.sin(ang) * spd + finger_vy * 0.18 - random.uniform(20.0, 95.0)

            if random.random() < 0.65:
                col = (255, 250, random.randint(185, 245))
            else:
                col = string_obj.color

            life = random.uniform(0.45, 0.95)
            self.sparks.append(
                SparkParticle(
                    x=sx,
                    y=sy,
                    vx=vx,
                    vy=vy,
                    color=col,
                    size=random.uniform(2.2, 4.8),
                    life=life,
                    max_life=life,
                )
            )

    @staticmethod
    def _segment_crossing_test(
        a1: Tuple[float, float],
        a2: Tuple[float, float],
        b1: Tuple[float, float],
        b2: Tuple[float, float],
    ) -> Optional[Tuple[float, float, float, float]]:
        """
        Parmak hareket vektörü (a1 -> a2) ile tel doğru parçası (b1 -> b2) kesişiyor mu kontrol eder.
        Dönüş: (kesişim_x, kesişim_y, tel_üzerindeki_oran_t, çekme_yönü_sign) veya None.
        """
        sx = b2[0] - b1[0]
        sy = b2[1] - b1[1]
        s_len = math.hypot(sx, sy)
        if s_len < 30.0:
            return None

        ux, uy = sx / s_len, sy / s_len
        nx, ny = -uy, ux

        d1 = (a1[0] - b1[0]) * nx + (a1[1] - b1[1]) * ny
        d2 = (a2[0] - b1[0]) * nx + (a2[1] - b1[1]) * ny

        p1_proj = ((a1[0] - b1[0]) * ux + (a1[1] - b1[1]) * uy) / s_len
        p2_proj = ((a2[0] - b1[0]) * ux + (a2[1] - b1[1]) * uy) / s_len

        crossed = (d1 * d2 <= 0.0) and (abs(d1 - d2) >= 3.5)
        near_swipe = (abs(d2) < 13.0 and abs(d1) >= 13.0 and abs(d1 - d2) >= 6.0)

        if not (crossed or near_swipe):
            return None

        denom = abs(d1) + abs(d2)
        alpha = abs(d1) / denom if denom > 1e-5 else 0.5
        t_string = p1_proj + alpha * (p2_proj - p1_proj)

        if not (0.04 <= t_string <= 0.96):
            return None

        ix = b1[0] + sx * t_string
        iy = b1[1] + sy * t_string
        sign = 1.0 if (d2 - d1) >= 0.0 else -1.0
        return ix, iy, float(t_string), sign

    def handle_mouse_click(self, mx: int, my: int, quantizer: ScaleQuantizer, vfx: VFXRenderer) -> bool:
        """Ekran üstü kontrol kapsüllerine fare ile tıklandığında çalıştırılır."""
        for key, rect in self.action_rects.items():
            if rect.collidepoint(mx, my):
                self._trigger_action(key, quantizer, vfx, rect.centerx, rect.centery)
                return True
        return False

    def _trigger_action(
        self,
        key: str,
        quantizer: ScaleQuantizer,
        vfx: VFXRenderer,
        cx: int,
        cy: int,
    ) -> None:
        if key == "pitch_mode":
            self.continuous_pitch_mode = not self.continuous_pitch_mode
            lbl = "SERBEST FREKANS (Pitch-Bend)" if self.continuous_pitch_mode else "GAM KILITLI NOTA"
            vfx.spawn_hit_vfx(cx, cy, (0, 240, 255), intensity=0.65, label=lbl)
        elif key == "preset_harp":
            self.spawn_preset_harp(quantizer)
            vfx.spawn_hit_vfx(cx, cy, (195, 255, 95), intensity=0.75, label="7 TEL ARP DIZILDI!")
        elif key == "undo":
            self.undo_last_string()
            vfx.spawn_hit_vfx(cx, cy, (255, 200, 90), intensity=0.55, label="SON TEL SILINDI")
        elif key == "clear":
            self.clear_strings()
            vfx.spawn_hit_vfx(cx, cy, (255, 95, 140), intensity=0.65, label="TUM TELLER TEMIZLENDI")

    def update_and_render(
        self,
        screen: pygame.Surface,
        active_hands: List[HandPhysicsState],
        audio: AudioEngine,
        quantizer: ScaleQuantizer,
        vfx: VFXRenderer,
        looper: LiveLooper,
        dt: float,
        rhythm=None,
    ) -> None:
        now = time.perf_counter()

        keys = pygame.key.get_pressed()
        if (now - self.last_btn_trigger) > 0.32:
            if keys[pygame.K_p]:
                self._trigger_action("pitch_mode", quantizer, vfx, self.width // 2, 125)
                self.last_btn_trigger = now
            elif keys[pygame.K_h]:
                self._trigger_action("preset_harp", quantizer, vfx, self.width // 2, 125)
                self.last_btn_trigger = now
            elif keys[pygame.K_z]:
                self._trigger_action("undo", quantizer, vfx, self.width // 2, 125)
                self.last_btn_trigger = now
            elif keys[pygame.K_x]:
                self._trigger_action("clear", quantizer, vfx, self.width // 2, 125)
                self.last_btn_trigger = now

        # 1. Çimdik (Pinch) durumlarını güncelle
        self._update_pinch_states(active_hands)

        # Üst kontrol kapsüllerine el ile dokunma kontrolü
        if (now - self.last_btn_trigger) > 0.55:
            for h in active_hands:
                if len(h.landmarks_px) > 8:
                    tx, ty = h.landmarks_px[8]
                    if 76 <= ty <= 118:
                        for key, rect in self.action_rects.items():
                            if rect.collidepoint(tx, ty):
                                self._trigger_action(key, quantizer, vfx, rect.centerx, rect.centery)
                                self.last_btn_trigger = now
                                break

        # 2. Mevcut tellerin uç noktalarını çimdikle yakalama / uzatma / kısaltma
        hand_holding_string: Dict[str, Optional[FloatingAirString]] = {"Left": None, "Right": None}

        for s in self.strings:
            for lbl in list(s.grabbed_end_by_hand.keys()):
                if not self.hand_pinching.get(lbl, False):
                    del s.grabbed_end_by_hand[lbl]
                else:
                    end_idx = s.grabbed_end_by_hand[lbl]
                    pt = self.hand_pinch_pt[lbl]
                    if end_idx == 1:
                        s.p1 = pt
                    else:
                        s.p2 = pt
                    hand_holding_string[lbl] = s

        if not self.creating_new_string:
            for lbl in ("Left", "Right"):
                if self.hand_pinching.get(lbl, False) and hand_holding_string[lbl] is None:
                    pt = self.hand_pinch_pt[lbl]
                    best_s: Optional[FloatingAirString] = None
                    best_end: int = 1
                    best_dist: float = 64.0
                    for s in self.strings:
                        d1 = math.hypot(pt[0] - s.p1[0], pt[1] - s.p1[1])
                        if d1 < best_dist and 1 not in s.grabbed_end_by_hand.values():
                            best_dist = d1
                            best_s = s
                            best_end = 1
                        d2 = math.hypot(pt[0] - s.p2[0], pt[1] - s.p2[1])
                        if d2 < best_dist and 2 not in s.grabbed_end_by_hand.values():
                            best_dist = d2
                            best_s = s
                            best_end = 2
                    if best_s is not None:
                        best_s.grabbed_end_by_hand[lbl] = best_end
                        hand_holding_string[lbl] = best_s
                        if best_end == 1:
                            best_s.p1 = pt
                        else:
                            best_s.p2 = pt

        # 3. İKİ EL ÇİMDİK İLE HAVAYA YENİ TEL GERME
        both_pinching_free = (
            self.hand_pinching["Left"]
            and self.hand_pinching["Right"]
            and hand_holding_string["Left"] is None
            and hand_holding_string["Right"] is None
        )

        if both_pinching_free:
            self.creating_new_string = True
            self.create_p1 = self.hand_pinch_pt["Left"]
            self.create_p2 = self.hand_pinch_pt["Right"]
        elif self.creating_new_string:
            new_len = math.hypot(self.create_p2[0] - self.create_p1[0], self.create_p2[1] - self.create_p1[1])
            if new_len >= 75.0:
                col = STRING_NEON_PALETTE[len(self.strings) % len(STRING_NEON_PALETTE)]
                new_s = FloatingAirString(
                    uid=self.next_uid,
                    p1=self.create_p1,
                    p2=self.create_p2,
                    color=col,
                )
                self.next_uid += 1
                midi_f, lbl = self._compute_string_pitch(new_len, quantizer)
                new_s.last_midi = midi_f
                new_s.last_note_label = lbl

                if self.hand_pinching["Left"]:
                    new_s.grabbed_end_by_hand["Left"] = 1
                    hand_holding_string["Left"] = new_s
                elif self.hand_pinching["Right"]:
                    new_s.grabbed_end_by_hand["Right"] = 2
                    hand_holding_string["Right"] = new_s

                if len(self.strings) >= 16:
                    self.strings.pop(0)
                self.strings.append(new_s)
            self.creating_new_string = False

        # 4. Her telin güncel boyuna göre notasını güncelle & 10 Parmak Kesişim (Pluck) Fizik Testi
        current_finger_pts: Dict[Tuple[str, int], Tuple[float, float]] = {}
        for h in active_hands:
            for f_idx, lid in enumerate(FINGER_TIP_IDS):
                if len(h.landmarks_px) > lid:
                    pt = (float(h.landmarks_px[lid][0]), float(h.landmarks_px[lid][1]))
                    current_finger_pts[(h.label, f_idx)] = pt

        for s in self.strings:
            midi_f, note_lbl = self._compute_string_pitch(s.length_px, quantizer)
            s.last_midi = midi_f
            s.last_note_label = note_lbl

            if s.vibration > 0.005:
                freq_vis = 38.0 + (750.0 / max(100.0, s.length_px)) * 18.0
                s.phase += dt * freq_vis
                s.vibration = max(0.0, s.vibration * math.exp(-dt * 2.35) - dt * 0.04)

            for h in active_hands:
                holding_this = s.grabbed_end_by_hand.get(h.label) is not None
                for f_idx, lid in enumerate(FINGER_TIP_IDS):
                    if holding_this and f_idx in (0, 1):
                        continue
                    key = (h.label, f_idx)
                    if key not in current_finger_pts or key not in self.prev_finger_pts:
                        continue

                    prev_pt = self.prev_finger_pts[key]
                    cur_pt = current_finger_pts[key]
                    move_dist = math.hypot(cur_pt[0] - prev_pt[0], cur_pt[1] - prev_pt[1])
                    if move_dist < 4.0:
                        continue

                    cd_key = (s.uid, h.label, f_idx)
                    if (now - self.pluck_cooldowns.get(cd_key, 0.0)) < 0.085:
                        continue

                    hit = self._segment_crossing_test(prev_pt, cur_pt, s.p1, s.p2)
                    if hit is not None:
                        ix, iy, t_str, sign = hit
                        spd_px = move_dist / max(0.004, dt)
                        vel = float(max(0.55, min(1.0, spd_px / 680.0)))
                        pan = float(max(0.15, min(0.85, ix / max(1.0, float(self.width)))))

                        audio.trigger_string_pluck(midi_f, velocity=vel, pan=pan, string_id=s.uid)

                        looper.record_event(
                            "guitar_note",
                            {
                                "midi_note": int(round(midi_f)),
                                "velocity": vel,
                                "px": int(ix),
                                "py": int(iy),
                                "note_name": note_lbl,
                            },
                        )

                        if rhythm is not None and getattr(rhythm, "enabled", False):
                            rhythm.register_player_hit(
                                int(round(midi_f)),
                                int(ix),
                                int(iy),
                                vfx,
                                lane_or_pad=int(t_str * 5),
                            )

                        s.vibration = min(1.35, 0.78 + vel * 0.55)
                        s.pluck_t = t_str
                        s.pluck_sign = sign
                        s.last_pluck_time = now
                        self.pluck_cooldowns[cd_key] = now

                        vfx.last_hit_note = note_lbl
                        vfx.last_hit_color = s.color
                        vfx.stage_pulse = min(1.0, vel * 0.75)

                        self._spawn_pluck_sparks(
                            s,
                            ix,
                            iy,
                            (cur_pt[0] - prev_pt[0]) / max(0.004, dt),
                            (cur_pt[1] - prev_pt[1]) / max(0.004, dt),
                            vel,
                        )

        self.prev_finger_pts = current_finger_pts

        # 5. Görsel Çizim
        self._render_video_hand_skeleton(screen, active_hands)
        self._render_all_strings(screen, vfx, quantizer, now)
        self._update_and_render_sparks(screen, dt)
        self._render_controls_and_guide(screen, vfx, quantizer)

    def _render_video_hand_skeleton(
        self,
        screen: pygame.Surface,
        active_hands: List[HandPhysicsState],
    ) -> None:
        if not self.show_video_skeleton:
            return

        bone_green = (25, 225, 60)
        joint_red = (235, 32, 32)
        white = (255, 255, 255)
        pinch_orange = (255, 155, 25)
        pinch_gold = (255, 235, 120)

        for hand in active_hands:
            pts = hand.landmarks_px
            if len(pts) < 21:
                continue

            for i1, i2 in HAND_CONNECTIONS:
                pygame.draw.line(screen, bone_green, pts[i1], pts[i2], 2)

            is_pinch = self.hand_pinching.get(hand.label, False)
            for idx, pt in enumerate(pts):
                pygame.draw.circle(screen, joint_red, pt, 5)
                if idx in FINGER_TIP_IDS:
                    f_pos = FINGER_TIP_IDS.index(idx)
                    if is_pinch and idx in (4, 8):
                        pygame.draw.circle(screen, pinch_orange, pt, 10, 3)
                        pygame.draw.circle(screen, pinch_gold, pt, 6, 2)
                    elif hand.finger_extended_mask[f_pos]:
                        pygame.draw.circle(screen, white, pt, 8, 2)

    def _render_ruler_string_base(
        self,
        screen: pygame.Surface,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        base_col: Tuple[int, int, int],
        is_dashed: bool = False,
        note_label: str = "",
        vfx: Optional[VFXRenderer] = None,
        is_grabbed: bool = False,
    ) -> None:
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = math.hypot(dx, dy)
        if length < 12.0:
            return

        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux

        if is_dashed:
            step = 14.0
            n_dashes = int(length // step)
            for i in range(0, n_dashes, 2):
                s_pt = (int(p1[0] + ux * i * step), int(p1[1] + uy * i * step))
                e_pt = (
                    int(p1[0] + ux * min(length, (i + 1) * step)),
                    int(p1[1] + uy * min(length, (i + 1) * step)),
                )
                pygame.draw.line(screen, (255, 255, 255), s_pt, e_pt, 2)
        else:
            pygame.draw.line(
                screen,
                base_col,
                (int(p1[0]), int(p1[1])),
                (int(p2[0]), int(p2[1])),
                2,
            )

        tick_spacing = 18.0
        n_ticks = int(length // tick_spacing)
        tick_col = (235, 242, 250)
        for t_i in range(1, n_ticks):
            dist = t_i * tick_spacing
            cx = p1[0] + ux * dist
            cy = p1[1] + uy * dist
            half_h = 9.5 if (t_i % 4 == 0) else (6.0 if (t_i % 2 == 0) else 3.8)
            t1 = (int(cx - nx * half_h), int(cy - ny * half_h))
            t2 = (int(cx + nx * half_h), int(cy + ny * half_h))
            pygame.draw.line(screen, tick_col, t1, t2, 2 if (t_i % 4 == 0) else 1)

        for end_pt in (p1, p2):
            ex, ey = int(end_pt[0]), int(end_pt[1])
            cap1 = (int(ex - nx * 11), int(ey - ny * 11))
            cap2 = (int(ex + nx * 11), int(ey + ny * 11))
            pygame.draw.line(screen, (255, 255, 255), cap1, cap2, 2)
            pygame.draw.circle(
                screen,
                (255, 180, 45) if is_grabbed else (245, 245, 230),
                (ex, ey),
                7 if is_grabbed else 5,
                2,
            )

        if note_label and vfx is not None:
            lbl_surf = vfx.font_xs.render(note_label, True, (255, 245, 160) if is_grabbed else (225, 245, 255))
            lx = int(p1[0] - ux * 24 - lbl_surf.get_width() // 2)
            ly = int(p1[1] - uy * 24 - lbl_surf.get_height() // 2)
            lx = max(10, min(self.width - lbl_surf.get_width() - 10, lx))
            ly = max(80, min(self.height - 70, ly))
            bg_r = pygame.Rect(lx - 5, ly - 2, lbl_surf.get_width() + 10, lbl_surf.get_height() + 4)
            pygame.draw.rect(screen, (12, 18, 32), bg_r, border_radius=6)
            pygame.draw.rect(screen, base_col, bg_r, 1, border_radius=6)
            screen.blit(lbl_surf, (lx, ly))

    def _render_vibrating_wave(
        self,
        screen: pygame.Surface,
        s: FloatingAirString,
    ) -> None:
        dx = s.p2[0] - s.p1[0]
        dy = s.p2[1] - s.p1[1]
        length = math.hypot(dx, dy)
        if length < 20.0:
            return

        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux

        n_pts = max(24, min(68, int(length // 10)))
        amp_max = min(40.0, 28.0 * s.vibration)

        wave_primary: List[Tuple[int, int]] = []
        wave_secondary: List[Tuple[int, int]] = []

        for i in range(n_pts + 1):
            u = i / float(n_pts)
            bx = s.p1[0] + dx * u
            by = s.p1[1] + dy * u

            if i == 0 or i == n_pts:
                wave_primary.append((int(bx), int(by)))
                wave_secondary.append((int(bx), int(by)))
                continue

            env = math.sin(math.pi * u)
            pluck_focus = math.exp(-((u - s.pluck_t) ** 2) / 0.12) * 0.55 + 0.45

            h1 = math.sin(math.pi * u) * math.cos(s.phase)
            h2 = 0.38 * math.sin(2.0 * math.pi * u) * math.sin(s.phase * 1.75)
            h3 = 0.22 * math.sin(3.0 * math.pi * u) * math.cos(s.phase * 2.6 + i * 0.7)
            electric_jitter = random.uniform(-0.18, 0.18) * s.vibration

            disp1 = (h1 + h2 + h3 + electric_jitter) * amp_max * env * pluck_focus * s.pluck_sign
            disp2 = (-h1 * 0.65 + h2 * 0.5 - electric_jitter * 0.8) * amp_max * env * 0.75 * s.pluck_sign

            wave_primary.append((int(bx + nx * disp1), int(by + ny * disp1)))
            wave_secondary.append((int(bx + nx * disp2), int(by + ny * disp2)))

        c = s.color
        glow_outer = (c[0] // 2, c[1] // 2, c[2] // 2)
        white_core = (255, 250, 255)

        if len(wave_primary) >= 2:
            pygame.draw.lines(screen, glow_outer, False, wave_primary, 7)
            pygame.draw.lines(screen, c, False, wave_secondary, 2)
            pygame.draw.lines(screen, c, False, wave_primary, 4)
            pygame.draw.lines(screen, white_core, False, wave_primary, 2)

    def _render_all_strings(
        self,
        screen: pygame.Surface,
        vfx: VFXRenderer,
        quantizer: ScaleQuantizer,
        now: float,
    ) -> None:
        if self.creating_new_string:
            preview_len = math.hypot(
                self.create_p2[0] - self.create_p1[0],
                self.create_p2[1] - self.create_p1[1],
            )
            _, prev_lbl = self._compute_string_pitch(preview_len, quantizer)
            self._render_ruler_string_base(
                screen,
                self.create_p1,
                self.create_p2,
                (255, 235, 120),
                is_dashed=True,
                note_label=f"Yeni Tel: {prev_lbl}",
                vfx=vfx,
                is_grabbed=True,
            )

        for s in self.strings:
            is_grabbed = len(s.grabbed_end_by_hand) > 0
            base_col = (
                s.color
                if (s.vibration > 0.08 or is_grabbed)
                else (235, 240, 230)
            )
            self._render_ruler_string_base(
                screen,
                s.p1,
                s.p2,
                base_col,
                is_dashed=False,
                note_label=s.last_note_label,
                vfx=vfx,
                is_grabbed=is_grabbed,
            )
            if s.vibration > 0.015:
                self._render_vibrating_wave(screen, s)

    def _update_and_render_sparks(self, screen: pygame.Surface, dt: float) -> None:
        alive: List[SparkParticle] = []
        for sp in self.sparks:
            prev_x, prev_y = sp.x, sp.y
            sp.x += sp.vx * dt
            sp.y += sp.vy * dt
            sp.vy += 540.0 * dt
            sp.vx *= 0.98
            sp.life -= dt

            if sp.life > 0.02:
                ratio = max(0.0, min(1.0, sp.life / max(0.01, sp.max_life)))
                c = (
                    int(sp.color[0] * ratio),
                    int(sp.color[1] * ratio),
                    int(sp.color[2] * ratio),
                )
                tail_x = int(prev_x - sp.vx * 0.018)
                tail_y = int(prev_y - sp.vy * 0.018)
                cur_pt = (int(sp.x), int(sp.y))
                pygame.draw.line(screen, c, (tail_x, tail_y), cur_pt, max(1, int(sp.size * ratio * 0.85)))
                pygame.draw.circle(screen, (255, 255, 255), cur_pt, max(1, int(sp.size * ratio * 0.55)))
                alive.append(sp)
        self.sparks = alive

    def _render_controls_and_guide(
        self,
        screen: pygame.Surface,
        vfx: VFXRenderer,
        quantizer: ScaleQuantizer,
    ) -> None:
        self.action_rects.clear()
        pitch_lbl = (
            "[P] Frekans: SERBEST BEND"
            if self.continuous_pitch_mode
            else "[P] Frekans: GAM KILITLI"
        )
        items = [
            ("pitch_mode", pitch_lbl, (20, 88, 115), (0, 230, 255)),
            ("preset_harp", "[H] Hazir 7 Tel Arp Diz", (28, 92, 58), (140, 255, 160)),
            ("undo", "[Z] Son Teli Sil", (90, 68, 25), (255, 210, 95)),
            ("clear", f"[X] Temizle ({len(self.strings)} Tel)", (95, 28, 52), (255, 110, 155)),
        ]

        total_w = 880
        start_x = (self.width - total_w) // 2
        gap = 10
        btn_w = (total_w - gap * (len(items) - 1)) // len(items)
        y_top = 80

        for idx, (key, text, bg_col, border_col) in enumerate(items):
            rect = pygame.Rect(start_x + idx * (btn_w + gap), y_top, btn_w, 34)
            self.action_rects[key] = rect
            pygame.draw.rect(screen, bg_col, rect, border_radius=8)
            pygame.draw.rect(screen, border_col, rect, 1, border_radius=8)
            t_surf = vfx.font_xs.render(text, True, (245, 250, 255))
            screen.blit(t_surf, (rect.centerx - t_surf.get_width() // 2, rect.centery - t_surf.get_height() // 2))

        if not self.strings and not self.creating_new_string:
            box = pygame.Rect(self.width // 2 - 460, int(self.height * 0.80), 920, 66)
            surf = pygame.Surface((box.w, box.h), pygame.SRCALPHA)
            pygame.draw.rect(surf, (10, 16, 30, 195), (0, 0, box.w, box.h), border_radius=14)
            pygame.draw.rect(surf, (0, 225, 255, 220), (0, 0, box.w, box.h), 2, border_radius=14)
            screen.blit(surf, box.topleft)

            l1 = vfx.font_sm.render(
                "NASIL CALINIR? -> 1) Iki elinizin Bas + Isaret parmagini birlestirip (Cimdik) iki yana cekerek HAVAYA TEL GERIN!",
                True,
                (120, 245, 255),
            )
            l2 = vfx.font_xs.render(
                "2) Parmaklarinizla tellere dokunup calin!  |  3) Telin ucunu cimdikleyip boyunu uzatip kisaltarak notasini canli degistirin (Kisa Tel = Ince Nota)",
                True,
                (255, 235, 135),
            )
            screen.blit(l1, (box.centerx - l1.get_width() // 2, box.y + 11))
            screen.blit(l2, (box.centerx - l2.get_width() // 2, box.y + 39))
