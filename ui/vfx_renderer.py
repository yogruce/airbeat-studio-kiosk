"""
AirBeat Studio — Pro VFX, Responsive Kiosk Lobby (16:9 & 9:16) & Cinematic Renderer
-----------------------------------------------------------------------------------
- Hem Yatay Sahne (1280x720 / 16:9) hem Dikey Kiosk Totem (720x1280 / 9:16) tam duyarlı tasarım
- Lobide 3 kademeli Zorluk Seçici (Çocuk / Kolay · Standart · Usta / Hızlı)
- Tek tıkla Dikey Kiosk <-> Yatay Sahne geçişi
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import pygame

from core.hand_tracker import HAND_CONNECTIONS, HandPhysicsState
from core.paths import get_resource_path
from core.rhythm_game import DIFFICULTY_PROFILES
from ui.pro_ui import Palette, ProUI


@dataclass
class Shockwave:
    x: int
    y: int
    radius: float
    max_radius: float
    color: Tuple[int, int, int]
    alpha: float = 1.0
    label: str = ""


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    color: Tuple[int, int, int]
    size: float
    life: float = 1.0


class VisualMode:
    PERFORMANCE_MINIMAL = 0
    BALANCED_STUDIO = 1
    CINEMATIC_STAGE = 2
    CYBER_NEON_ONLY = 3
    RTX_AI_CONCERT_STAGE = 4

    NAMES = [
        "Sade Performans (Maks FPS)",
        "Stüdyo Cam (Önerilen)",
        "Sinematik Koyu Sahne",
        "Siber Uzay (Kamera Gizli)",
        "AI Konser Sahnesi (Arka Plan Silme)",
    ]


INSTRUMENT_DISPLAY_META: Dict[str, Tuple[str, str, str, Tuple[int, int, int]]] = {
    "BATERI": (
        "Bateri",
        "RİTİM & VURMALI SAHNESİ",
        "Halkalar hedefe daraldığında ellerini sakin bir şekilde ilgili pade indir.",
        Palette.SKY,
    ),
    "GITAR": (
        "Gitar",
        "3D GUITAR HERO SAHNESİ",
        "Sol elin yüksekliğiyle şeridi tut, mücevher çizgiye ulaştığında sağ elinle tellere vur.",
        Palette.EMERALD,
    ),
    "PIYANO": (
        "Piyano",
        "SYNTHESIA CAM KLAVYE",
        "Yukarıdan süzülen ışıklı blok tuşa değdiğinde elini o bölgede hafifçe aşağı indir.",
        Palette.VIOLET,
    ),
    "MAESTRO": (
        "Orkestra",
        "SENFONİ ŞEFİ (MAESTRO)",
        "Sağ elinle altın halkalara vuruş ver, sol elini kaldırarak orkestrayı şahlandır.",
        Palette.GOLD,
    ),
    "SYNTH": (
        "Cyber DJ",
        "ABLETON HANDTRACKING & SYNTH",
        "Sağ elinle enerji hedeflerini yakala, sol el yüksekliğiyle canlı DJ filtresini yönet.",
        Palette.CORAL,
    ),
}


class VFXRenderer:
    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.pro = ProUI(width=width, height=height)

        self.visual_mode: int = VisualMode.BALANCED_STUDIO
        self.show_hand_skeleton: bool = False
        self.show_hand_aura: bool = True
        self.settings_tab: int = 0

        self.shockwaves: List[Shockwave] = []
        self.particles: List[Particle] = []
        self.aura_particles: List[Particle] = []
        self.stage_pulse: float = 0.0
        self.last_hit_note: str = ""
        self.last_hit_color: Tuple[int, int, int] = Palette.SKY
        self.start_time = time.perf_counter()
        self.start_hover_progress: float = 0.0

        pygame.font.init()
        self.font_xs = pygame.font.SysFont("segoeui", 13, bold=True)
        self.font_sm = pygame.font.SysFont("segoeui", 15, bold=True)
        self.font_md = pygame.font.SysFont("segoeui", 20, bold=True)
        self.font_lg = pygame.font.SysFont("segoeui", 34, bold=True)

        self.segmenter: Optional[mp_vision.ImageSegmenter] = None
        self.last_seg_ms: int = 0
        self._init_rtx_segmenter()
        self._rebuild_surfaces()

    def resize(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.pro.width = width
        self.pro.height = height
        self._rebuild_surfaces()

    def _rebuild_surfaces(self) -> None:
        self._vignette_play = self._build_vignette_surface(center_dim=28.0, edge_dim=175.0)
        self._vignette_lobby = self._build_vignette_surface(center_dim=125.0, edge_dim=225.0)
        self._precompute_rtx_stage_template()

    def _build_vignette_surface(self, center_dim: float, edge_dim: float) -> pygame.Surface:
        y, x = np.ogrid[: self.height, : self.width]
        nx = (x - self.width * 0.5) / (self.width * 0.5)
        ny = (y - self.height * 0.5) / (self.height * 0.5)
        dist = np.sqrt(nx * nx + ny * ny)
        radial = np.clip(dist / 1.25, 0.0, 1.0) ** 1.5
        total_a = np.clip(center_dim + (edge_dim - center_dim) * radial, 0, 240).astype(np.uint8)

        surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        arr_rgb = pygame.surfarray.pixels3d(surf)
        arr_a = pygame.surfarray.pixels_alpha(surf)
        arr_rgb[:, :, 0] = 7
        arr_rgb[:, :, 1] = 10
        arr_rgb[:, :, 2] = 16
        arr_a[:, :] = total_a.T
        del arr_rgb, arr_a
        return surf

    def _init_rtx_segmenter(self) -> None:
        seg_path = get_resource_path(os.path.join("core", "selfie_segmenter.tflite"))
        if os.path.exists(seg_path):
            try:
                with open(seg_path, "rb") as f:
                    seg_bytes = f.read()
                base_opts = mp_python.BaseOptions(model_asset_buffer=seg_bytes)
                opts = mp_vision.ImageSegmenterOptions(
                    base_options=base_opts,
                    running_mode=mp_vision.RunningMode.VIDEO,
                    output_category_mask=True,
                )
                self.segmenter = mp_vision.ImageSegmenter.create_from_options(opts)
            except Exception as e:
                print(f"[VFXRenderer] AI Segmenter baslatilamadi: {e}")

    def _precompute_rtx_stage_template(self) -> None:
        y_idx = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None]
        x_idx = np.linspace(-1.0, 1.0, self.width, dtype=np.float32)[None, :]
        horizon = np.exp(-((y_idx - 0.62) ** 2) / 0.02)
        r = np.clip(10 + 75 * horizon + 18 * (1.0 - y_idx), 0, 255).astype(np.uint8)
        g = np.clip(13 + 55 * horizon + 20 * y_idx, 0, 255).astype(np.uint8)
        b = np.clip(24 + 135 * horizon + 45 * (1.0 - np.abs(x_idx)), 0, 255).astype(np.uint8)
        self.rtx_stage_base_rgb = np.stack(
            [
                np.broadcast_to(r, (self.height, self.width)),
                np.broadcast_to(g, (self.height, self.width)),
                np.broadcast_to(b, (self.height, self.width)),
            ],
            axis=-1,
        ).copy()

    def cycle_visual_mode(self) -> str:
        self.visual_mode = (self.visual_mode + 1) % len(VisualMode.NAMES)
        if self.visual_mode == VisualMode.PERFORMANCE_MINIMAL:
            self.particles.clear()
            self.shockwaves.clear()
            self.aura_particles.clear()
        return VisualMode.NAMES[self.visual_mode]

    def draw_glow_disc(self, screen: pygame.Surface, cx: int, cy: int, radius: int, color: Tuple[int, int, int], alpha: int = 120) -> None:
        self.pro.draw_glow(screen, cx, cy, radius, color, alpha=alpha)

    def draw_glass_panel(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        bg_rgba: Tuple[int, int, int, int] = Palette.GLASS_BASE,
        border_rgb: Tuple[int, int, int] = (255, 255, 255),
        radius: int = 14,
        border_w: int = 1,
    ) -> None:
        b_alpha = 45 if border_rgb == (255, 255, 255) else 130
        self.pro.draw_card(screen, rect, bg_rgba=bg_rgba, border_rgba=(*border_rgb[:3], b_alpha), radius=radius, border_w=border_w)

    def spawn_hit_vfx(self, x: int, y: int, color: Tuple[int, int, int], intensity: float = 0.85, label: str = "") -> None:
        self.last_hit_color = color
        self.stage_pulse = min(1.0, intensity * 0.9)
        max_r = 65.0 if self.visual_mode == VisualMode.PERFORMANCE_MINIMAL else (115.0 * intensity + 42.0)
        self.shockwaves.append(Shockwave(x=x, y=y, radius=18.0, max_radius=max_r, color=color, alpha=1.0, label=""))

        if self.visual_mode == VisualMode.PERFORMANCE_MINIMAL:
            return

        count = 14 if self.visual_mode == VisualMode.BALANCED_STUDIO else int(26 * intensity + 8)
        for _ in range(count):
            ang = random.uniform(0.0, math.tau)
            spd = random.uniform(110.0, 380.0) * intensity
            self.particles.append(
                Particle(
                    x=float(x),
                    y=float(y),
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd - 45.0,
                    color=color,
                    size=random.uniform(2.5, 5.8),
                    life=1.0,
                )
            )

    def render_camera_background(self, screen: pygame.Surface, bgr_mirrored: np.ndarray, in_lobby: bool = False) -> None:
        if self.visual_mode == VisualMode.CYBER_NEON_ONLY:
            screen.fill(Palette.BG_DEEP)
            return

        rgb = cv2.cvtColor(bgr_mirrored, cv2.COLOR_BGR2RGB)
        if self.visual_mode == VisualMode.RTX_AI_CONCERT_STAGE and self.segmenter is not None:
            rgb = self._render_rtx_ai_stage(rgb)
        elif self.visual_mode == VisualMode.CINEMATIC_STAGE:
            rgb = (rgb.astype(np.uint16) * 115 // 255).astype(np.uint8)
        elif self.visual_mode == VisualMode.BALANCED_STUDIO:
            gray = np.mean(rgb, axis=2, keepdims=True).astype(np.uint16)
            rgb = ((rgb.astype(np.uint16) * 3 + gray) // 4 * 190 // 255).astype(np.uint8)

        surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        screen.blit(surf, (0, 0))
        if self.visual_mode != VisualMode.PERFORMANCE_MINIMAL:
            screen.blit(self._vignette_lobby if in_lobby else self._vignette_play, (0, 0))

    def _render_rtx_ai_stage(self, rgb_frame: np.ndarray) -> np.ndarray:
        small_rgb = cv2.resize(rgb_frame, (240, 240), interpolation=cv2.INTER_LINEAR)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)
        ts_ms = int((time.perf_counter() - self.start_time) * 1000)
        if ts_ms <= self.last_seg_ms:
            ts_ms = self.last_seg_ms + 1
        self.last_seg_ms = ts_ms

        seg_result = self.segmenter.segment_for_video(mp_img, ts_ms)
        mask_small = seg_result.category_mask.numpy_view()
        person_small = ((mask_small == 0) if np.mean(mask_small[80:160, 80:160]) < 0.5 else (mask_small > 0)).astype(np.uint8) * 255
        person_blur = cv2.GaussianBlur(person_small, (7, 7), 0)
        mask_full = cv2.resize(person_blur, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        stage = self.rtx_stage_base_rgb.copy()
        alpha = (mask_full.astype(np.float32) / 255.0)[..., None]
        return (rgb_frame.astype(np.float32) * alpha + stage.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)

    def render_hands_and_vfx(self, screen: pygame.Surface, active_hands: List[HandPhysicsState], dt: float) -> None:
        if self.show_hand_aura and self.visual_mode != VisualMode.PERFORMANCE_MINIMAL:
            for hand in active_hands:
                if len(hand.landmarks_px) <= 9:
                    continue
                aura_col = Palette.EMERALD if hand.label == "Left" else Palette.GOLD
                palm_x, palm_y = hand.landmarks_px[9]
                idx_x, idx_y = hand.landmarks_px[8]
                spd_boost = min(1.0, hand.speed * 0.85)
                self.pro.draw_glow(screen, idx_x, idx_y, 26 + int(spd_boost * 18), aura_col, alpha=80 + int(spd_boost * 75))
                self.pro.draw_ring(screen, idx_x, idx_y, 10, (255, 255, 255), thickness=2, alpha=185)

                spawn_n = 1 + int(spd_boost * 3)
                if len(self.aura_particles) < 120:
                    for _ in range(spawn_n):
                        ox = idx_x if random.random() < 0.7 else palm_x
                        oy = idx_y if random.random() < 0.7 else palm_y
                        self.aura_particles.append(
                            Particle(
                                x=float(ox + random.uniform(-10, 10)),
                                y=float(oy + random.uniform(-10, 10)),
                                vx=random.uniform(-28, 28) + hand.vx * 28.0,
                                vy=random.uniform(-45, 15) + hand.vy * 22.0,
                                color=aura_col,
                                size=random.uniform(2.0, 4.5),
                                life=random.uniform(0.45, 0.85),
                            )
                        )

            alive_aura: List[Particle] = []
            for p in self.aura_particles:
                p.x += p.vx * dt
                p.y += p.vy * dt
                p.vx *= 0.93
                p.vy *= 0.93
                p.life -= dt * 1.85
                if p.life > 0.05:
                    r = max(1, int(p.size * p.life))
                    c = (
                        int(p.color[0] * min(1.0, p.life + 0.3)),
                        int(p.color[1] * min(1.0, p.life + 0.3)),
                        int(p.color[2] * min(1.0, p.life + 0.3)),
                    )
                    pygame.draw.circle(screen, c, (int(p.x), int(p.y)), r)
                    alive_aura.append(p)
            self.aura_particles = alive_aura

        if self.show_hand_skeleton:
            for hand in active_hands:
                col = Palette.SKY if hand.label == "Left" else Palette.CORAL
                for i1, i2 in HAND_CONNECTIONS:
                    self.pro.draw_aa_line(screen, hand.landmarks_px[i1], hand.landmarks_px[i2], col, width=2, alpha=170)

        alive_waves: List[Shockwave] = []
        for sw in self.shockwaves:
            sw.radius += (sw.max_radius - sw.radius) * min(1.0, dt * 10.5) + 95.0 * dt
            sw.alpha -= dt * 2.4
            if sw.alpha > 0.06:
                self.pro.draw_ring(screen, sw.x, sw.y, int(sw.radius), sw.color, thickness=max(2, int(sw.alpha * 4)), alpha=int(sw.alpha * 220))
                alive_waves.append(sw)
        self.shockwaves = alive_waves

        if self.visual_mode != VisualMode.PERFORMANCE_MINIMAL:
            alive_p: List[Particle] = []
            for p in self.particles:
                p.x += p.vx * dt
                p.y += p.vy * dt
                p.vy += 320.0 * dt
                p.life -= dt * 1.95
                if p.life > 0.06:
                    r = max(1, int(p.size * p.life))
                    pygame.draw.circle(screen, p.color, (int(p.x), int(p.y)), r)
                    alive_p.append(p)
            self.particles = alive_p

        if self.stage_pulse > 0.02:
            self.stage_pulse = max(0.0, self.stage_pulse - dt * 3.0)

    def render_bottom_spectrum(self, screen: pygame.Surface, spectrum_bands: Optional[np.ndarray], accent: Tuple[int, int, int] = Palette.SKY) -> None:
        sw = min(420, self.width - 120)
        spec_rect = pygame.Rect(self.width // 2 - sw // 2, self.height - 54, sw, 42)
        self.pro.draw_spectrum_curve(screen, spec_rect, spectrum_bands, accent=accent)

    def render_lobby(
        self,
        screen: pygame.Surface,
        instrument_keys: List[str],
        current_inst_idx: int,
        rhythm,
        active_hands: List[HandPhysicsState],
        fps: float,
        camera_ready: bool,
        spectrum_bands: Optional[np.ndarray],
        dt: float,
    ) -> Dict[str, object]:
        is_portrait = self.height > self.width
        ui_targets: Dict[str, object] = {
            "inst_tabs": [],
            "songs": [],
            "diffs": [],
            "start": None,
            "settings": None,
            "orient": None,
            "hand_triggered_start": False,
        }
        cur_key = instrument_keys[current_inst_idx]
        disp_name, hero_tag, hero_desc, accent = INSTRUMENT_DISPLAY_META.get(
            cur_key, (cur_key.title(), "PERFORMANS SAHNESİ", "Müziğin ritmine katıl.", Palette.SKY)
        )

        # 1. ÜST NAVİGASYON BAR (Yatay 16:9 ve Dikey Kiosk 9:16 Tam Duyarlı)
        if not is_portrait:
            nav_rect = pygame.Rect(28, 18, self.width - 56, 58)
            self.pro.draw_card(screen, nav_rect, bg_rgba=Palette.GLASS_DARK, radius=20)

            self.pro.draw_text(screen, "AIRBEAT", (nav_rect.x + 22, nav_rect.centery), size=19, weight="bold", color=Palette.TEXT_PRIMARY, align="midleft")
            dot_col = Palette.EMERALD if camera_ready else Palette.GOLD
            pygame.draw.circle(screen, dot_col, (nav_rect.x + 120, nav_rect.centery), 4)
            self.pro.draw_text(screen, "Hazır" if camera_ready else "Kamera Yok", (nav_rect.x + 132, nav_rect.centery), size=12, weight="regular", color=Palette.TEXT_SECONDARY, align="midleft")

            n_tabs = len(instrument_keys)
            tab_w, tab_gap = 108, 8
            tabs_x0 = self.width // 2 - (n_tabs * tab_w + (n_tabs - 1) * tab_gap) // 2 - 26
            tab_y = nav_rect.y + 9

            orient_rect = pygame.Rect(nav_rect.right - 232, nav_rect.y + 9, 114, 40)
            set_rect = pygame.Rect(nav_rect.right - 110, nav_rect.y + 9, 96, 40)
        else:
            # Dikey Kiosk (720x1280): 2 satırlı ferah başlık
            nav_rect = pygame.Rect(24, 22, self.width - 48, 112)
            self.pro.draw_card(screen, nav_rect, bg_rgba=Palette.GLASS_DARK, radius=22)

            self.pro.draw_text(screen, "AIRBEAT KIOSK", (nav_rect.x + 22, nav_rect.y + 28), size=20, weight="bold", color=Palette.TEXT_PRIMARY, align="midleft")
            dot_col = Palette.EMERALD if camera_ready else Palette.GOLD
            pygame.draw.circle(screen, dot_col, (nav_rect.x + 190, nav_rect.y + 28), 4)
            self.pro.draw_text(screen, "Stüdyo Hazır" if camera_ready else "Kamera Bekleniyor", (nav_rect.x + 202, nav_rect.y + 28), size=12, weight="regular", color=Palette.TEXT_SECONDARY, align="midleft")

            orient_rect = pygame.Rect(nav_rect.right - 226, nav_rect.y + 10, 112, 36)
            set_rect = pygame.Rect(nav_rect.right - 106, nav_rect.y + 10, 90, 36)

            n_tabs = len(instrument_keys)
            tab_gap = 8
            tab_w = (nav_rect.w - 32 - tab_gap * (n_tabs - 1)) // n_tabs
            tabs_x0 = nav_rect.x + 16
            tab_y = nav_rect.y + 58

        for i, ikey in enumerate(instrument_keys):
            t_label, _, _, t_acc = INSTRUMENT_DISPLAY_META.get(ikey, (ikey.title(), "", "", Palette.SKY))
            t_rect = pygame.Rect(tabs_x0 + i * (tab_w + tab_gap), tab_y, tab_w, 40)
            ui_targets["inst_tabs"].append((t_rect, i))
            is_sel = (i == current_inst_idx)
            if is_sel:
                self.pro.draw_card(
                    screen,
                    t_rect,
                    bg_rgba=(t_acc[0] // 4, t_acc[1] // 4, t_acc[2] // 4, 235),
                    border_rgba=(*t_acc, 195),
                    radius=13,
                    shadow=False,
                    accent_glow=t_acc,
                )
                self.pro.draw_text(screen, t_label, t_rect.center, size=14, weight="bold", color=Palette.TEXT_PRIMARY, align="center")
            else:
                self.pro.draw_text(screen, t_label, t_rect.center, size=13 if is_portrait else 14, weight="semibold", color=Palette.TEXT_SECONDARY, align="center")

        ui_targets["orient"] = orient_rect
        self.pro.draw_card(screen, orient_rect, bg_rgba=Palette.GLASS_LIGHT, radius=12, shadow=False)
        self.pro.draw_text(
            screen,
            "Yatay 16:9" if is_portrait else "Dikey Kiosk",
            orient_rect.center,
            size=12,
            weight="semibold",
            color=Palette.SKY,
            align="center",
        )

        ui_targets["settings"] = set_rect
        self.pro.draw_card(screen, set_rect, bg_rgba=Palette.GLASS_LIGHT, radius=12, shadow=False)
        self.pro.draw_text(screen, "Ayarlar", set_rect.center, size=13, weight="semibold", color=Palette.TEXT_PRIMARY, align="center")

        # 2. MERKEZ OBSİDYEN SAHNE KARTI (Şarkı Seçimi + 3 Zorluk Seviyesi + Başlat)
        if not is_portrait:
            card_w, card_h = 740, 476
            card_rect = pygame.Rect((self.width - card_w) // 2, 108, card_w, card_h)
        else:
            card_w, card_h = self.width - 48, 720
            card_rect = pygame.Rect(24, 196, card_w, card_h)

        self.pro.draw_card(screen, card_rect, bg_rgba=(11, 15, 23, 226), border_rgba=(255, 255, 255, 38), radius=26)

        self.pro.draw_text(screen, hero_tag, (card_rect.centerx, card_rect.y + 30), size=12, weight="bold", color=accent, align="center")
        self.pro.draw_text(screen, f"{disp_name} Sahnesi", (card_rect.centerx, card_rect.y + 64), size=34, weight="bold", color=Palette.TEXT_PRIMARY, align="center")
        desc_show = hero_desc if not is_portrait else hero_desc[:68] + ("..." if len(hero_desc) > 68 else "")
        self.pro.draw_text(screen, desc_show, (card_rect.centerx, card_rect.y + 102), size=13, weight="regular", color=Palette.TEXT_SECONDARY, align="center")

        # Şarkı Kartları
        matching_indices = rhythm.get_matching_song_indices(cur_key)
        shown_indices = matching_indices[:3]
        n_s = len(shown_indices)

        if not is_portrait:
            sc_gap = 14
            sc_w = min(296, (card_w - 64 - sc_gap * max(0, n_s - 1)) // max(1, n_s))
            sc_total_w = n_s * sc_w + max(0, n_s - 1) * sc_gap
            sc_x0 = card_rect.centerx - sc_total_w // 2
            sc_y = card_rect.y + 136
            song_rects = [pygame.Rect(sc_x0 + pos_i * (sc_w + sc_gap), sc_y, sc_w, 88) for pos_i in range(n_s)]
            diff_top_y = sc_y + 114
        else:
            # Dikey Kiosk: Geniş tam satır şarkı kartları
            sc_w = card_w - 64
            sc_x0 = card_rect.x + 32
            sc_y = card_rect.y + 142
            song_rects = [pygame.Rect(sc_x0, sc_y + pos_i * 98, sc_w, 86) for pos_i in range(n_s)]
            diff_top_y = sc_y + max(1, n_s) * 98 + 22

        for pos_i, s_idx in enumerate(shown_indices):
            song = rhythm.songs[s_idx]
            s_rect = song_rects[pos_i]
            ui_targets["songs"].append((s_rect, s_idx))
            is_cur = (s_idx == rhythm.song_idx)
            self.pro.draw_card(
                screen,
                s_rect,
                bg_rgba=(24, 32, 48, 235) if is_cur else (16, 21, 32, 195),
                border_rgba=(*accent, 210) if is_cur else Palette.BORDER_SUBTLE,
                radius=16,
                border_w=2 if is_cur else 1,
                shadow=False,
                accent_glow=accent if is_cur else None,
            )
            if is_cur:
                pygame.draw.circle(screen, accent, (s_rect.x + 20, s_rect.y + 25), 5)
            title_x = s_rect.x + (34 if is_cur else 18)
            self.pro.draw_text(screen, song.title, (title_x, s_rect.y + 14), size=17, weight="bold", color=Palette.TEXT_PRIMARY)
            dur_m = int(song.duration_sec) // 60
            dur_s = int(song.duration_sec) % 60
            ev_count = len(song.get_events(rhythm.difficulty))
            meta_txt = f"{song.bpm} BPM  ·  {dur_m}:{dur_s:02d}  ·  {ev_count} Hedef"
            self.pro.draw_text(screen, meta_txt, (s_rect.x + 18, s_rect.y + 43), size=12, weight="regular", color=Palette.TEXT_SECONDARY)
            sub_txt = "Seçili Parça · Stüdyo Stem" if is_cur else "Seçmek için tıkla"
            self.pro.draw_text(screen, sub_txt, (s_rect.x + 18, s_rect.y + 63), size=11, weight="semibold", color=accent if is_cur else Palette.TEXT_MUTED)

        # 3. ZORLUK SEVİYESİ SEÇİCİ (Çocuk / Kolay · Standart · Usta / Hızlı)
        self.pro.draw_text(screen, "ZORLUK SEVİYESİ", (card_rect.centerx, diff_top_y), size=11, weight="bold", color=Palette.TEXT_MUTED, align="center")
        d_keys = ["kolay", "orta", "zor"]
        d_gap = 10
        d_w = min(192, (card_w - 64 - 2 * d_gap) // 3)
        d_total = 3 * d_w + 2 * d_gap
        dx0 = card_rect.centerx - d_total // 2
        dy = diff_top_y + 16
        for di, dk in enumerate(d_keys):
            d_prof = DIFFICULTY_PROFILES[dk]
            d_col = d_prof["color"]
            d_rect = pygame.Rect(dx0 + di * (d_w + d_gap), dy, d_w, 42)
            ui_targets["diffs"].append((d_rect, dk))
            is_d = (rhythm.difficulty == dk)
            self.pro.draw_card(
                screen,
                d_rect,
                bg_rgba=(d_col[0] // 4, d_col[1] // 4, d_col[2] // 4, 235) if is_d else (16, 21, 32, 195),
                border_rgba=(*d_col, 215) if is_d else Palette.BORDER_SUBTLE,
                radius=13,
                border_w=2 if is_d else 1,
                shadow=False,
                accent_glow=d_col if is_d else None,
            )
            self.pro.draw_text(
                screen,
                d_prof["label"],
                d_rect.center,
                size=13,
                weight="bold" if is_d else "semibold",
                color=Palette.TEXT_PRIMARY if is_d else Palette.TEXT_SECONDARY,
                align="center",
            )

        # Son performans özeti (varsa)
        if rhythm.last_result is not None:
            lr = rhythm.last_result
            res_str = f"Son: {lr['score']:,} Puan · %{lr['accuracy']} İsabet ({lr.get('difficulty', '')})".replace(",", ".")
            self.pro.draw_text(screen, res_str, (card_rect.centerx, card_rect.bottom - 114), size=12, weight="semibold", color=Palette.EMERALD, align="center")

        # 4. PARLAYAN "PERFORMANSI BAŞLAT" BUTONU
        start_rect = pygame.Rect(card_rect.centerx - 170, card_rect.bottom - 94, 340, 60)
        ui_targets["start"] = start_rect

        hand_over_start = False
        for h in active_hands:
            if len(h.landmarks_px) > 8:
                ix, iy = h.landmarks_px[8]
                px, py = h.landmarks_px[9]
                if start_rect.inflate(24, 20).collidepoint(ix, iy) or start_rect.inflate(24, 20).collidepoint(px, py):
                    hand_over_start = True
                    break

        if hand_over_start:
            self.start_hover_progress = min(1.0, self.start_hover_progress + dt * 1.35)
            if self.start_hover_progress >= 1.0:
                self.start_hover_progress = 0.0
                ui_targets["hand_triggered_start"] = True
        else:
            self.start_hover_progress = max(0.0, self.start_hover_progress - dt * 2.5)

        self.pro.draw_card(
            screen,
            start_rect,
            bg_rgba=(accent[0], accent[1], accent[2], 238),
            border_rgba=(255, 255, 255, 180),
            radius=18,
            accent_glow=accent,
        )
        if self.start_hover_progress > 0.02:
            fill_w = int((start_rect.w - 8) * self.start_hover_progress)
            pygame.draw.rect(screen, (255, 255, 255), (start_rect.x + 4, start_rect.bottom - 7, fill_w, 4), border_radius=2)

        tri_cx, tri_cy = start_rect.centerx - 102, start_rect.centery
        tri_mask = np.zeros((24, 24), dtype=np.uint8)
        cv2.fillPoly(tri_mask, [np.array([[6, 4], [20, 12], [6, 20]], dtype=np.int32)], 255, lineType=cv2.LINE_AA)
        tri_surf = pygame.Surface((24, 24), pygame.SRCALPHA)
        t_rgb = pygame.surfarray.pixels3d(tri_surf)
        t_alp = pygame.surfarray.pixels_alpha(tri_surf)
        t_rgb[:, :, 0] = 9
        t_rgb[:, :, 1] = 13
        t_rgb[:, :, 2] = 20
        t_alp[:, :] = tri_mask.T
        del t_rgb, t_alp
        screen.blit(tri_surf, (tri_cx - 12, tri_cy - 12))

        self.pro.draw_text(
            screen,
            "PERFORMANSI BAŞLAT",
            (start_rect.centerx + 12, start_rect.centery),
            size=17,
            weight="bold",
            color=(9, 13, 20),
            align="center",
            shadow=False,
        )
        self.pro.draw_text(
            screen,
            "Tıkla,  [SPACE] tuşuna bas  veya  elini butonun üzerinde tut",
            (card_rect.centerx, card_rect.bottom - 17),
            size=11,
            weight="regular",
            color=Palette.TEXT_MUTED,
            align="center",
        )

        self.render_bottom_spectrum(screen, spectrum_bands, accent=accent)
        self.pro.draw_text(screen, f"{int(fps)} FPS", (self.width - 28, self.height - 24), size=12, weight="regular", color=Palette.TEXT_MUTED, align="midright")
        return ui_targets

    def render_settings_modal(self, screen: pygame.Surface, settings_state: Dict) -> Dict[str, pygame.Rect]:
        buttons: Dict[str, pygame.Rect] = {}
        dim = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        dim.fill((6, 9, 15, 224))
        screen.blit(dim, (0, 0))

        mw = min(760, self.width - 44)
        mh = 580
        mx, my = (self.width - mw) // 2, (self.height - mh) // 2
        panel = pygame.Rect(mx, my, mw, mh)
        self.pro.draw_card(screen, panel, bg_rgba=(13, 17, 26, 244), border_rgba=(255, 255, 255, 48), radius=24)

        self.pro.draw_text(screen, "Stüdyo & Kiosk Ayarları", (mx + 28, my + 24), size=23, weight="bold", color=Palette.TEXT_PRIMARY)
        self.pro.draw_text(screen, "Dikey/Yatay Kiosk ekranı, kamera optiği ve ses kanalları", (mx + 28, my + 56), size=13, weight="regular", color=Palette.TEXT_SECONDARY)

        close_btn = pygame.Rect(mx + mw - 116, my + 24, 88, 40)
        buttons["close"] = close_btn
        self.pro.draw_card(screen, close_btn, bg_rgba=(44, 24, 32, 230), border_rgba=(251, 113, 133, 120), radius=12, shadow=False)
        self.pro.draw_text(screen, "Kapat", close_btn.center, size=14, weight="semibold", color=Palette.CORAL, align="center")

        tab_names = ["Ekran & Kamera", "Ses & Mikser", "Oyun & Sistem"]
        tab_w = (mw - 76) // 3
        tab_y = my + 92
        for t_idx, t_name in enumerate(tab_names):
            t_rect = pygame.Rect(mx + 28 + t_idx * (tab_w + 10), tab_y, tab_w, 38)
            buttons[f"tab_{t_idx}"] = t_rect
            is_sel = (self.settings_tab == t_idx)
            self.pro.draw_card(
                screen,
                t_rect,
                bg_rgba=(28, 42, 66, 235) if is_sel else (18, 23, 35, 195),
                border_rgba=(*Palette.SKY, 180) if is_sel else Palette.BORDER_SUBTLE,
                radius=11,
                shadow=False,
            )
            self.pro.draw_text(screen, t_name, t_rect.center, size=13, weight="bold" if is_sel else "regular", color=Palette.TEXT_PRIMARY if is_sel else Palette.TEXT_SECONDARY, align="center")

        start_y = my + 146
        row_h = 54

        def draw_action_row(idx: int, key: str, title_txt: str, desc_txt: str, btn_txt: str, active: bool = False) -> None:
            ry = start_y + idx * row_h
            rr = pygame.Rect(mx + 28, ry, mw - 56, 46)
            self.pro.draw_card(screen, rr, bg_rgba=(18, 24, 36, 210), radius=13, shadow=False)
            self.pro.draw_text(screen, title_txt, (rr.x + 16, rr.y + 6), size=14, weight="semibold", color=Palette.TEXT_PRIMARY)
            self.pro.draw_text(screen, desc_txt[:46], (rr.x + 16, rr.y + 26), size=12, weight="regular", color=Palette.TEXT_SECONDARY)
            ab = pygame.Rect(rr.right - 178, rr.y + 6, 166, 34)
            buttons[key] = ab
            self.pro.draw_card(
                screen,
                ab,
                bg_rgba=(22, 65, 58, 230) if active else (28, 38, 56, 230),
                border_rgba=(*Palette.EMERALD, 150) if active else (*Palette.SKY, 110),
                radius=10,
                shadow=False,
            )
            self.pro.draw_text(screen, btn_txt, ab.center, size=12, weight="semibold", color=Palette.TEXT_PRIMARY, align="center")

        def draw_stepper_row(idx: int, dec_k: str, inc_k: str, title_txt: str, desc_txt: str, val_txt: str) -> None:
            ry = start_y + idx * row_h
            rr = pygame.Rect(mx + 28, ry, mw - 56, 46)
            self.pro.draw_card(screen, rr, bg_rgba=(18, 24, 36, 210), radius=13, shadow=False)
            self.pro.draw_text(screen, title_txt, (rr.x + 16, rr.y + 6), size=14, weight="semibold", color=Palette.TEXT_PRIMARY)
            self.pro.draw_text(screen, desc_txt[:46], (rr.x + 16, rr.y + 26), size=12, weight="regular", color=Palette.TEXT_SECONDARY)

            dec_btn = pygame.Rect(rr.right - 178, rr.y + 6, 36, 34)
            inc_btn = pygame.Rect(rr.right - 48, rr.y + 6, 36, 34)
            val_box = pygame.Rect(dec_btn.right + 6, rr.y + 6, inc_btn.left - dec_btn.right - 12, 34)
            buttons[dec_k] = dec_btn
            buttons[inc_k] = inc_btn
            self.pro.draw_card(screen, dec_btn, bg_rgba=(28, 38, 56, 230), radius=9, shadow=False)
            self.pro.draw_card(screen, inc_btn, bg_rgba=(28, 38, 56, 230), radius=9, shadow=False)
            self.pro.draw_card(screen, val_box, bg_rgba=(12, 16, 24, 230), radius=9, shadow=False)
            self.pro.draw_text(screen, "-", dec_btn.center, size=18, weight="bold", align="center")
            self.pro.draw_text(screen, "+", inc_btn.center, size=18, weight="bold", align="center")
            self.pro.draw_text(screen, val_txt, val_box.center, size=13, weight="bold", color=Palette.GOLD, align="center")

        if self.settings_tab == 0:
            is_port = settings_state.get("is_portrait", False)
            is_fs = settings_state.get("is_fullscreen", False)
            cam_idx = settings_state.get("camera_index", 0)
            cam_st = settings_state.get("camera_status", "Aktif")
            cam_zoom = settings_state.get("camera_zoom", 1.0)
            cam_rot = settings_state.get("camera_rotation", 0)
            cam_mir = settings_state.get("camera_mirror", True)

            draw_action_row(0, "orient", "Ekran Yönü (Kiosk / Masaüstü)", "Dikey Kiosk (9:16)" if is_port else "Yatay Sahne (16:9)", "Dikey <-> Yatay [D]", active=is_port)
            draw_action_row(1, "fullscreen", "Tam Ekran Kiosk Modu", "Çerçevesiz tam ekran", "Açık [F]" if is_fs else "Pencere [F]", active=is_fs)
            draw_action_row(2, "camera", "Kamera Kaynağı", f"Kamera #{cam_idx} ({cam_st})", "Kaynağı Değiştir")
            draw_stepper_row(3, "cam_zoom_dec", "cam_zoom_inc", "Dijital Yakınlaştırma", "Kadrajı merkeze odakla", f"{cam_zoom:.1f}x")
            draw_action_row(4, "cam_rotate", "Kamera Açısı", f"Mevcut: {cam_rot}°", "90° Döndür")
            draw_action_row(5, "cam_mirror", "Ayna Görüntüsü", "Hareketlerle aynı yön", "Açık" if cam_mir else "Kapalı", active=cam_mir)
            draw_action_row(6, "visual_mode", "Sahne Atmosferi", VisualMode.NAMES[self.visual_mode], "Değiştir")

        elif self.settings_tab == 1:
            out_dev = settings_state.get("output_dev", "Varsayılan")
            m_vol = settings_state.get("master_vol", 1.0)
            b_vol = settings_state.get("backing_vol", 0.90)
            draw_action_row(0, "audio_out", "Ses Çıkış Cihazı", str(out_dev), "Çıkışı Değiştir")
            draw_stepper_row(1, "master_dec", "master_inc", "Ana Ses Seviyesi", "Genel çıkış gücü", f"%{int(round(m_vol * 100))}")
            draw_stepper_row(2, "backing_dec", "backing_inc", "Şarkı & Stem Seviyesi", "Suno AI çoklu stem düzeyi", f"%{int(round(b_vol * 100))}")

        else:
            sens = settings_state.get("sensitivity", 1.0)
            diff_lbl = settings_state.get("difficulty_label", "Standart")
            u_stat = settings_state.get("update_status", "Güncel")
            draw_action_row(0, "difficulty", "Oyun Zorluk Seviyesi", f"Seçili: {diff_lbl}", "Zorluk Değiştir [Z]")
            draw_stepper_row(1, "sens_dec", "sens_inc", "El Algılama Hassasiyeti", "Yüksek değer daha yumuşak hareketleri algılar", f"%{int(round(sens * 100))}")
            draw_action_row(2, "hand_skel", "El İskelet Çizgisi", "Test çizgileri", "Açık" if self.show_hand_skeleton else "Gizli (Temiz)", active=self.show_hand_skeleton)
            draw_action_row(3, "update", "Yazılım Güncelleme", str(u_stat), "Kontrol Et")

        return buttons
