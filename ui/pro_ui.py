"""
AirBeat Studio — Pro Vector, Glassmorphism & TrueType UI Engine
---------------------------------------------------------------
Pillow 2x Supersampling (SSAA) + Gaussian Bloom + OpenCV LINE_AA tabanlı
ticari oyun kalitesinde (Maestro VR / Beat Saber / Ableton Dark) arayüz motoru.
- Sıfır tırtıklı kenar (LANCZOS 2x SSAA kartlar, halkalar ve mücevher notalar)
- Gerçek Windows TrueType tipografi (tam Türkçe karakter desteği: Ş, Ğ, İ, Ö, Ü, Ç)
- Yumuşak gölgeli (drop-shadow) koyu obsidyen cam paneller
- Akıllı LRU önbellekleme ile sabit 60 FPS performans
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import pygame


class Palette:
    BG_DEEP = (9, 12, 18)
    GLASS_BASE = (14, 18, 27, 212)
    GLASS_DARK = (10, 13, 20, 228)
    GLASS_LIGHT = (24, 31, 46, 205)
    GLASS_HOVER = (32, 42, 62, 225)
    BORDER_SUBTLE = (255, 255, 255, 34)
    BORDER_BRIGHT = (255, 255, 255, 85)

    TEXT_PRIMARY = (248, 250, 252)
    TEXT_SECONDARY = (164, 178, 202)
    TEXT_MUTED = (104, 118, 142)

    EMERALD = (52, 211, 153)
    CORAL = (251, 113, 133)
    GOLD = (251, 191, 36)
    SKY = (56, 189, 248)
    VIOLET = (167, 139, 250)

    LANES: List[Tuple[int, int, int]] = [
        EMERALD,
        CORAL,
        GOLD,
        SKY,
    ]


def _pil_to_surface(img: Image.Image) -> pygame.Surface:
    rgba = img.convert("RGBA")
    return pygame.image.fromstring(rgba.tobytes(), rgba.size, "RGBA").convert_alpha()


class ProUI:
    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self._font_paths = self._discover_fonts()
        self._font_cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._text_cache: Dict[Tuple, pygame.Surface] = {}
        self._card_cache: Dict[Tuple, pygame.Surface] = {}
        self._gem_cache: Dict[Tuple, pygame.Surface] = {}
        self._ring_cache: Dict[Tuple, pygame.Surface] = {}
        self._glow_cache: Dict[Tuple, pygame.Surface] = {}

    @staticmethod
    def _discover_fonts() -> Dict[str, str]:
        windir = os.environ.get("WINDIR", r"C:\Windows")
        fdir = os.path.join(windir, "Fonts")
        candidates = {
            "light": ["segoeuil.ttf", "segoeui.ttf"],
            "regular": ["segoeui.ttf", "arial.ttf"],
            "semibold": ["seguisb.ttf", "segoeuib.ttf", "segoeui.ttf"],
            "bold": ["segoeuib.ttf", "arialbd.ttf"],
            "display": ["bahnschrift.ttf", "segoeuib.ttf"],
        }
        resolved: Dict[str, str] = {}
        for weight, names in candidates.items():
            for nm in names:
                p = os.path.join(fdir, nm)
                if os.path.isfile(p):
                    resolved[weight] = p
                    break
        return resolved

    def _get_font(self, weight: str, size: int) -> ImageFont.FreeTypeFont:
        key = (weight, size)
        f = self._font_cache.get(key)
        if f is None:
            path = self._font_paths.get(weight) or self._font_paths.get("regular")
            if path:
                f = ImageFont.truetype(path, size)
            else:
                f = ImageFont.load_default()
            self._font_cache[key] = f
        return f

    def render_text(
        self,
        text: str,
        size: int = 16,
        weight: str = "semibold",
        color: Tuple[int, int, int] = Palette.TEXT_PRIMARY,
        alpha: int = 255,
        glow_color: Optional[Tuple[int, int, int]] = None,
        shadow: bool = True,
    ) -> pygame.Surface:
        key = (text, size, weight, color, alpha, glow_color, shadow)
        cached = self._text_cache.get(key)
        if cached is not None:
            return cached
        if len(self._text_cache) > 650:
            self._text_cache.clear()

        font = self._get_font(weight, size)
        bbox = font.getbbox(text or " ")
        tw = max(4, bbox[2] - bbox[0])
        th = max(4, bbox[3] - bbox[1])
        pad = 14 if glow_color else 6
        img = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
        ox = pad - bbox[0]
        oy = pad - bbox[1]

        if glow_color is not None:
            g_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
            gd = ImageDraw.Draw(g_layer)
            gd.text((ox, oy), text, font=font, fill=(*glow_color, int(alpha * 0.72)))
            g_layer = g_layer.filter(ImageFilter.GaussianBlur(radius=6))
            img = Image.alpha_composite(img, g_layer)
        elif shadow:
            sd = ImageDraw.Draw(img)
            sd.text((ox, oy + 2), text, font=font, fill=(0, 0, 0, int(alpha * 0.50)))

        d = ImageDraw.Draw(img)
        d.text((ox, oy), text, font=font, fill=(*color, alpha))
        surf = _pil_to_surface(img)
        self._text_cache[key] = surf
        return surf

    def draw_text(
        self,
        screen: pygame.Surface,
        text: str,
        pos: Tuple[int, int],
        size: int = 16,
        weight: str = "semibold",
        color: Tuple[int, int, int] = Palette.TEXT_PRIMARY,
        alpha: int = 255,
        align: str = "topleft",
        glow_color: Optional[Tuple[int, int, int]] = None,
        shadow: bool = True,
    ) -> pygame.Rect:
        surf = self.render_text(text, size=size, weight=weight, color=color, alpha=alpha, glow_color=glow_color, shadow=shadow)
        rect = surf.get_rect()
        setattr(rect, align, pos)
        screen.blit(surf, rect)
        return rect

    def draw_card(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        bg_rgba: Tuple[int, int, int, int] = Palette.GLASS_BASE,
        border_rgba: Tuple[int, int, int, int] = Palette.BORDER_SUBTLE,
        radius: int = 16,
        border_w: int = 1,
        shadow: bool = True,
        accent_glow: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        if rect.w <= 4 or rect.h <= 4:
            return
        key = (rect.w, rect.h, bg_rgba, border_rgba, radius, border_w, shadow, accent_glow)
        surf = self._card_cache.get(key)
        if surf is None:
            if len(self._card_cache) > 260:
                self._card_cache.clear()
            pad = 18 if (shadow or accent_glow) else 2
            scale = 2
            W = (rect.w + pad * 2) * scale
            H = (rect.h + pad * 2) * scale
            x0, y0 = pad * scale, pad * scale
            x1, y1 = x0 + rect.w * scale, y0 + rect.h * scale
            rad = radius * scale

            canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))

            if accent_glow is not None:
                gl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                gd = ImageDraw.Draw(gl)
                gd.rounded_rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], radius=rad + 2, fill=(*accent_glow, 95))
                gl = gl.filter(ImageFilter.GaussianBlur(radius=12 * scale // 2))
                canvas = Image.alpha_composite(canvas, gl)
            elif shadow:
                sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                sd = ImageDraw.Draw(sh)
                sd.rounded_rectangle([x0, y0 + 5 * scale, x1, y1 + 5 * scale], radius=rad, fill=(0, 0, 0, 125))
                sh = sh.filter(ImageFilter.GaussianBlur(radius=9 * scale // 2))
                canvas = Image.alpha_composite(canvas, sh)

            body = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            bd = ImageDraw.Draw(body)
            bd.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=bg_rgba)

            if border_w > 0:
                bd.rounded_rectangle(
                    [x0, y0, x1, y1],
                    radius=rad,
                    outline=border_rgba,
                    width=border_w * scale,
                )
            # İnce üst kenar ışıltısı (blok lekesi yapmayan zarif 1px specular çizgi)
            bd.line(
                [(x0 + rad, y0 + 1), (x1 - rad, y0 + 1)],
                fill=(255, 255, 255, min(95, border_rgba[3] + 28)),
                width=scale,
            )

            canvas = Image.alpha_composite(canvas, body)
            final_img = canvas.resize((rect.w + pad * 2, rect.h + pad * 2), Image.Resampling.LANCZOS)
            surf = _pil_to_surface(final_img)
            self._card_cache[key] = surf

        pad = 18 if (shadow or accent_glow) else 2
        screen.blit(surf, (rect.x - pad, rect.y - pad))

    def draw_glow(
        self,
        screen: pygame.Surface,
        cx: int,
        cy: int,
        radius: int,
        color: Tuple[int, int, int],
        alpha: int = 120,
    ) -> None:
        q_r = max(12, (radius // 6) * 6)
        q_a = max(20, min(255, (alpha // 20) * 20))
        key = (q_r, color, q_a)
        surf = self._glow_cache.get(key)
        if surf is None:
            if len(self._glow_cache) > 180:
                self._glow_cache.clear()
            sz = q_r * 2 + 24
            img = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            c = sz // 2
            r_core = max(4, int(q_r * 0.52))
            d.ellipse([c - r_core, c - r_core, c + r_core, c + r_core], fill=(*color, q_a))
            img = img.filter(ImageFilter.GaussianBlur(radius=max(4, q_r // 2)))
            surf = _pil_to_surface(img)
            self._glow_cache[key] = surf
        screen.blit(surf, (cx - surf.get_width() // 2, cy - surf.get_height() // 2))

    def draw_gem(
        self,
        screen: pygame.Surface,
        cx: int,
        cy: int,
        radius: int,
        color: Tuple[int, int, int],
        missed: bool = False,
    ) -> None:
        """2x SSAA + Gaussian Bloom ile pürüzsüz 3D Guitar Hero mücevher notası."""
        q_r = max(8, (radius // 2) * 2)
        eff_col = (85, 94, 112) if missed else color
        key = (q_r, eff_col, missed)
        surf = self._gem_cache.get(key)
        if surf is None:
            if len(self._gem_cache) > 220:
                self._gem_cache.clear()
            scale = 2
            pad = int(q_r * 0.9) + 8
            sz = (q_r * 2 + pad * 2) * scale
            c = sz // 2
            R = q_r * scale

            img = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
            if not missed:
                gl = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
                gd = ImageDraw.Draw(gl)
                gd.ellipse([c - int(R * 1.15), c - int(R * 1.15), c + int(R * 1.15), c + int(R * 1.15)], fill=(*eff_col, 150))
                gl = gl.filter(ImageFilter.GaussianBlur(radius=max(4, int(R * 0.48))))
                img = Image.alpha_composite(img, gl)

            d = ImageDraw.Draw(img)
            # Dış koyu halka + ana mücevher gövdesi + parlak beyaz çekirdek
            d.ellipse([c - R, c - R, c + R, c + R], fill=(*eff_col, 245), outline=(255, 255, 255, 235), width=max(2, int(R * 0.14)))
            r_in = int(R * 0.56)
            bright = (
                min(255, eff_col[0] + 95),
                min(255, eff_col[1] + 95),
                min(255, eff_col[2] + 95),
                250,
            )
            d.ellipse([c - r_in, c - r_in, c + r_in, c + r_in], fill=bright)
            r_dot = max(2, int(R * 0.26))
            d.ellipse([c - r_dot, c - r_dot - int(R * 0.08), c + r_dot, c + r_dot - int(R * 0.08)], fill=(255, 255, 255, 245))

            final = img.resize((q_r * 2 + pad * 2, q_r * 2 + pad * 2), Image.Resampling.LANCZOS)
            surf = _pil_to_surface(final)
            self._gem_cache[key] = surf

        screen.blit(surf, (cx - surf.get_width() // 2, cy - surf.get_height() // 2))

    def draw_ring(
        self,
        screen: pygame.Surface,
        cx: int,
        cy: int,
        radius: int,
        color: Tuple[int, int, int],
        thickness: int = 3,
        alpha: int = 230,
        fill_alpha: int = 0,
        glow: bool = False,
        fill_color: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        """2x SSAA tam pürüzsüz (anti-aliased) çember / hedef halkası."""
        q_r = max(8, (radius // 2) * 2)
        q_a = max(20, min(255, (alpha // 15) * 15))
        q_fa = max(0, min(240, (fill_alpha // 15) * 15))
        eff_fill = fill_color if fill_color is not None else color
        key = (q_r, color, eff_fill, thickness, q_a, q_fa, glow)
        surf = self._ring_cache.get(key)
        if surf is None:
            if len(self._ring_cache) > 320:
                self._ring_cache.clear()
            scale = 2
            pad = 18 if glow else 4
            sz = (q_r * 2 + pad * 2) * scale
            c = sz // 2
            R = q_r * scale

            img = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
            if glow:
                gl = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
                gd = ImageDraw.Draw(gl)
                gd.ellipse([c - R, c - R, c + R, c + R], outline=(*eff_fill, int(q_a * 0.80)), width=(thickness + 3) * scale)
                gl = gl.filter(ImageFilter.GaussianBlur(radius=7 * scale // 2))
                img = Image.alpha_composite(img, gl)

            d = ImageDraw.Draw(img)
            fill_c = (*eff_fill, q_fa) if q_fa > 0 else None
            d.ellipse([c - R, c - R, c + R, c + R], fill=fill_c, outline=(*color, q_a), width=max(2, thickness * scale))
            final = img.resize((q_r * 2 + pad * 2, q_r * 2 + pad * 2), Image.Resampling.LANCZOS)
            surf = _pil_to_surface(final)
            self._ring_cache[key] = surf

        screen.blit(surf, (cx - surf.get_width() // 2, cy - surf.get_height() // 2))

    def draw_aa_line(
        self,
        screen: pygame.Surface,
        p1: Tuple[int, int],
        p2: Tuple[int, int],
        color: Tuple[int, int, int],
        width: int = 2,
        alpha: int = 220,
    ) -> None:
        """OpenCV LINE_AA ile tırtıksız diyagonal/perspektif çizgi."""
        min_x = max(0, min(p1[0], p2[0]) - width - 3)
        min_y = max(0, min(p1[1], p2[1]) - width - 3)
        max_x = min(self.width, max(p1[0], p2[0]) + width + 3)
        max_y = min(self.height, max(p1[1], p2[1]) + width + 3)
        w = max_x - min_x
        h = max_y - min_y
        if w <= 2 or h <= 2:
            return
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.line(
            mask,
            (p1[0] - min_x, p1[1] - min_y),
            (p2[0] - min_x, p2[1] - min_y),
            int(alpha),
            thickness=max(1, width),
            lineType=cv2.LINE_AA,
        )
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        rgb = pygame.surfarray.pixels3d(surf)
        alp = pygame.surfarray.pixels_alpha(surf)
        rgb[:, :, 0] = color[0]
        rgb[:, :, 1] = color[1]
        rgb[:, :, 2] = color[2]
        alp[:, :] = mask.T
        del rgb, alp
        screen.blit(surf, (min_x, min_y))

    def draw_spectrum_curve(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        bands: Optional[np.ndarray],
        accent: Tuple[int, int, int] = Palette.SKY,
    ) -> None:
        """Video-2 (Ableton EQ) tarzı yumuşak anti-aliased spektrum dalga eğrisi."""
        if bands is None or len(bands) < 4 or rect.w < 40 or rect.h < 12:
            return
        w, h = rect.w, rect.h
        xs_src = np.linspace(0, w - 1, len(bands))
        xs_dense = np.arange(w, dtype=np.float32)
        vals = np.clip(bands, 0.02, 1.0)
        ys_norm = np.interp(xs_dense, xs_src, vals)
        # Yumuşatma (Gaussian benzeri konvolüsyon)
        kernel = np.hanning(13)
        kernel /= np.sum(kernel)
        ys_smooth = np.convolve(np.pad(ys_norm, (6, 6), mode="edge"), kernel, mode="valid")
        ys_px = (h - 3 - ys_smooth * (h - 7)).astype(np.int32)

        pts = np.column_stack((xs_dense.astype(np.int32), ys_px)).reshape((-1, 1, 2))
        poly = np.vstack(([[0, h - 1]], pts.reshape(-1, 2), [[w - 1, h - 1]])).reshape((-1, 1, 2))

        fill_mask = np.zeros((h, w), dtype=np.uint8)
        stroke_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(fill_mask, [poly], 65, lineType=cv2.LINE_AA)
        cv2.polylines(stroke_mask, [pts], isClosed=False, color=235, thickness=2, lineType=cv2.LINE_AA)

        # Dikey gradyan sönümleme
        v_grad = np.linspace(1.0, 0.18, h, dtype=np.float32)[:, None]
        total_a = np.clip(fill_mask * v_grad + stroke_mask, 0, 255).astype(np.uint8)

        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        rgb = pygame.surfarray.pixels3d(surf)
        alp = pygame.surfarray.pixels_alpha(surf)
        rgb[:, :, 0] = accent[0]
        rgb[:, :, 1] = accent[1]
        rgb[:, :, 2] = accent[2]
        alp[:, :] = total_a.T
        del rgb, alp
        screen.blit(surf, rect.topleft)
