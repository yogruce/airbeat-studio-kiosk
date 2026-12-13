"""
AirBeat Studio — Commercial Pro & Kiosk Edition (16:9 Yatay & 9:16 Dikey Kiosk)
-------------------------------------------------------------------------------
- Açılışta otomatik şarkı başlatmaz: Profesyonel Sahne & Şarkı Seçim Lobisi ile açılır.
- 3 Zorluk Seviyesi: Çocuk / Kolay · Standart · Usta / Hızlı ([Z] veya Lobi seçici)
- Kiosk Totem Desteği: Dikey Kiosk (720x1280 / 9:16) <-> Yatay Sahne (1280x720 / 16:9) ([D] veya Lobi butonu)
- Tüm ayarları kiosk_config.json dosyasında kalıcı saklar.
"""

from __future__ import annotations

import time
from typing import Dict
import cv2
import numpy as np
import pygame

from core.audio_engine import AudioEngine
from core.hand_tracker import HandTracker
from core.kiosk_config import load_kiosk_config, save_kiosk_config
from core.looper import LiveLooper
from core.rhythm_game import RhythmGameEngine
from core.scale_quantizer import ScaleQuantizer
from core.updater import AutoUpdater, restart_application
from instruments.air_drums import AirDrumsInstrument
from instruments.air_guitar import AirGuitarInstrument
from instruments.air_piano import AirPianoInstrument
from instruments.air_synth import AirSynthInstrument
from instruments.maestro_conductor import MaestroConductorInstrument
from ui.pro_ui import Palette
from ui.vfx_renderer import INSTRUMENT_DISPLAY_META, VFXRenderer


class AirBeatStudioApp:
    LANDSCAPE_SIZE = (1280, 720)
    PORTRAIT_SIZE = (720, 1280)

    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("AirBeat Studio")

        self.config = load_kiosk_config()
        info = pygame.display.Info()
        orient_pref = str(self.config.get("orientation", "auto")).lower()
        if orient_pref == "portrait":
            self.is_portrait = True
        elif orient_pref == "landscape":
            self.is_portrait = False
        else:
            # Otomatik: fiziksel kiosk monitörü dikeyse (örn. 1080x1920) otomatik dikey modda aç!
            self.is_portrait = bool(info.current_h > info.current_w and info.current_w > 0)

        self.width, self.height = self.PORTRAIT_SIZE if self.is_portrait else self.LANDSCAPE_SIZE
        self.is_fullscreen: bool = bool(self.config.get("fullscreen", False))
        self.screen = self._create_display_surface()
        self.clock = pygame.time.Clock()
        self.show_settings = False

        # Kamera Başlatma ve Optikler
        self.camera_index: int = int(self.config.get("camera_index", 0))
        self.camera_status = "Bağlanıyor..."
        self.camera_ready = False
        self.camera_zoom: float = float(self.config.get("camera_zoom", 1.0))
        self.camera_rotation: int = int(self.config.get("camera_rotation", 0))
        self.camera_mirror: bool = bool(self.config.get("camera_mirror", True))
        self.camera_flip_v: bool = False
        self.cap = None
        self._open_camera(self.camera_index)

        # Çekirdek Motorlar
        self.audio = AudioEngine()
        self.audio.master_volume = float(self.config.get("master_volume", 1.0))
        self.audio.backing_volume = float(self.config.get("backing_volume", 0.90))
        self.tracker = HandTracker(width=self.width, height=self.height)
        self.tracker.sensitivity = float(self.config.get("sensitivity", 1.15))
        self.quantizer = ScaleQuantizer()
        self.looper = LiveLooper(loop_duration=8.0)
        self.rhythm = RhythmGameEngine(initial_difficulty=str(self.config.get("difficulty", "orta")))
        self.rhythm.bind_audio(self.audio)
        self.vfx = VFXRenderer(width=self.width, height=self.height)
        self.vfx.visual_mode = int(self.config.get("visual_mode", 1)) % 5

        # 5 Odaklı Stüdyo Performans Modülü
        self.drums = AirDrumsInstrument(self.width, self.height)
        self.guitar = AirGuitarInstrument(self.width, self.height)
        self.piano = AirPianoInstrument(self.width, self.height)
        self.maestro = MaestroConductorInstrument(self.width, self.height)
        self.synth = AirSynthInstrument(self.width, self.height)

        self.instrument_names = [
            self.drums.NAME,
            self.guitar.NAME,
            self.piano.NAME,
            self.maestro.NAME,
            self.synth.NAME,
        ]
        self.current_inst_idx: int = 1
        self._sync_instrument_selection()

        self.last_hover_switch: float = 0.0
        self.lobby_targets: Dict[str, object] = {}
        self.settings_buttons: Dict[str, pygame.Rect] = {}

        self.updater = AutoUpdater()
        self.restart_requested: bool = False
        self.updater.check_and_auto_update_async(self._on_auto_update_ready)

    def _create_display_surface(self) -> pygame.Surface:
        flags = pygame.DOUBLEBUF
        if self.is_fullscreen:
            flags |= pygame.FULLSCREEN | pygame.SCALED
        return pygame.display.set_mode((self.width, self.height), flags)

    def _persist_config(self) -> None:
        self.config.update(
            {
                "orientation": "portrait" if self.is_portrait else "landscape",
                "fullscreen": self.is_fullscreen,
                "difficulty": self.rhythm.difficulty,
                "camera_index": self.camera_index,
                "camera_zoom": self.camera_zoom,
                "camera_rotation": self.camera_rotation,
                "camera_mirror": self.camera_mirror,
                "visual_mode": self.vfx.visual_mode,
                "master_volume": self.audio.master_volume,
                "backing_volume": self.audio.backing_volume,
                "sensitivity": self.tracker.sensitivity,
            }
        )
        save_kiosk_config(self.config)

    def toggle_orientation(self) -> None:
        self.rhythm.stop_to_lobby(save_result=False)
        self.is_portrait = not self.is_portrait
        self.width, self.height = self.PORTRAIT_SIZE if self.is_portrait else self.LANDSCAPE_SIZE
        self.screen = self._create_display_surface()
        self.tracker.width = self.width
        self.tracker.height = self.height
        self.vfx.resize(self.width, self.height)
        self.drums.resize(self.width, self.height)
        self.guitar.resize(self.width, self.height)
        self.piano.resize(self.width, self.height)
        self.maestro.resize(self.width, self.height)
        self.synth.resize(self.width, self.height)
        self._persist_config()

    def toggle_fullscreen(self) -> None:
        self.is_fullscreen = not self.is_fullscreen
        self.screen = self._create_display_surface()
        self._persist_config()

    def _sync_instrument_selection(self) -> None:
        inst_name = self.instrument_names[self.current_inst_idx]
        self.audio.stop_all_continuous()
        self.audio.stem_player.set_active_instrument(inst_name)
        self.rhythm.select_best_song_for_instrument(inst_name)

    def _on_auto_update_ready(self) -> None:
        self.restart_requested = True

    def trigger_manual_update(self) -> None:
        if self.updater.is_updating:
            return
        import threading

        def _job() -> None:
            info = self.updater.check_for_updates()
            if info.get("has_update"):
                if self.updater.apply_update():
                    time.sleep(0.8)
                    self.restart_requested = True

        threading.Thread(target=_job, daemon=True).start()

    def _open_camera(self, cam_idx: int) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass

        cap = cv2.VideoCapture(cam_idx)
        ok, test_frame = False, None
        for _ in range(8):
            ok, test_frame = cap.read()
            if ok and test_frame is not None and test_frame.mean() > 15.0:
                break
            time.sleep(0.04)

        if not ok or test_frame is None or test_frame.mean() < 3.0:
            cap.release()
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            for _ in range(8):
                ok, test_frame = cap.read()
                if ok and test_frame is not None and test_frame.mean() > 15.0:
                    break
                time.sleep(0.04)

        if ok and test_frame is not None and test_frame.mean() >= 1.0:
            self.cap = cap
            h, w = test_frame.shape[:2]
            self.camera_status = f"Aktif ({w}x{h})"
            self.camera_ready = True
        else:
            self.cap = cap
            self.camera_status = "Kamera Sinyali Yok"
            self.camera_ready = False

    def cycle_camera(self) -> None:
        for next_idx in ((self.camera_index + 1) % 3, 0):
            test_cap = cv2.VideoCapture(next_idx)
            ok, frm = test_cap.read()
            test_cap.release()
            if ok and frm is not None:
                self.camera_index = next_idx
                self._open_camera(self.camera_index)
                self._persist_config()
                return
        self._open_camera(0)

    def switch_instrument(self, new_idx: int) -> None:
        new_idx = new_idx % len(self.instrument_names)
        if new_idx != self.current_inst_idx:
            self.current_inst_idx = new_idx
            self._sync_instrument_selection()

    def _handle_settings_click(self, mx: int, my: int) -> None:
        for key, rect in self.settings_buttons.items():
            if not rect.collidepoint(mx, my):
                continue
            if key == "close":
                self.show_settings = False
            elif key.startswith("tab_"):
                self.vfx.settings_tab = int(key.split("_")[1]) % 3
            elif key == "orient":
                self.toggle_orientation()
            elif key == "fullscreen":
                self.toggle_fullscreen()
            elif key == "camera":
                self.cycle_camera()
            elif key == "cam_zoom_dec":
                self.camera_zoom = max(1.0, round(self.camera_zoom - 0.1, 1))
                self._persist_config()
            elif key == "cam_zoom_inc":
                self.camera_zoom = min(2.0, round(self.camera_zoom + 0.1, 1))
                self._persist_config()
            elif key == "cam_rotate":
                self.camera_rotation = (self.camera_rotation + 90) % 360
                self._persist_config()
            elif key == "cam_mirror":
                self.camera_mirror = not self.camera_mirror
                self._persist_config()
            elif key == "visual_mode":
                self.vfx.cycle_visual_mode()
                self._persist_config()
            elif key == "hand_skel":
                self.vfx.show_hand_skeleton = not self.vfx.show_hand_skeleton
            elif key == "difficulty":
                self.rhythm.cycle_difficulty()
                self._persist_config()
            elif key == "audio_out":
                self.audio.cycle_output_device()
            elif key == "master_dec":
                self.audio.master_volume = max(0.0, round(self.audio.master_volume - 0.1, 2))
                self._persist_config()
            elif key == "master_inc":
                self.audio.master_volume = min(1.5, round(self.audio.master_volume + 0.1, 2))
                self._persist_config()
            elif key == "backing_dec":
                self.audio.backing_volume = max(0.0, round(self.audio.backing_volume - 0.1, 2))
                self._persist_config()
            elif key == "backing_inc":
                self.audio.backing_volume = min(1.5, round(self.audio.backing_volume + 0.1, 2))
                self._persist_config()
            elif key == "sens_dec":
                self.tracker.sensitivity = max(0.5, round(self.tracker.sensitivity - 0.1, 2))
                self._persist_config()
            elif key == "sens_inc":
                self.tracker.sensitivity = min(2.0, round(self.tracker.sensitivity + 0.1, 2))
                self._persist_config()
            elif key == "update":
                self.trigger_manual_update()
            break

    def _handle_lobby_click(self, mx: int, my: int) -> None:
        orient_rect = self.lobby_targets.get("orient")
        if isinstance(orient_rect, pygame.Rect) and orient_rect.collidepoint(mx, my):
            self.toggle_orientation()
            return

        set_rect = self.lobby_targets.get("settings")
        if isinstance(set_rect, pygame.Rect) and set_rect.collidepoint(mx, my):
            self.show_settings = True
            return

        for rect, idx in self.lobby_targets.get("inst_tabs", []):
            if rect.collidepoint(mx, my):
                self.switch_instrument(idx)
                return

        for rect, s_idx in self.lobby_targets.get("songs", []):
            if rect.collidepoint(mx, my):
                self.rhythm.select_song_index(s_idx)
                return

        for rect, d_key in self.lobby_targets.get("diffs", []):
            if rect.collidepoint(mx, my):
                self.rhythm.set_difficulty(d_key)
                self._persist_config()
                return

        start_rect = self.lobby_targets.get("start")
        if isinstance(start_rect, pygame.Rect) and start_rect.collidepoint(mx, my):
            self.rhythm.start_countdown()

    def _apply_camera_transform(self, frame: np.ndarray) -> np.ndarray:
        if self.camera_rotation == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif self.camera_rotation == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif self.camera_rotation == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        if self.camera_mirror and self.camera_flip_v:
            frame = cv2.flip(frame, -1)
        elif self.camera_mirror:
            frame = cv2.flip(frame, 1)
        elif self.camera_flip_v:
            frame = cv2.flip(frame, 0)

        # Oran koruyucu merkez kırpma (Dikey 9:16 Kiosk modunda görüntünün basıklaşmasını %100 önler!)
        fh, fw = frame.shape[:2]
        target_aspect = self.width / float(self.height)
        src_aspect = fw / float(max(1, fh))
        if abs(src_aspect - target_aspect) > 0.03:
            if src_aspect > target_aspect:
                new_w = max(32, int(fh * target_aspect))
                x0 = (fw - new_w) // 2
                frame = frame[:, x0 : x0 + new_w]
            else:
                new_h = max(32, int(fw / target_aspect))
                y0 = (fh - new_h) // 2
                frame = frame[y0 : y0 + new_h, :]

        if self.camera_zoom > 1.02:
            fh, fw = frame.shape[:2]
            cw = max(32, int(fw / self.camera_zoom))
            ch = max(32, int(fh / self.camera_zoom))
            x0 = (fw - cw) // 2
            y0 = (fh - ch) // 2
            frame = frame[y0 : y0 + ch, x0 : x0 + cw]

        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        return frame

    def _get_camera_frame(self) -> np.ndarray:
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None and frame.size > 0:
                self.camera_ready = True
                return self._apply_camera_transform(frame)

        y = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None]
        bg = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        bg[:, :, 0] = (28 + 18 * (1.0 - y)).astype(np.uint8)
        bg[:, :, 1] = (18 + 14 * (1.0 - y)).astype(np.uint8)
        bg[:, :, 2] = (14 + 10 * (1.0 - y)).astype(np.uint8)
        return bg

    def render_active_stage(self, active_hands, dt: float) -> None:
        cur_key = self.instrument_names[self.current_inst_idx]
        _, _, _, accent = INSTRUMENT_DISPLAY_META.get(cur_key, ("", "", "", Palette.SKY))

        if cur_key == "BATERI":
            self.drums.update_and_render(self.screen, active_hands, self.audio, self.vfx, self.looper, dt, rhythm=self.rhythm)
        elif cur_key == "GITAR":
            self.guitar.update_and_render(self.screen, active_hands, self.audio, self.quantizer, self.vfx, self.looper, dt, rhythm=self.rhythm)
        elif cur_key == "PIYANO":
            self.piano.update_and_render(self.screen, active_hands, self.audio, self.quantizer, self.vfx, self.looper, dt, rhythm=self.rhythm)
        elif cur_key == "MAESTRO":
            self.maestro.update_and_render(self.screen, active_hands, self.audio, self.quantizer, self.vfx, self.looper, dt, rhythm=self.rhythm)
        elif cur_key == "SYNTH":
            self.synth.update_and_render(self.screen, active_hands, self.audio, self.quantizer, self.vfx, self.looper, dt, rhythm=self.rhythm)

        self.rhythm.render_game_hud(self.screen, self.vfx, self.width, self.height)
        self.vfx.render_bottom_spectrum(self.screen, self.audio.spectrum_bands, accent=accent)

    def run(self) -> None:
        running = True
        prev_time = time.perf_counter()

        while running:
            now = time.perf_counter()
            dt = max(0.001, min(0.1, now - prev_time))
            prev_time = now
            fps = self.clock.get_fps() or 60.0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if self.show_settings:
                            self.show_settings = False
                        elif self.rhythm.enabled:
                            self.rhythm.stop_to_lobby(save_result=True)
                        else:
                            running = False
                    elif event.key == pygame.K_s:
                        if self.rhythm.is_lobby:
                            self.show_settings = not self.show_settings
                    elif event.key == pygame.K_d:
                        self.toggle_orientation()
                    elif event.key == pygame.K_z:
                        if self.rhythm.is_lobby:
                            self.rhythm.cycle_difficulty()
                            self._persist_config()
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        if not self.show_settings and self.rhythm.is_lobby:
                            self.rhythm.start_countdown()
                    elif event.key == pygame.K_SPACE:
                        if not self.show_settings:
                            if self.rhythm.is_lobby:
                                self.rhythm.start_countdown()
                            elif self.instrument_names[self.current_inst_idx] == "BATERI":
                                self.drums.trigger_kick_pedal(self.audio, self.vfx, self.looper, rhythm=self.rhythm)
                    elif event.key == pygame.K_t:
                        self.rhythm.next_song(inst_filter=self.instrument_names[self.current_inst_idx])
                    elif event.key == pygame.K_1:
                        self.switch_instrument(0)
                    elif event.key == pygame.K_2:
                        self.switch_instrument(1)
                    elif event.key == pygame.K_3:
                        self.switch_instrument(2)
                    elif event.key == pygame.K_4:
                        self.switch_instrument(3)
                    elif event.key == pygame.K_5:
                        self.switch_instrument(4)
                    elif event.key == pygame.K_v:
                        self.vfx.cycle_visual_mode()
                        self._persist_config()
                    elif event.key == pygame.K_f:
                        self.toggle_fullscreen()
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mx, my = event.pos
                    if self.show_settings:
                        self._handle_settings_click(mx, my)
                    elif self.rhythm.enabled:
                        if self.rhythm.stop_button_rect.collidepoint(mx, my):
                            self.rhythm.stop_to_lobby(save_result=True)
                    else:
                        self._handle_lobby_click(mx, my)

            bgr_mirrored = self._get_camera_frame()
            self.tracker.process_frame(bgr_mirrored)
            active_hands = self.tracker.get_active_hands()

            self.vfx.render_camera_background(self.screen, bgr_mirrored, in_lobby=self.rhythm.is_lobby)

            if not self.show_settings:
                if self.rhythm.enabled:
                    self.rhythm.update(dt, self.audio)
                    if self.rhythm.enabled:
                        self.render_active_stage(active_hands, dt)
                if self.rhythm.is_lobby:
                    self.lobby_targets = self.vfx.render_lobby(
                        self.screen,
                        self.instrument_names,
                        self.current_inst_idx,
                        self.rhythm,
                        active_hands,
                        fps,
                        self.camera_ready,
                        self.audio.spectrum_bands,
                        dt,
                    )
                    if self.lobby_targets.get("hand_triggered_start"):
                        self.rhythm.start_countdown()

                    nav_limit_y = 136 if self.is_portrait else 84
                    if (now - self.last_hover_switch) > 0.65:
                        for hand in active_hands:
                            if len(hand.landmarks_px) > 8:
                                tx, ty = hand.landmarks_px[8]
                                if ty < nav_limit_y:
                                    for rect, idx in self.lobby_targets.get("inst_tabs", []):
                                        if rect.collidepoint(tx, ty) and idx != self.current_inst_idx:
                                            self.switch_instrument(idx)
                                            self.last_hover_switch = now
                                            break

            self.vfx.render_hands_and_vfx(self.screen, active_hands, dt)

            if self.show_settings:
                settings_state = {
                    "is_portrait": self.is_portrait,
                    "is_fullscreen": self.is_fullscreen,
                    "difficulty_label": self.rhythm.profile["label"],
                    "camera_index": self.camera_index,
                    "camera_status": self.camera_status,
                    "camera_zoom": self.camera_zoom,
                    "camera_rotation": self.camera_rotation,
                    "camera_mirror": self.camera_mirror,
                    "output_dev": self.audio.current_output_name,
                    "master_vol": self.audio.master_volume,
                    "backing_vol": self.audio.backing_volume,
                    "sensitivity": self.tracker.sensitivity,
                    "update_status": self.updater.status_text,
                }
                self.settings_buttons = self.vfx.render_settings_modal(self.screen, settings_state)

            pygame.display.flip()
            self.clock.tick(60)

            if self.restart_requested:
                self.audio.close()
                if self.cap is not None and self.cap.isOpened():
                    self.cap.release()
                pygame.quit()
                restart_application()
                return

        self.audio.close()
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        pygame.quit()


if __name__ == "__main__":
    app = AirBeatStudioApp()
    app.run()
