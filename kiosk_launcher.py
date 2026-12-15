"""
AirBeat Studio (Kiosk Edition) — Taşınabilir EXE Bootstrapper
-------------------------------------------------------------
PyInstaller ile derlendiğinde bile, klasördeki güncel `main.py`, `core/`, `instruments/`
ve `ui/` dosyalarını doğrudan çalıştırır. Böylece `AutoUpdater` GitHub'dan yeni bir
revize indirdiğinde, kullanıcının yeni EXE indirmesine gerek kalmadan yapılan tüm
kod ve ses revizeleri anında aktif olur!
"""

import os
import runpy
import sys
import traceback

# PyInstaller'ın tüm kütüphaneleri (cv2, mediapipe, pygame, numpy, sounddevice, scipy)
# EXE içerisine dahil etmesi için açık importlar:
import cv2  # noqa: F401
import mediapipe  # noqa: F401
from mediapipe.tasks import python as mp_python  # noqa: F401
from mediapipe.tasks.python import vision as mp_vision  # noqa: F401
import numpy  # noqa: F401
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: F401
import pygame  # noqa: F401
import scipy  # noqa: F401
from scipy import ndimage, signal  # noqa: F401
import sounddevice  # noqa: F401


def _get_app_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _run_self_test(app_dir: str) -> int:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    from core.hand_tracker import HandTracker
    from core.rhythm_game import RhythmGameEngine
    from core.song_analyzer import load_audio_stereo
    from ui.vfx_renderer import VFXRenderer

    tracker = HandTracker(width=640, height=360)
    vfx = VFXRenderer(width=640, height=360)
    rhythm = RhythmGameEngine()
    assert len(rhythm.songs) > 0, "No songs loaded"
    sample_song = rhythm.songs[0]
    if sample_song.song_dir:
        stems_dir = os.path.join(sample_song.song_dir, "stems")
        if os.path.isdir(stems_dir):
            first_stem = sorted(os.listdir(stems_dir))[0]
            arr, sr = load_audio_stereo(os.path.join(stems_dir, first_stem))
            assert len(arr) > 1000 and sr == 44100
    _ = signal.butter(2, 0.25)
    _ = ndimage.uniform_filter1d(numpy.ones(16, dtype=numpy.float32), size=3)
    del tracker, vfx
    pygame.quit()
    with open(os.path.join(app_dir, "self_test_ok.txt"), "w", encoding="utf-8") as f:
        f.write("SELF_TEST_PASSED\n")
    return 0


def main() -> None:
    app_dir = _get_app_dir()
    os.chdir(app_dir)
    # Klasördeki güncel kaynak dosyalarının (_internal içindeki eski kopyalardan önce) yüklenmesini sağla
    if app_dir in sys.path:
        sys.path.remove(app_dir)
    sys.path.insert(0, app_dir)

    if "--self-test" in sys.argv:
        sys.exit(_run_self_test(app_dir))

    external_main = os.path.join(app_dir, "main.py")
    if os.path.exists(external_main):
        runpy.run_path(external_main, run_name="__main__")
    else:
        import main as bundled_main
        app = bundled_main.AirBeatStudioApp()
        app.run()


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        try:
            err_path = os.path.join(_get_app_dir(), "crash_log.txt")
            with open(err_path, "w", encoding="utf-8") as f:
                f.write(traceback.format_exc())
        except Exception:
            pass
        raise
