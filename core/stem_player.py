"""
AirBeat Studio — True Guitar Hero Multi-Stem Synchronized Audio Player
----------------------------------------------------------------------
- Otomatik çalmaz (playing=False başlar; yalnızca kullanıcı BAŞLAT dediğinde çalar).
- Sahte MIDI/nota sesi yoktur: müziğin kendisi doğrudan gerçek Suno WAV stem'leridir.
- Gerçek Guitar Hero Dinamik Miksaj:
  * Şarkı %100 stüdyo kalitesiyle başlar ve oyuncu hedefleri vurduğu sürece %100 kesintisiz akar.
  * Oyuncu bir hedefi kaçırdığında (MISS) yalnızca çaldığı enstrümanın stem'i (%8'e) kısılır;
    bir sonraki isabetli harekette anında %100 güce geri döner.
- Maestro modunda sol el yüksekliği orkestra gürlüğünü (crescendo) kontrol eder.
- Cyber Synth modunda sol el yüksekliği gerçek zamanlı DJ Low-Pass Filter uygular.
"""

from __future__ import annotations

import os
import threading
from typing import Dict, Optional

import numpy as np

from core.song_analyzer import TARGET_SR, load_audio_stereo

INSTRUMENT_TO_STEM_PREF: Dict[str, tuple] = {
    "BATERI": ("drums",),
    "GITAR": ("guitar", "melody", "synth"),
    "PIYANO": ("piano", "melody", "synth"),
    "MAESTRO": ("strings", "other", "piano"),
    "SYNTH": ("synth", "melody", "other"),
}


class StemPlayer:
    def __init__(self, sample_rate: int = TARGET_SR) -> None:
        self.sample_rate = sample_rate
        self.lock = threading.Lock()
        self.stems: Dict[str, np.ndarray] = {}
        self.total_samples: int = 0
        self.cursor: int = 0
        self.playing: bool = False
        self.finished_once: bool = False
        self.song_dir: Optional[str] = None

        # Guitar Hero stem kontrolü
        self.active_instrument: str = "GITAR"
        self.active_stem_key: Optional[str] = None
        self.muted_by_miss: bool = False
        self.lead_gate: float = 1.0
        self.hit_punch: float = 0.0
        self.lead_duck_floor: float = 0.08

        # Canlı performans DSP parametreleri (Maestro & Cyber DJ)
        self.orchestra_expression: float = 0.92  # 0.45 .. 1.18
        self.dj_filter_cutoff: float = 1.0       # 0.12 .. 1.0 (1.0 = tamamen açık)
        self._lp_state_l: float = 0.0
        self._lp_state_r: float = 0.0

    @property
    def is_loaded(self) -> bool:
        return self.total_samples > 0 and len(self.stems) > 0

    @property
    def duration_sec(self) -> float:
        if self.total_samples <= 0:
            return 0.0
        return self.total_samples / float(self.sample_rate)

    def load_song_dir(self, song_dir: str, auto_play: bool = False) -> bool:
        stems_dir = os.path.join(song_dir, "stems")
        if not os.path.isdir(stems_dir):
            return False

        loaded: Dict[str, np.ndarray] = {}
        max_len = 0
        # Aynı stem için hem .ogg hem .wav varsa .ogg tercih et
        files_by_key: Dict[str, str] = {}
        for fname in sorted(os.listdir(stems_dir)):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in (".ogg", ".wav", ".mp3"):
                continue
            key = os.path.splitext(fname)[0].lower()
            if key not in files_by_key or ext == ".ogg":
                files_by_key[key] = fname

        for key, fname in sorted(files_by_key.items()):
            try:
                arr, _ = load_audio_stereo(os.path.join(stems_dir, fname), self.sample_rate)
                if len(arr) > 0:
                    loaded[key] = arr
                    max_len = max(max_len, len(arr))
            except Exception as e:
                print(f"[StemPlayer] Stem yuklenemedi ({fname}): {e}")

        if not loaded or max_len == 0:
            return False

        for k, arr in list(loaded.items()):
            if len(arr) < max_len:
                pad = np.zeros((max_len, 2), dtype=np.float32)
                pad[: len(arr)] = arr
                loaded[k] = pad

        with self.lock:
            self.stems = loaded
            self.total_samples = max_len
            self.cursor = 0
            self.song_dir = song_dir
            self.playing = bool(auto_play)
            self.finished_once = False
            self.muted_by_miss = False
            self.lead_gate = 1.0
            self.hit_punch = 0.0
            self._lp_state_l = 0.0
            self._lp_state_r = 0.0
            self._resolve_active_stem()
        return True

    def unload(self) -> None:
        with self.lock:
            self.stems = {}
            self.total_samples = 0
            self.cursor = 0
            self.playing = False
            self.finished_once = False
            self.song_dir = None
            self.active_stem_key = None

    def set_active_instrument(self, inst_name: str) -> None:
        with self.lock:
            self.active_instrument = inst_name
            if inst_name != "SYNTH":
                self.dj_filter_cutoff = 1.0
            if inst_name != "MAESTRO":
                self.orchestra_expression = 0.95
            self._resolve_active_stem()

    def _resolve_active_stem(self) -> None:
        prefs = INSTRUMENT_TO_STEM_PREF.get(self.active_instrument, ("guitar", "piano", "melody"))
        for k in prefs:
            if k in self.stems:
                self.active_stem_key = k
                return
        self.active_stem_key = next(iter(self.stems.keys()), None)

    def start_performance(self) -> None:
        with self.lock:
            self.cursor = 0
            self.muted_by_miss = False
            self.lead_gate = 1.0
            self.hit_punch = 0.0
            self.finished_once = False
            self.playing = True

    def stop_performance(self) -> None:
        with self.lock:
            self.playing = False
            self.cursor = 0
            self.muted_by_miss = False
            self.lead_gate = 1.0

    def notify_hit(self, hold_sec: float = 2.0) -> None:
        """İsabetli vuruşta aktif stem %100 açık kalır ve hafif dinamik vurgu alır."""
        with self.lock:
            self.muted_by_miss = False
            self.lead_gate = 1.0
            self.hit_punch = 0.14

    def notify_recovery(self) -> None:
        """Nota aralarında oyuncu doğru hareket yaptığında kısılmış stem'i geri açar."""
        with self.lock:
            self.muted_by_miss = False

    def notify_miss(self) -> None:
        """Hedef kaçırıldığında yalnızca oyuncunun çaldığı enstrümanın stem'ini kısar."""
        with self.lock:
            self.muted_by_miss = True

    def set_playing(self, playing: bool) -> None:
        with self.lock:
            self.playing = playing

    def reset_cursor(self) -> None:
        with self.lock:
            self.cursor = 0
            self.muted_by_miss = False
            self.lead_gate = 1.0
            self.hit_punch = 0.0
            self.finished_once = False

    def get_position_sec(self) -> float:
        with self.lock:
            if self.total_samples <= 0:
                return 0.0
            return self.cursor / float(self.sample_rate)

    def mix_into(self, outdata: np.ndarray, frames: int, gain: float = 0.92) -> None:
        """AudioEngine callback içinde sıfır gecikmeli senkron stem miksajı + canlı DJ filtre."""
        with self.lock:
            if not self.playing or self.total_samples <= 0 or gain <= 0.002:
                return

            dt_block = frames / float(self.sample_rate)
            target_gate = self.lead_duck_floor if self.muted_by_miss else 1.0
            slew = 14.0 if not self.muted_by_miss else 6.5
            self.lead_gate += (target_gate - self.lead_gate) * min(1.0, dt_block * slew)
            if self.hit_punch > 0.001:
                self.hit_punch = max(0.0, self.hit_punch - dt_block * 0.65)

            expr = self.orchestra_expression if self.active_instrument == "MAESTRO" else 1.0
            lead_mult = (self.lead_gate + self.hit_punch) * expr
            back_mult = (0.72 + 0.28 * expr) if self.active_instrument == "MAESTRO" else 0.94

            mix_buf = np.zeros((frames, 2), dtype=np.float32)
            rem = self.total_samples - self.cursor
            if rem >= frames:
                sl = slice(self.cursor, self.cursor + frames)
                for key, arr in self.stems.items():
                    g = gain * (lead_mult if key == self.active_stem_key else back_mult)
                    mix_buf += arr[sl] * g
                self.cursor += frames
                if self.cursor >= self.total_samples:
                    self.cursor = 0
                    self.playing = False
                    self.finished_once = True
            else:
                first = rem
                for key, arr in self.stems.items():
                    g = gain * (lead_mult if key == self.active_stem_key else back_mult)
                    if first > 0:
                        mix_buf[:first] += arr[self.cursor : self.total_samples] * g
                # Şarkı bittiğinde otomatik başa sarmak yerine performansı tamamla!
                self.cursor = 0
                self.playing = False
                self.finished_once = True

            # Cyber Synth modunda canlı DJ Low-Pass Filter (Video 2 Ableton hissi!)
            cutoff = self.dj_filter_cutoff
            if cutoff < 0.96:
                # üstel frekans haritası: 0.12 -> ~320 Hz, 0.96 -> ~16 kHz
                fc = 240.0 * (65.0 ** cutoff)
                alpha = float(min(0.99, (2.0 * np.pi * fc) / (2.0 * np.pi * fc + self.sample_rate)))
                st_l = self._lp_state_l
                st_r = self._lp_state_r
                col_l = mix_buf[:, 0]
                col_r = mix_buf[:, 1]
                for i in range(frames):
                    st_l += alpha * (col_l[i] - st_l)
                    st_r += alpha * (col_r[i] - st_r)
                    col_l[i] = st_l
                    col_r[i] = st_r
                self._lp_state_l = float(st_l)
                self._lp_state_r = float(st_r)

            outdata += mix_buf
