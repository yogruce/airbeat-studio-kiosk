"""
AirBeat Studio — Non-AI DSP Stem Separator & Rhythm Chart Analyzer
------------------------------------------------------------------
Yapay zeka (neural network) gerektirmeden, saf sinyal işleme (STFT HPSS +
Butterworth frekans ayrımı + spectral flux onset & pitch analizi) ile:
1. Tek bir WAV dosyasını 4 senkronize stem'e ayırır:
   - drums.wav (Percussive HPSS)
   - bass.wav (Harmonic Low < 190 Hz)
   - melody.wav (Harmonic Mid 190–3800 Hz — Gitar / Piyano / Yaylılar)
   - other.wav (Harmonic High > 3800 Hz)
2. Veya Suno AI'dan indirilmiş hazır Stem WAV klasörünü doğrudan içe aktarır.
3. Şarkının BPM, beat offset, dinamik enerji eğrisi ve her enstrüman için
   oynanabilir Guitar Hero / Synthesia / Bateri nota haritasını (chart.json) üretir.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

TARGET_SR = 44100

NOTE_NAMES_TR = ["Do", "Do#", "Re", "Re#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si"]

# Suno stem dosya adlarını standart kategorilere eşle
STEM_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "drums": ("drum", "perc", "kick", "snare", "beat", "rythm", "rhythm"),
    "bass": ("bass", "sub", "808"),
    "guitar": ("guitar", "gtr", "electric", "acoustic"),
    "piano": ("piano", "key", "keyboard", "rhodes", "organ", "harp"),
    "strings": ("string", "violin", "cello", "orchestra", "brass", "horn", "choir"),
    "synth": ("synth", "pad", "lead", "arp", "fx", "elec"),
    "vocals": ("vocal", "vox", "voice", "sing"),
}


def slugify(text: str) -> str:
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    s = text.translate(tr_map).lower().strip()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "custom_song"


def load_wav_stereo(path: str, target_sr: int = TARGET_SR) -> Tuple[np.ndarray, int]:
    """WAV dosyasını float32 stereo (-1..1) ve 44.1 kHz olarak yükler."""
    sr, data = wavfile.read(path)
    if data.dtype == np.int16:
        audio = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        audio = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        audio = (data.astype(np.float32) - 128.0) / 128.0
    else:
        audio = data.astype(np.float32)

    if audio.ndim == 1:
        audio = np.column_stack((audio, audio))
    elif audio.shape[1] > 2:
        audio = audio[:, :2]

    if sr != target_sr and len(audio) > 0:
        g = math.gcd(int(sr), int(target_sr))
        up = int(target_sr // g)
        down = int(sr // g)
        left = signal.resample_poly(audio[:, 0], up, down).astype(np.float32)
        right = signal.resample_poly(audio[:, 1], up, down).astype(np.float32)
        audio = np.column_stack((left, right))

    peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    if peak > 1.0:
        audio = audio / peak
    return audio.astype(np.float32), target_sr


def load_audio_stereo(path: str, target_sr: int = TARGET_SR) -> Tuple[np.ndarray, int]:
    """Hem .wav hem .ogg/.mp3 stem dosyalarını 44.1 kHz float32 stereo (-1..1) olarak yükler."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".ogg", ".mp3", ".flac"):
        import pygame

        if not pygame.mixer.get_init():
            try:
                pygame.mixer.pre_init(target_sr, -16, 2, 512)
                pygame.mixer.init()
            except pygame.error:
                prev_drv = os.environ.get("SDL_AUDIODRIVER")
                os.environ["SDL_AUDIODRIVER"] = "dummy"
                try:
                    pygame.mixer.pre_init(target_sr, -16, 2, 512)
                    pygame.mixer.init()
                finally:
                    if prev_drv is None:
                        os.environ.pop("SDL_AUDIODRIVER", None)
                    else:
                        os.environ["SDL_AUDIODRIVER"] = prev_drv
        with open(path, "rb") as f:
            snd = pygame.mixer.Sound(file=f)
        arr = pygame.sndarray.array(snd)
        init_freq, _, _ = pygame.mixer.get_init()
        if arr.dtype == np.int16:
            audio = arr.astype(np.float32) / 32768.0
        elif arr.dtype == np.int32:
            audio = arr.astype(np.float32) / 2147483648.0
        else:
            audio = arr.astype(np.float32)
        if audio.ndim == 1:
            audio = np.column_stack((audio, audio))
        elif audio.shape[1] > 2:
            audio = audio[:, :2]
        if init_freq != target_sr and len(audio) > 0:
            g = math.gcd(int(init_freq), int(target_sr))
            up, down = int(target_sr // g), int(init_freq // g)
            audio = np.column_stack(
                (
                    signal.resample_poly(audio[:, 0], up, down).astype(np.float32),
                    signal.resample_poly(audio[:, 1], up, down).astype(np.float32),
                )
            )
        return audio.astype(np.float32), target_sr
    return load_wav_stereo(path, target_sr=target_sr)


def save_wav_stereo(path: str, audio: np.ndarray, sr: int = TARGET_SR) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    wavfile.write(path, sr, pcm)


def save_stem_audio(stems_dir: str, stem_name: str, audio: np.ndarray, sr: int = TARGET_SR) -> str:
    """
    FFmpeg mevcutsa sıfır gecikmeli (sample-exact) stüdyo kalitesi .ogg (Vorbis q=5 ~160-192kbps)
    olarak kaydeder (~15x daha küçük boyut, GitHub ve standalone EXE dostu); yoksa .wav kaydeder.
    """
    os.makedirs(stems_dir, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        ogg_path = os.path.join(stems_dir, f"{stem_name}.ogg")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        try:
            save_wav_stereo(tmp_wav, audio, sr)
            subprocess.run(
                [ffmpeg_bin, "-y", "-i", tmp_wav, "-c:a", "libvorbis", "-q:a", "5", ogg_path],
                check=True,
                capture_output=True,
            )
            wav_old = os.path.join(stems_dir, f"{stem_name}.wav")
            if os.path.exists(wav_old):
                os.remove(wav_old)
            return ogg_path
        except Exception as e:
            print(f"[SongAnalyzer] OGG donusumu basarisiz ({e}), WAV kullaniliyor.")
        finally:
            if os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except Exception:
                    pass
    wav_path = os.path.join(stems_dir, f"{stem_name}.wav")
    save_wav_stereo(wav_path, audio, sr)
    return wav_path


def hpss_separate_channel(
    mono: np.ndarray,
    sr: int = TARGET_SR,
    nperseg: int = 2048,
    kernel_size: int = 17,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Saf DSP Harmonic-Percussive Source Separation (Fitzgerald 2010).
    STFT büyüklüğü üzerinde yatay (zaman) medyan filtresi harmonikleri,
    dikey (frekans) medyan filtresi vurmalı (percussive) bileşenleri ayırır.
    """
    noverlap = nperseg * 3 // 4
    _, _, Zxx = signal.stft(mono, fs=sr, nperseg=nperseg, noverlap=noverlap, window="hann")
    mag = np.abs(Zxx)

    # Yatay filtre -> harmonik (uzayan notalar), Dikey filtre -> vurmalı (ani darbeler)
    harm_mag = ndimage.median_filter(mag, size=(1, kernel_size))
    perc_mag = ndimage.median_filter(mag, size=(kernel_size, 1))

    # Yumuşak Wiener maskesi (p=2)
    eps = 1e-10
    h_pow = harm_mag ** 2
    p_pow = perc_mag ** 2
    denom = h_pow + p_pow + eps
    mask_h = h_pow / denom
    mask_p = p_pow / denom

    _, y_harm = signal.istft(Zxx * mask_h, fs=sr, nperseg=nperseg, noverlap=noverlap, window="hann")
    _, y_perc = signal.istft(Zxx * mask_p, fs=sr, nperseg=nperseg, noverlap=noverlap, window="hann")

    orig_len = len(mono)
    y_harm = y_harm[:orig_len].astype(np.float32)
    y_perc = y_perc[:orig_len].astype(np.float32)
    return y_harm, y_perc


def _band_filter_stereo(audio: np.ndarray, sr: int, low: Optional[float], high: Optional[float]) -> np.ndarray:
    nyq = sr * 0.5
    if low is not None and high is not None:
        sos = signal.butter(4, [max(10.0, low) / nyq, min(nyq * 0.98, high) / nyq], btype="bandpass", output="sos")
    elif low is not None:
        sos = signal.butter(4, max(10.0, low) / nyq, btype="highpass", output="sos")
    elif high is not None:
        sos = signal.butter(4, min(nyq * 0.98, high) / nyq, btype="lowpass", output="sos")
    else:
        return audio.copy()
    out = np.empty_like(audio)
    out[:, 0] = signal.sosfiltfilt(sos, audio[:, 0]).astype(np.float32)
    out[:, 1] = signal.sosfiltfilt(sos, audio[:, 1]).astype(np.float32)
    return out


def separate_stems_dsp(
    stereo: np.ndarray,
    sr: int = TARGET_SR,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, np.ndarray]:
    """
    Yapay zeka olmadan tek bir stereo WAV'ı 4 senkronize stem'e ayırır:
    drums, bass, melody, other.
    """
    if progress_cb:
        progress_cb("HPSS (Harmonik / Vurmali) ayrimi yapiliyor (Sol kanal)...", 0.15)
    h_l, p_l = hpss_separate_channel(stereo[:, 0], sr=sr)

    if progress_cb:
        progress_cb("HPSS (Harmonik / Vurmali) ayrimi yapiliyor (Sag kanal)...", 0.40)
    h_r, p_r = hpss_separate_channel(stereo[:, 1], sr=sr)

    drums = np.column_stack((p_l, p_r)).astype(np.float32)
    harmonic = np.column_stack((h_l, h_r)).astype(np.float32)

    if progress_cb:
        progress_cb("Frekans bantlari ayriliyor (Bass / Melodi / Ust Harmoniler)...", 0.65)
    bass = _band_filter_stereo(harmonic, sr, None, 190.0)
    melody = _band_filter_stereo(harmonic, sr, 190.0, 3800.0)
    other = _band_filter_stereo(harmonic, sr, 3800.0, None)

    return {
        "drums": drums,
        "bass": bass,
        "melody": melody,
        "other": other,
    }


def _compute_onset_envelope(
    mono: np.ndarray,
    sr: int = TARGET_SR,
    hop_length: int = 512,
    nperseg: int = 2048,
    fmin: float = 40.0,
    fmax: float = 12000.0,
) -> Tuple[np.ndarray, float]:
    """Spectral flux tabanlı onset (vuruş başlangıcı) zarfı ve frame başına saniye döndürür."""
    freqs, _, Zxx = signal.stft(mono, fs=sr, nperseg=nperseg, noverlap=nperseg - hop_length, window="hann")
    band = (freqs >= fmin) & (freqs <= fmax)
    mag = np.log1p(10.0 * np.abs(Zxx[band, :]))
    diff = np.diff(mag, axis=1, prepend=mag[:, :1])
    flux = np.maximum(0.0, diff).mean(axis=0)
    # Lokal ortalama çıkararak keskin tepe noktalarını öne çıkar
    local_mean = ndimage.uniform_filter1d(flux, size=15)
    env = np.maximum(0.0, flux - local_mean * 0.85)
    # 98. yüzdelik ile normalize et (tek bir ani yüksek darbenin tüm şarkıyı bastırmasını önler)
    nz = env[env > 1e-6]
    norm_ref = float(np.percentile(nz, 98)) if nz.size > 16 else (float(np.max(env)) if env.size > 0 else 1.0)
    if norm_ref > 1e-8:
        env = np.clip(env / norm_ref, 0.0, 1.2)
    frame_sec = hop_length / float(sr)
    return env.astype(np.float32), frame_sec


def estimate_bpm_and_offset(mono: np.ndarray, sr: int = TARGET_SR) -> Tuple[int, float]:
    """Onset zarfı otokorelasyonu ile BPM (85..155) ve ilk vuruş kaymasını tahmin eder."""
    env, frame_sec = _compute_onset_envelope(mono, sr=sr)
    if len(env) < 64:
        return 120, 0.0

    # Otokorelasyon
    env_z = env - np.mean(env)
    acf = signal.correlate(env_z, env_z, mode="full")[len(env_z) - 1 :]
    if acf[0] > 0:
        acf = acf / acf[0]

    min_lag = max(1, int(round((60.0 / 160.0) / frame_sec)))
    max_lag = min(len(acf) - 1, int(round((60.0 / 75.0) / frame_sec)))
    if max_lag <= min_lag:
        return 120, 0.0

    # 95-132 BPM aralığına hafif müzikal öncelik (yarım/çift tempo karmaşasını önler)
    lags = np.arange(min_lag, max_lag + 1)
    bpms = 60.0 / (lags * frame_sec)
    prior = np.exp(-0.5 * ((bpms - 116.0) / 28.0) ** 2)
    scores = acf[lags] * (0.65 + 0.35 * prior)
    best_lag = int(lags[int(np.argmax(scores))])
    est_bpm = float(60.0 / (best_lag * frame_sec))

    # Yarım/çift tempo normalizasyonu
    while est_bpm < 86.0:
        est_bpm *= 2.0
    while est_bpm > 154.0:
        est_bpm /= 2.0
    bpm = int(round(est_bpm))

    # Faz hizalama: 0..sec_per_beat arasında en yüksek onset toplamını veren offset'i bul
    sec_per_beat = 60.0 / float(bpm)
    step_frames = sec_per_beat / frame_sec
    best_offset_f = 0.0
    best_energy = -1.0
    num_phases = 24
    for p_i in range(num_phases):
        off_f = (p_i / float(num_phases)) * step_frames
        grid_idx = np.arange(off_f, len(env) - 1, step_frames).astype(np.int32)
        if len(grid_idx) == 0:
            continue
        e = float(np.sum(env[grid_idx]))
        if e > best_energy:
            best_energy = e
            best_offset_f = off_f

    return bpm, round(best_offset_f * frame_sec, 4)


def _estimate_dominant_midi(mono_seg: np.ndarray, sr: int = TARGET_SR) -> int:
    """Kısa ses penceresindeki baskın müzikal frekansı MIDI notasına çevirir."""
    if len(mono_seg) < 512:
        return 60
    win = mono_seg * np.hanning(len(mono_seg))
    spec = np.abs(np.fft.rfft(win))
    freqs = np.fft.rfftfreq(len(win), d=1.0 / sr)
    mask = (freqs >= 90.0) & (freqs <= 1150.0)
    if not np.any(mask):
        return 60
    sub_spec = spec[mask]
    sub_freqs = freqs[mask]
    dom_freq = float(sub_freqs[int(np.argmax(sub_spec))])
    if dom_freq < 50.0:
        return 60
    midi = int(round(69.0 + 12.0 * math.log2(dom_freq / 440.0)))
    return max(48, min(79, midi))


def _midi_to_label(midi: int) -> str:
    return NOTE_NAMES_TR[midi % 12]


def _classify_drum_pad(drum_mono: np.ndarray, start_s: int, sr: int = TARGET_SR) -> int:
    """
    Vuruş penceresindeki frekans enerjisine göre 4 ergonomik davul padinden birini seçer:
    0: HI-HAT (Sol), 1: SNARE (Sol-Orta), 2: TOM/GROOVE (Sağ-Orta), 3: CRASH (Sağ)
    """
    end_s = min(len(drum_mono), start_s + int(sr * 0.09))
    seg = drum_mono[max(0, start_s) : end_s]
    if len(seg) < 256:
        return 1
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)

    e_low = float(np.mean(spec[(freqs >= 35) & (freqs < 220)] ** 2)) if np.any((freqs >= 35) & (freqs < 220)) else 0.0
    e_tom = float(np.mean(spec[(freqs >= 160) & (freqs < 520)] ** 2)) if np.any((freqs >= 160) & (freqs < 520)) else 0.0
    e_snare = float(np.mean(spec[(freqs >= 450) & (freqs < 3200)] ** 2)) if np.any((freqs >= 450) & (freqs < 3200)) else 0.0
    e_high = float(np.mean(spec[(freqs >= 3200) & (freqs < 12000)] ** 2)) if np.any((freqs >= 3200) & (freqs < 12000)) else 0.0

    scores = [
        (1, e_snare * 2.20 + e_low * 0.35),  # SNARE / BACKBEAT
        (2, e_tom * 1.35 + e_low * 0.55),    # TOM / KICK GROOVE
        (0, e_high * 4.20),                  # HI-HAT
    ]
    pad_idx = max(scores, key=lambda x: x[1])[0]
    if pad_idx == 0 and (e_high * 4.20 > 0.07) and (e_snare > 0.012):
        pad_idx = 3
    return pad_idx


def _infer_recommended_instrument(stems: Dict[str, np.ndarray], title: str = "", subtitle: str = "") -> str:
    """Stem enerjisi ve başlık/tür ipuçlarına göre önerilen enstrümanı tahmin eder."""
    hint = f"{title} {subtitle}".lower()
    if any(k in hint for k in ("orkestra", "orchestra", "maestro", "symph", "choir", "epic")):
        return "MAESTRO"
    if any(k in hint for k in ("piano", "piyano", "synthesia")):
        return "PIYANO"
    if any(k in hint for k in ("guitar", "gitar", "rock", "metal", "riff")):
        return "GITAR + BATERI"
    if any(k in hint for k in ("drum", "bateri", "davul", "perc")):
        return "BATERI"
    if any(k in hint for k in ("techno", "synth", "cyber", "edm", "electro", "dj", "house")):
        return "SYNTH"
    if any(k in hint for k in ("violin", "keman")):
        return "KEMAN"
    if any(k in hint for k in ("cello", "çello")):
        return "CELLO"
    if any(k in hint for k in ("handpan", "marimba", "ambient")):
        return "HANDPAN"

    # Başlıkta ipucu yoksa stem adına göre seç
    for stem_k, inst_name in (("guitar", "GITAR"), ("piano", "PIYANO"), ("strings", "MAESTRO"), ("synth", "SYNTH")):
        if stem_k in stems and float(np.sqrt(np.mean(stems[stem_k] ** 2))) > 0.02:
            return inst_name
    return "HEPSI"


def build_chart_from_stems(
    stems: Dict[str, np.ndarray],
    full_mix: np.ndarray,
    title: str,
    subtitle: str = "Suno AI / Custom",
    manual_bpm: Optional[int] = None,
    difficulty: str = "orta",
    recommended_instrument: str = "OTO",
    sr: int = TARGET_SR,
) -> Dict:
    """
    Stem'lerden BPM, beat grid ve Guitar Hero / Bateri / Piyano / Maestro uyumlu
    oynanabilir chart sözlüğü üretir.
    """
    mix_mono = np.mean(full_mix, axis=1)
    drums_mono = np.mean(stems["drums"], axis=1) if "drums" in stems else mix_mono

    # Melodi kaynağı önceliği: hedef enstrümana göre en doğru stem'i seç
    rec_pre = (
        _infer_recommended_instrument(stems, title, subtitle)
        if (not recommended_instrument or recommended_instrument.upper() == "OTO")
        else recommended_instrument.upper()
    )
    if "PIYANO" in rec_pre:
        mel_order = ("piano", "melody", "synth", "guitar", "strings")
    elif "SYNTH" in rec_pre:
        mel_order = ("synth", "piano", "melody", "guitar", "strings")
    elif "MAESTRO" in rec_pre:
        mel_order = ("strings", "piano", "melody", "synth", "guitar")
    else:
        mel_order = ("guitar", "piano", "melody", "synth", "strings")

    melody_key = next((k for k in mel_order if k in stems), None)
    melody_mono = np.mean(stems[melody_key], axis=1) if melody_key else mix_mono

    auto_bpm, beat_offset = estimate_bpm_and_offset(drums_mono if "drums" in stems else mix_mono, sr=sr)
    bpm = int(manual_bpm) if (manual_bpm is not None and 60 <= manual_bpm <= 200) else auto_bpm

    duration_sec = len(mix_mono) / float(sr)
    sec_per_beat = 60.0 / float(bpm)
    total_beats = max(8, int(math.ceil((duration_sec - beat_offset) / sec_per_beat)))

    mel_env, mel_fsec = _compute_onset_envelope(melody_mono, sr=sr, fmin=110.0, fmax=4200.0)
    drm_env, drm_fsec = _compute_onset_envelope(drums_mono, sr=sr, fmin=40.0, fmax=10000.0)
    win_samples = max(1, int(sr * sec_per_beat * 0.5))

    # 3 Zorluk Seviyesi:
    # - kolay (Çocuk Modu): 6 beat (~3.2 sn) geniş nefes aralığı, sakin komşu şerit akışı
    # - orta (Standart):    3 beat (~1.6 sn) doğal ritim akışı
    # - zor (Usta / Hızlı): 0.5 beat yarım vuruş ızgarası, 1.0 beat (~0.5 sn) hızlı Guitar Hero komboları
    tier_specs = {
        "kolay": (2.0, 62.0, 6.0, 1),
        "orta":  (1.0, 55.0, 3.0, 1),
        "zor":   (0.5, 32.0, 1.0, 2),
    }

    def _generate_tier_events(grid_step: float, keep_pct: float, min_gap: float, max_lane_jump: int) -> List[Dict]:
        candidates: List[Tuple[float, float, float, float]] = []
        num_steps = int(total_beats / grid_step)
        for step_i in range(num_steps):
            beat_pos = step_i * grid_step
            t_sec = beat_offset + beat_pos * sec_per_beat
            if t_sec < 2.2 or t_sec > duration_sec - 1.5:
                continue

            m_idx = int(round(t_sec / mel_fsec))
            d_idx = int(round(t_sec / drm_fsec))
            m_slice = mel_env[max(0, m_idx - 3) : min(len(mel_env), m_idx + 4)]
            d_slice = drm_env[max(0, d_idx - 3) : min(len(drm_env), d_idx + 4)]
            m_val = float(np.max(m_slice)) if m_slice.size else 0.0
            d_val = float(np.max(d_slice)) if d_slice.size else 0.0

            is_bar = abs(beat_pos % 4.0) < 0.08
            is_half = abs(beat_pos % 2.0) < 0.08
            comb = max(m_val, d_val * 0.92) + (0.10 if is_bar else (0.04 if is_half else 0.0))
            candidates.append((beat_pos, t_sec, comb, m_val))

        nz_combs = [c[2] for c in candidates if c[2] > 0.02]
        thresh = float(np.percentile(nz_combs, keep_pct)) if len(nz_combs) >= 12 else 0.12
        thresh = max(0.04, min(0.35, thresh))

        raw_slots: List[Tuple[float, float, float, int, int, float]] = []
        for beat_pos, t_sec, comb, m_val in candidates:
            if comb < thresh:
                continue
            s_idx = int(t_sec * sr)
            seg_mel = melody_mono[s_idx : min(len(melody_mono), s_idx + int(sr * 0.20))]
            midi = _estimate_dominant_midi(seg_mel, sr=sr)
            pad_idx = _classify_drum_pad(drums_mono, s_idx, sr=sr)
            rms_seg = mix_mono[s_idx : min(len(mix_mono), s_idx + win_samples)]
            rms = float(np.sqrt(np.mean(rms_seg ** 2))) if rms_seg.size else 0.2
            raw_slots.append((beat_pos, comb, rms, midi, pad_idx, m_val))

        filtered: List[Tuple[float, float, float, int, int, float]] = []
        for item in raw_slots:
            if not filtered or (item[0] - filtered[-1][0]) >= min_gap:
                filtered.append(item)
            elif item[1] > filtered[-1][1]:
                filtered[-1] = item

        if len(filtered) < 6:
            step_fb = max(2, int(round(min_gap)))
            for b in range(4, min(total_beats - 2, 128), step_fb):
                t_sec = beat_offset + b * sec_per_beat
                s_idx = int(t_sec * sr)
                midi = _estimate_dominant_midi(melody_mono[s_idx : min(len(melody_mono), s_idx + int(sr * 0.20))], sr=sr)
                filtered.append((float(b), 0.5, 0.5, midi, 1 if (b // step_fb) % 2 == 0 else 2, 0.5))

        midis = [x[3] for x in filtered]
        m_min = min(midis) if midis else 55
        m_max = max(midis) if midis else 72
        m_span = max(4, m_max - m_min)

        rms_vals = [x[2] for x in filtered]
        rms_max = max(rms_vals) if rms_vals else 1.0
        if rms_max < 1e-5:
            rms_max = 1.0

        tier_events: List[Dict] = []
        prev_lane: Optional[int] = None
        prev_beat: float = -99.0
        for idx, (beat_pos, comb, rms, midi, pad_idx, m_val) in enumerate(filtered):
            raw_lane = int(round(((midi - m_min) / float(m_span)) * 3.0))
            lane = max(0, min(3, raw_lane))
            if prev_lane is not None and (beat_pos - prev_beat) < 6.0:
                if lane > prev_lane + max_lane_jump:
                    lane = prev_lane + max_lane_jump
                elif lane < prev_lane - max_lane_jump:
                    lane = prev_lane - max_lane_jump
            prev_lane = lane
            prev_beat = beat_pos

            dyn = float(np.clip(0.25 + 0.75 * (rms / rms_max), 0.25, 1.0))
            next_gap = (filtered[idx + 1][0] - beat_pos) if idx + 1 < len(filtered) else 2.0
            dur_beats = round(min(2.4, next_gap - 0.9), 2) if (next_gap >= 2.8 and m_val > 0.22) else 0.0
            is_acc = (abs(beat_pos % 4.0) < 0.08) or (comb > 0.65)
            bow_dir = 1 if (idx % 2 == 0) else -1

            tier_events.append(
                {
                    "beat": round(beat_pos, 3),
                    "midi": int(midi),
                    "label": "",
                    "lane_hint": int(lane),
                    "drum_pad_idx": int(max(0, min(3, pad_idx))),
                    "duration_beats": float(dur_beats),
                    "chord_midis": None,
                    "bow_dir": int(bow_dir),
                    "target_dynamic": round(dyn, 2),
                    "is_accent": bool(is_acc),
                }
            )
        return tier_events

    charts_by_difficulty = {
        t_key: _generate_tier_events(*t_args)
        for t_key, t_args in tier_specs.items()
    }
    default_key = difficulty.lower() if difficulty.lower() in charts_by_difficulty else "orta"
    events = charts_by_difficulty[default_key]

    rec_inst = (
        _infer_recommended_instrument(stems, title, subtitle)
        if (not recommended_instrument or recommended_instrument.upper() == "OTO")
        else recommended_instrument.upper()
    )

    return {
        "title": title,
        "subtitle": subtitle,
        "recommended_instrument": rec_inst,
        "bpm": int(bpm),
        "beat_offset_sec": float(beat_offset),
        "duration_sec": round(duration_sec, 3),
        "total_beats": int(total_beats),
        "scale_index": 0,
        "difficulty": default_key,
        "stems": sorted(list(stems.keys())),
        "events": events,
        "charts_by_difficulty": charts_by_difficulty,
    }


def _classify_stem_filename(filename: str) -> str:
    low = os.path.splitext(os.path.basename(filename))[0].lower()
    for cat, kws in STEM_KEYWORDS.items():
        if any(kw in low for kw in kws):
            return cat
    return "other"


def process_single_wav(
    wav_path: str,
    output_songs_root: str,
    title: Optional[str] = None,
    subtitle: str = "DSP Stem Ayrismi",
    manual_bpm: Optional[int] = None,
    difficulty: str = "orta",
    recommended_instrument: str = "OTO",
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Dict:
    """Tek bir WAV dosyasını AI olmadan stem'lere ayırıp AirBeat şarkı paketine dönüştürür."""
    song_title = title.strip() if (title and title.strip()) else os.path.splitext(os.path.basename(wav_path))[0]
    slug = slugify(song_title)
    out_dir = os.path.join(output_songs_root, slug)
    stems_dir = os.path.join(out_dir, "stems")
    os.makedirs(stems_dir, exist_ok=True)

    if progress_cb:
        progress_cb("WAV dosyasi yukleniyor (44.1 kHz stereo)...", 0.05)
    stereo, sr = load_wav_stereo(wav_path, TARGET_SR)

    stems = separate_stems_dsp(stereo, sr=sr, progress_cb=progress_cb)

    if progress_cb:
        progress_cb("Stem dosyalari optimize edilerek kaydediliyor...", 0.78)
    for name, arr in stems.items():
        save_stem_audio(stems_dir, name, arr, sr)

    if progress_cb:
        progress_cb("BPM ve enstruman nota haritasi (chart.json) analiz ediliyor...", 0.90)
    chart = build_chart_from_stems(
        stems=stems,
        full_mix=stereo,
        title=song_title,
        subtitle=subtitle,
        manual_bpm=manual_bpm,
        difficulty=difficulty,
        recommended_instrument=recommended_instrument,
        sr=sr,
    )
    chart_path = os.path.join(out_dir, "chart.json")
    with open(chart_path, "w", encoding="utf-8") as f:
        json.dump(chart, f, ensure_ascii=False, indent=2)

    if progress_cb:
        progress_cb(f"Tamamlandi! {chart['bpm']} BPM | {len(chart['events'])} nota", 1.0)
    return {"out_dir": out_dir, "chart_path": chart_path, "chart": chart}


def process_stems_folder(
    stems_folder: str,
    output_songs_root: str,
    title: Optional[str] = None,
    subtitle: str = "Suno AI Stems",
    manual_bpm: Optional[int] = None,
    difficulty: str = "orta",
    recommended_instrument: str = "OTO",
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Dict:
    """Suno AI'dan indirilen hazır WAV stem klasörünü içe aktarır ve chart.json üretir."""
    wav_files = [
        os.path.join(stems_folder, f)
        for f in sorted(os.listdir(stems_folder))
        if f.lower().endswith(".wav")
    ]
    if not wav_files:
        raise ValueError("Secilen klasorde hic .wav dosyasi bulunamadi!")

    song_title = title.strip() if (title and title.strip()) else os.path.basename(os.path.normpath(stems_folder))
    slug = slugify(song_title)
    out_dir = os.path.join(output_songs_root, slug)
    stems_dir = os.path.join(out_dir, "stems")
    os.makedirs(stems_dir, exist_ok=True)

    loaded: Dict[str, np.ndarray] = {}
    max_len = 0

    for i, wf in enumerate(wav_files):
        if progress_cb:
            progress_cb(f"Stem yukleniyor: {os.path.basename(wf)}", 0.1 + 0.5 * (i / max(1, len(wav_files))))
        arr, _ = load_wav_stereo(wf, TARGET_SR)
        max_len = max(max_len, len(arr))
        cat = _classify_stem_filename(wf)
        if cat in loaded:
            # Aynı kategoride birden fazla stem varsa (ör. rhythm guitar + lead guitar) birleştir
            cur = loaded[cat]
            m_l = max(len(cur), len(arr))
            buf = np.zeros((m_l, 2), dtype=np.float32)
            buf[: len(cur)] += cur
            buf[: len(arr)] += arr
            loaded[cat] = buf
        else:
            loaded[cat] = arr

    # Tüm stem'leri aynı uzunluğa eşitle ve full_mix oluştur
    full_mix = np.zeros((max_len, 2), dtype=np.float32)
    for cat, arr in list(loaded.items()):
        if len(arr) < max_len:
            padded = np.zeros((max_len, 2), dtype=np.float32)
            padded[: len(arr)] = arr
            loaded[cat] = padded
        full_mix += loaded[cat]

    peak = float(np.max(np.abs(full_mix)))
    if peak > 0.98:
        scale = 0.95 / peak
        full_mix *= scale
        for cat in loaded:
            loaded[cat] *= scale

    if progress_cb:
        progress_cb("Stem dosyalari optimize edilerek kaydediliyor...", 0.72)
    for cat, arr in loaded.items():
        save_stem_audio(stems_dir, cat, arr, TARGET_SR)

    if progress_cb:
        progress_cb("BPM ve enstruman nota haritasi analiz ediliyor...", 0.88)
    chart = build_chart_from_stems(
        stems=loaded,
        full_mix=full_mix,
        title=song_title,
        subtitle=subtitle,
        manual_bpm=manual_bpm,
        difficulty=difficulty,
        recommended_instrument=recommended_instrument,
        sr=TARGET_SR,
    )
    chart_path = os.path.join(out_dir, "chart.json")
    with open(chart_path, "w", encoding="utf-8") as f:
        json.dump(chart, f, ensure_ascii=False, indent=2)

    if progress_cb:
        progress_cb(f"Tamamlandi! {len(loaded)} stem | {chart['bpm']} BPM | {len(chart['events'])} nota", 1.0)
    return {"out_dir": out_dir, "chart_path": chart_path, "chart": chart}
