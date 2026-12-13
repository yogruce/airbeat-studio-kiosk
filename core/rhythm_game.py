"""
AirBeat Studio — Pro Rhythm, Difficulty & Stem Performance Engine
-----------------------------------------------------------------
- 3 Zorluk Seviyesi:
  * "kolay" (Çocuk / Kolay): Seyrek hedefler (~3.3 sn), yavaş süzülme, tam şerit toleransı, yumuşak stem koruma.
  * "orta"  (Standart):      Doğal ritim akışı (~2.0 sn), dengeli okuma hızı, komşu şerit toleransı.
  * "zor"   (Usta / Hızlı):  Yoğun Guitar Hero komboları (~0.55 sn), hızlı akış, birebir şerit isabeti, 1.5x puan.
- Hem Yatay (1280x720) hem Dikey Kiosk (720x1280) ekranlarla tam uyumlu HUD.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple
import pygame

from core.paths import get_resource_path
from ui.pro_ui import Palette


DIFFICULTY_PROFILES: Dict[str, Dict] = {
    "kolay": {
        "label": "Çocuk / Kolay",
        "lookahead": 8.8,
        "perfect_sec": 0.30,
        "good_sec": 0.60,
        "miss_sec": 0.62,
        "lane_tol": 3,
        "duck_floor": 0.48,
        "score_mult": 0.8,
        "color": Palette.EMERALD,
    },
    "orta": {
        "label": "Standart",
        "lookahead": 7.0,
        "perfect_sec": 0.23,
        "good_sec": 0.45,
        "miss_sec": 0.46,
        "lane_tol": 1,
        "duck_floor": 0.10,
        "score_mult": 1.0,
        "color": Palette.SKY,
    },
    "zor": {
        "label": "Usta / Hızlı",
        "lookahead": 4.5,
        "perfect_sec": 0.15,
        "good_sec": 0.30,
        "miss_sec": 0.32,
        "lane_tol": 0,
        "duck_floor": 0.04,
        "score_mult": 1.5,
        "color": Palette.CORAL,
    },
}


@dataclass
class ChartEvent:
    beat: float
    midi: int
    label: str
    lane_hint: int
    drum_pad_idx: int
    duration_beats: float = 0.0
    chord_midis: Optional[List[int]] = None
    bow_dir: int = 1
    target_dynamic: float = 0.6
    is_accent: bool = False


@dataclass
class ActiveNoteState:
    uid: int
    event: ChartEvent
    cycle_idx: int
    abs_beat: float
    status: str = "pending"
    hold_progress: float = 0.0


@dataclass
class SongChart:
    title: str
    subtitle: str
    bpm: int
    total_beats: int
    scale_index: int
    events: List[ChartEvent]
    song_dir: Optional[str] = None
    beat_offset_sec: float = 0.0
    duration_sec: float = 90.0
    is_stem_song: bool = False
    recommended_instrument: str = "HEPSI"
    charts_by_difficulty: Dict[str, List[ChartEvent]] = field(default_factory=dict)

    def get_events(self, difficulty: str) -> List[ChartEvent]:
        d = difficulty.lower()
        if d in self.charts_by_difficulty and self.charts_by_difficulty[d]:
            return self.charts_by_difficulty[d]
        return self.events


def _parse_event_list(raw_list: List[Dict]) -> List[ChartEvent]:
    evs: List[ChartEvent] = []
    for ev in raw_list:
        evs.append(
            ChartEvent(
                beat=float(ev.get("beat", 0.0)),
                midi=int(ev.get("midi", 60)),
                label="",
                lane_hint=max(0, min(3, int(ev.get("lane_hint", 0)))),
                drum_pad_idx=max(0, min(3, int(ev.get("drum_pad_idx", 1)))),
                duration_beats=float(ev.get("duration_beats", 0.0)),
                chord_midis=None,
                bow_dir=int(ev.get("bow_dir", 1)),
                target_dynamic=float(ev.get("target_dynamic", 0.6)),
                is_accent=bool(ev.get("is_accent", False)),
            )
        )
    return evs


def _load_all_songs() -> List[SongChart]:
    custom_songs: List[SongChart] = []
    songs_root = get_resource_path(os.path.join("assets", "songs"))
    if os.path.isdir(songs_root):
        for entry in sorted(os.listdir(songs_root)):
            sdir = os.path.join(songs_root, entry)
            cpath = os.path.join(sdir, "chart.json")
            if not os.path.isfile(cpath):
                continue
            try:
                with open(cpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                evs = _parse_event_list(data.get("events", []))
                by_diff: Dict[str, List[ChartEvent]] = {}
                raw_tiers = data.get("charts_by_difficulty", {})
                if isinstance(raw_tiers, dict):
                    for k, rlist in raw_tiers.items():
                        parsed = _parse_event_list(rlist)
                        if parsed:
                            by_diff[k.lower()] = parsed
                if not evs and "orta" in by_diff:
                    evs = by_diff["orta"]

                if evs:
                    has_stems = os.path.isdir(os.path.join(sdir, "stems"))
                    custom_songs.append(
                        SongChart(
                            title=str(data.get("title", entry)),
                            subtitle=str(data.get("subtitle", "Suno Studio")),
                            bpm=max(60, min(200, int(data.get("bpm", 120)))),
                            total_beats=max(8, int(data.get("total_beats", 64))),
                            scale_index=0,
                            events=evs,
                            song_dir=sdir,
                            beat_offset_sec=float(data.get("beat_offset_sec", 0.0)),
                            duration_sec=float(data.get("duration_sec", 90.0)),
                            is_stem_song=has_stems,
                            recommended_instrument=str(data.get("recommended_instrument", "HEPSI")).upper(),
                            charts_by_difficulty=by_diff,
                        )
                    )
            except Exception as e:
                print(f"[RhythmGame] Sarki yuklenemedi ({entry}): {e}")

    if custom_songs:
        return custom_songs

    fallback_evs = [
        ChartEvent(beat=float(b), midi=60, label="", lane_hint=(b // 4) % 4, drum_pad_idx=(b // 4) % 4, duration_beats=1.5)
        for b in range(4, 64, 4)
    ]
    return [SongChart("Demo Groove", "Studio", 112, 64, 0, fallback_evs)]


class RhythmGameEngine:
    LANE_COLORS: List[Tuple[int, int, int]] = Palette.LANES
    DIFFICULTY_ORDER: List[str] = ["kolay", "orta", "zor"]

    STATE_LOBBY = "LOBBY"
    STATE_COUNTDOWN = "COUNTDOWN"
    STATE_PLAYING = "PLAYING"

    def __init__(self, initial_difficulty: str = "orta") -> None:
        self.songs: List[SongChart] = _load_all_songs()
        self.song_idx: int = 0
        self.difficulty: str = initial_difficulty if initial_difficulty in DIFFICULTY_PROFILES else "orta"
        self.state: str = self.STATE_LOBBY
        self.countdown_sec: float = 0.0
        self.countdown_total: float = 2.4

        self.start_time: float = time.perf_counter()
        self.active_notes: Dict[int, ActiveNoteState] = {}
        self._next_uid: int = 1

        self.score: int = 0
        self.combo: int = 0
        self.max_combo: int = 0
        self.perfect_count: int = 0
        self.good_count: int = 0
        self.miss_count: int = 0
        self.last_result: Optional[Dict] = None

        self.fever_meter: float = 0.0
        self.fever_active: bool = False
        self.fever_timer: float = 0.0

        self.judgement_text: str = ""
        self.judgement_color: Tuple[int, int, int] = Palette.EMERALD
        self.judgement_timer: float = 0.0

        self.stop_button_rect: pygame.Rect = pygame.Rect(0, 0, 0, 0)
        self._audio_ref = None

    @property
    def profile(self) -> Dict:
        return DIFFICULTY_PROFILES[self.difficulty]

    @property
    def recommended_lookahead(self) -> float:
        return float(self.profile["lookahead"])

    @property
    def active_events(self) -> List[ChartEvent]:
        return self.current_song.get_events(self.difficulty)

    def set_difficulty(self, diff_key: str) -> str:
        d = diff_key.lower()
        if d in DIFFICULTY_PROFILES:
            self.difficulty = d
            self._apply_difficulty_to_stem_player()
        return self.difficulty

    def cycle_difficulty(self) -> str:
        idx = (self.DIFFICULTY_ORDER.index(self.difficulty) + 1) % len(self.DIFFICULTY_ORDER)
        return self.set_difficulty(self.DIFFICULTY_ORDER[idx])

    def _apply_difficulty_to_stem_player(self) -> None:
        if self._audio_ref is not None and hasattr(self._audio_ref, "stem_player"):
            self._audio_ref.stem_player.lead_duck_floor = float(self.profile["duck_floor"])

    @property
    def enabled(self) -> bool:
        return self.state in (self.STATE_COUNTDOWN, self.STATE_PLAYING)

    @property
    def is_playing(self) -> bool:
        return self.state == self.STATE_PLAYING

    @property
    def is_lobby(self) -> bool:
        return self.state == self.STATE_LOBBY

    @property
    def current_song(self) -> SongChart:
        return self.songs[self.song_idx]

    @property
    def bpm(self) -> int:
        return self.current_song.bpm

    @property
    def multiplier(self) -> int:
        base = 1 + min(3, self.combo // 5)
        return base * 2 if self.fever_active else base

    def bind_audio(self, audio) -> None:
        self._audio_ref = audio
        self._apply_difficulty_to_stem_player()
        self._preload_current_song()

    def _preload_current_song(self) -> None:
        if self._audio_ref is None or not hasattr(self._audio_ref, "stem_player"):
            return
        sp = self._audio_ref.stem_player
        sp.stop_performance()
        self._apply_difficulty_to_stem_player()
        song = self.current_song
        if song.is_stem_song and song.song_dir:
            if sp.song_dir != song.song_dir:
                sp.load_song_dir(song.song_dir, auto_play=False)
                self._apply_difficulty_to_stem_player()

    def start_countdown(self) -> None:
        self._preload_current_song()
        self._reset_stats()
        self.state = self.STATE_COUNTDOWN
        self.countdown_sec = self.countdown_total

    def stop_to_lobby(self, save_result: bool = False) -> None:
        if save_result and (self.perfect_count + self.good_count + self.miss_count) > 0:
            total = max(1, self.perfect_count + self.good_count + self.miss_count)
            acc = int(round(100.0 * (self.perfect_count + self.good_count) / total))
            self.last_result = {
                "song": self.current_song.title,
                "score": self.score,
                "max_combo": self.max_combo,
                "accuracy": acc,
                "difficulty": self.profile["label"],
            }
        self.state = self.STATE_LOBBY
        self.active_notes.clear()
        self.judgement_text = ""
        self.judgement_timer = 0.0
        if self._audio_ref is not None and hasattr(self._audio_ref, "stem_player"):
            self._audio_ref.stem_player.stop_performance()

    def _reset_stats(self) -> None:
        self.active_notes.clear()
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.perfect_count = 0
        self.good_count = 0
        self.miss_count = 0
        self.fever_meter = 0.0
        self.fever_active = False
        self.fever_timer = 0.0
        self.judgement_text = ""
        self.judgement_timer = 0.0

    @staticmethod
    def _song_matches_instrument(song: SongChart, inst_name: str) -> bool:
        target = inst_name.upper().strip()
        tags = [t.strip() for t in song.recommended_instrument.upper().replace(",", "+").split("+") if t.strip()]
        return target in tags or "HEPSI" in tags

    def get_matching_song_indices(self, inst_name: str) -> List[int]:
        idxs = [i for i, s in enumerate(self.songs) if self._song_matches_instrument(s, inst_name)]
        return idxs if idxs else list(range(len(self.songs)))

    def select_song_index(self, idx: int) -> SongChart:
        self.stop_to_lobby(save_result=False)
        self.song_idx = idx % len(self.songs)
        self._preload_current_song()
        return self.current_song

    def next_song(self, inst_filter: Optional[str] = None) -> SongChart:
        self.stop_to_lobby(save_result=False)
        if inst_filter:
            matching = self.get_matching_song_indices(inst_filter)
            if self.song_idx in matching:
                pos = (matching.index(self.song_idx) + 1) % len(matching)
                self.song_idx = matching[pos]
            else:
                self.song_idx = matching[0]
        else:
            self.song_idx = (self.song_idx + 1) % len(self.songs)
        self._preload_current_song()
        return self.current_song

    def select_best_song_for_instrument(self, inst_name: str) -> Optional[SongChart]:
        self.stop_to_lobby(save_result=False)
        matching = self.get_matching_song_indices(inst_name)
        if matching and self.song_idx not in matching:
            self.song_idx = matching[0]
        self._preload_current_song()
        return self.current_song

    def get_current_beat(self) -> float:
        song = self.current_song
        if self.state == self.STATE_COUNTDOWN:
            return -(self.countdown_sec * (song.bpm / 60.0))
        if self.state != self.STATE_PLAYING:
            return 0.0
        if (
            song.is_stem_song
            and self._audio_ref is not None
            and hasattr(self._audio_ref, "stem_player")
            and self._audio_ref.stem_player.is_loaded
        ):
            pos_sec = max(0.0, self._audio_ref.stem_player.get_position_sec() - song.beat_offset_sec)
            return pos_sec * (song.bpm / 60.0)
        elapsed = max(0.0, time.perf_counter() - self.start_time)
        return elapsed * (song.bpm / 60.0)

    def get_progress_info(self) -> Tuple[float, float, float]:
        song = self.current_song
        tot = max(1.0, song.duration_sec)
        if self.state != self.STATE_PLAYING:
            return 0.0, tot, 0.0
        if self._audio_ref is not None and hasattr(self._audio_ref, "stem_player") and self._audio_ref.stem_player.is_loaded:
            pos = self._audio_ref.stem_player.get_position_sec()
            tot = max(1.0, self._audio_ref.stem_player.duration_sec)
        else:
            pos = max(0.0, time.perf_counter() - self.start_time)
        return pos, tot, min(1.0, max(0.0, pos / tot))

    def update(self, dt: float, audio=None) -> None:
        if self.state == self.STATE_LOBBY:
            return

        if self.judgement_timer > 0.0:
            self.judgement_timer = max(0.0, self.judgement_timer - dt)

        if self.state == self.STATE_COUNTDOWN:
            self.countdown_sec -= dt
            self._populate_upcoming_notes()
            if self.countdown_sec <= 0.0:
                self.countdown_sec = 0.0
                self.state = self.STATE_PLAYING
                self.start_time = time.perf_counter()
                if self._audio_ref is not None and hasattr(self._audio_ref, "stem_player"):
                    self._audio_ref.stem_player.start_performance()
            return

        if (
            self._audio_ref is not None
            and hasattr(self._audio_ref, "stem_player")
            and self._audio_ref.stem_player.finished_once
        ):
            self.stop_to_lobby(save_result=True)
            return

        if self.fever_active:
            self.fever_timer -= dt
            self.fever_meter = max(0.0, self.fever_timer / 8.0)
            if self.fever_timer <= 0.0:
                self.fever_active = False
                self.fever_meter = 0.0

        self._populate_upcoming_notes()

        cur_beat = self.get_current_beat()
        song = self.current_song
        sec_per_beat = 60.0 / song.bpm
        miss_beat_thresh = float(self.profile["miss_sec"]) / sec_per_beat
        to_delete = []
        for idx, st in self.active_notes.items():
            diff = cur_beat - st.abs_beat
            if st.status == "pending" and diff > miss_beat_thresh:
                st.status = "missed"
                self.combo = 0
                self.miss_count += 1
                if self.difficulty != "kolay":
                    self._set_judgement("KAÇTI", Palette.CORAL)
                if self._audio_ref is not None and hasattr(self._audio_ref, "stem_player"):
                    self._audio_ref.stem_player.notify_miss()
            if diff > (st.event.duration_beats + 2.5):
                to_delete.append(idx)

        for idx in to_delete:
            del self.active_notes[idx]

    def _populate_upcoming_notes(self) -> None:
        cur_beat = self.get_current_beat()
        evs = self.active_events
        look = self.recommended_lookahead + 3.0
        for idx, ev in enumerate(evs):
            if (cur_beat - 1.5) <= ev.beat <= (cur_beat + look):
                if idx not in self.active_notes:
                    self.active_notes[idx] = ActiveNoteState(
                        uid=self._next_uid,
                        event=ev,
                        cycle_idx=0,
                        abs_beat=ev.beat,
                    )
                    self._next_uid += 1

    @staticmethod
    def map_lane(event: ChartEvent, num_lanes: int, use_drum_pad: bool = False) -> int:
        if use_drum_pad:
            return max(0, min(num_lanes - 1, event.drum_pad_idx))
        if num_lanes <= 1:
            return 0
        if num_lanes == 4:
            return max(0, min(3, event.lane_hint))
        return max(0, min(num_lanes - 1, int(round(event.lane_hint * (num_lanes - 1) / 3.0))))

    def get_visible_notes(
        self,
        num_lanes: int,
        lookahead_beats: Optional[float] = None,
        past_beats: float = 0.45,
        use_drum_pad: bool = False,
    ) -> List[Tuple[ActiveNoteState, float, int]]:
        if not self.enabled:
            return []
        look = self.recommended_lookahead if lookahead_beats is None else lookahead_beats
        cur_beat = self.get_current_beat()
        visible: List[Tuple[ActiveNoteState, float, int]] = []
        for st in self.active_notes.values():
            beats_left = st.abs_beat - cur_beat
            if (-past_beats - st.event.duration_beats) <= beats_left <= look:
                lane = self.map_lane(st.event, num_lanes, use_drum_pad=use_drum_pad)
                visible.append((st, beats_left, lane))
        visible.sort(key=lambda item: item[0].abs_beat)
        return visible

    def evaluate_hit(
        self,
        lane: int,
        num_lanes: int,
        require_lane_match: bool = True,
        max_lane_distance: Optional[int] = None,
        use_drum_pad: bool = False,
    ) -> Tuple[bool, str, Optional[ActiveNoteState]]:
        if self.state != self.STATE_PLAYING:
            return False, "", None

        prof = self.profile
        eff_lane_tol = int(prof["lane_tol"]) if max_lane_distance is None else max(int(prof["lane_tol"]), max_lane_distance) if self.difficulty == "kolay" else int(prof["lane_tol"])
        cur_beat = self.get_current_beat()
        sec_per_beat = 60.0 / self.current_song.bpm
        perfect_sec = float(prof["perfect_sec"])
        good_sec = float(prof["good_sec"])

        best_note: Optional[ActiveNoteState] = None
        best_score = 999.0

        for st in self.active_notes.values():
            if st.status != "pending":
                continue
            note_lane = self.map_lane(st.event, num_lanes, use_drum_pad=use_drum_pad)
            lane_dist = abs(note_lane - lane)
            if require_lane_match and lane_dist > eff_lane_tol:
                continue
            dt_sec = abs(st.abs_beat - cur_beat) * sec_per_beat
            if dt_sec <= good_sec:
                cand_score = dt_sec + lane_dist * 0.06
                if cand_score < best_score:
                    best_score = cand_score
                    best_note = st

        if best_note is None:
            if self._audio_ref is not None and hasattr(self._audio_ref, "stem_player"):
                self._audio_ref.stem_player.notify_recovery()
            return False, "", None

        dt_hit = abs(best_note.abs_beat - cur_beat) * sec_per_beat
        is_perfect = dt_hit <= perfect_sec

        if best_note.event.duration_beats >= 0.8:
            best_note.status = "holding"
        else:
            best_note.status = "hit"

        self.combo += 1
        self.max_combo = max(self.max_combo, self.combo)
        if not self.fever_active:
            self.fever_meter = min(1.0, self.fever_meter + (0.12 if is_perfect else 0.07))
            if self.fever_meter >= 1.0:
                self.fever_active = True
                self.fever_timer = 8.0

        sc_mult = float(prof["score_mult"])
        if is_perfect:
            self.perfect_count += 1
            self.score += int(300 * self.multiplier * sc_mult)
            judg = "MÜKEMMEL"
            jcol = Palette.EMERALD
        else:
            self.good_count += 1
            self.score += int(150 * self.multiplier * sc_mult)
            judg = "HARİKA"
            jcol = Palette.GOLD

        self._set_judgement(judg, jcol)
        if self._audio_ref is not None and hasattr(self._audio_ref, "stem_player"):
            self._audio_ref.stem_player.notify_hit()
        return True, judg, best_note

    def update_sustain_holds(
        self,
        active_lane: Optional[int],
        num_lanes: int,
        is_sustaining: bool,
        dt: float,
    ) -> Optional[ActiveNoteState]:
        if self.state != self.STATE_PLAYING:
            return None
        cur_beat = self.get_current_beat()
        holding_note: Optional[ActiveNoteState] = None

        for st in self.active_notes.values():
            if st.status != "holding":
                continue
            end_beat = st.abs_beat + st.event.duration_beats
            if cur_beat > end_beat + 0.15:
                st.status = "hit"
                continue
            if is_sustaining:
                st.hold_progress = min(1.0, st.hold_progress + dt / max(0.3, st.event.duration_beats * (60.0 / self.bpm)))
                self.score += int(140 * dt * self.multiplier)
                holding_note = st
        return holding_note

    def _set_judgement(self, text: str, color: Tuple[int, int, int]) -> None:
        self.judgement_text = text
        self.judgement_color = color
        self.judgement_timer = 0.70

    def render_game_hud(self, screen: pygame.Surface, vfx, width: int, height: int) -> None:
        if not self.enabled:
            self.stop_button_rect = pygame.Rect(0, 0, 0, 0)
            return

        pro = vfx.pro
        song = self.current_song
        prof = self.profile
        pos_s, tot_s, prog = self.get_progress_info()
        is_portrait = height > width

        card_w = 248 if is_portrait else 268
        s_rect = pygame.Rect(20, 20, card_w, 56)
        pro.draw_card(screen, s_rect, bg_rgba=Palette.GLASS_DARK, radius=16)
        pro.draw_text(screen, song.title[:20], (s_rect.x + 16, s_rect.y + 9), size=15, weight="bold", color=Palette.TEXT_PRIMARY)
        time_str = f"{int(pos_s)//60}:{int(pos_s)%60:02d} / {int(tot_s)//60}:{int(tot_s)%60:02d} · {prof['label'].split(' ')[0]}"
        pro.draw_text(screen, time_str, (s_rect.x + 16, s_rect.y + 31), size=12, weight="regular", color=Palette.TEXT_SECONDARY)

        bar_bg = pygame.Rect(s_rect.x + 14, s_rect.bottom - 5, s_rect.w - 28, 3)
        pygame.draw.rect(screen, (35, 45, 65), bar_bg, border_radius=2)
        if prog > 0.01:
            pygame.draw.rect(screen, prof["color"], (bar_bg.x, bar_bg.y, max(4, int(bar_bg.w * prog)), 3), border_radius=2)

        stop_w = 82 if is_portrait else 88
        stop_rect = pygame.Rect(width - stop_w - 20, 26, stop_w, 44)
        self.stop_button_rect = stop_rect
        pro.draw_card(screen, stop_rect, bg_rgba=(38, 22, 30, 215), border_rgba=(251, 113, 133, 95), radius=14)
        pro.draw_text(screen, "Bitir", stop_rect.center, size=14, weight="semibold", color=Palette.CORAL, align="center")

        sc_w = 178 if is_portrait else 212
        sc_rect = pygame.Rect(stop_rect.left - sc_w - 10, 20, sc_w, 56)
        acc_col = Palette.GOLD if self.fever_active else Palette.SKY
        pro.draw_card(
            screen,
            sc_rect,
            bg_rgba=Palette.GLASS_DARK,
            border_rgba=(*acc_col, 80) if self.fever_active else Palette.BORDER_SUBTLE,
            radius=16,
            accent_glow=Palette.GOLD if self.fever_active else None,
        )
        pro.draw_text(screen, f"{self.score:,}".replace(",", "."), (sc_rect.x + 16, sc_rect.y + 8), size=21, weight="bold", color=Palette.TEXT_PRIMARY)
        combo_str = f"{self.combo}x Seri" if self.combo > 1 else f"Çarpan x{self.multiplier}"
        pro.draw_text(screen, combo_str, (sc_rect.x + 16, sc_rect.y + 34), size=12, weight="semibold", color=acc_col)

        if self.state == self.STATE_COUNTDOWN:
            num = max(1, min(3, int(math.ceil(self.countdown_sec / (self.countdown_total / 3.0)))))
            pro.draw_glow(screen, width // 2, int(height * 0.44), 95, Palette.SKY, alpha=110)
            pro.draw_text(
                screen,
                str(num),
                (width // 2, int(height * 0.43)),
                size=92,
                weight="bold",
                color=Palette.TEXT_PRIMARY,
                align="center",
                glow_color=Palette.SKY,
            )
            pro.draw_text(
                screen,
                "Ellerini Hazırla",
                (width // 2, int(height * 0.52)),
                size=18,
                weight="semibold",
                color=Palette.TEXT_SECONDARY,
                align="center",
            )
        elif self.judgement_timer > 0.0 and self.judgement_text:
            alpha = int(min(1.0, self.judgement_timer * 2.2) * 255)
            jy = int(height * 0.17 - (0.70 - self.judgement_timer) * 22)
            pro.draw_text(
                screen,
                self.judgement_text,
                (width // 2, jy),
                size=28,
                weight="bold",
                color=self.judgement_color,
                alpha=alpha,
                align="center",
                glow_color=self.judgement_color,
            )
