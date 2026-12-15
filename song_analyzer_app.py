"""
AirBeat Song Studio — Yardımcı Stem Ayrıştırma ve Nota Analiz Uygulaması
------------------------------------------------------------------------
Kullanıcının Suno AI stem klasörünü VEYA tek bir WAV şarkıyı seçip:
- Yapay zeka gerektirmeyen DSP stem ayrımı (tek WAV için)
- BPM + Beat Grid + Enstrüman Nota Haritası (chart.json) üretimi
yaparak doğrudan AirBeat Studio içine eklemesini sağlar.
"""

from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from core.paths import get_resource_path
from core.song_analyzer import process_single_wav, process_stems_folder


class AirBeatSongStudioApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("AirBeat Song Studio — Stem Ayirici & Ritim Analiz Araci")
        self.geometry("760x560")
        self.configure(bg="#0b0f1c")
        self.resizable(False, False)

        self.songs_root = get_resource_path(os.path.join("assets", "songs"))
        os.makedirs(self.songs_root, exist_ok=True)

        self.mode_var = tk.StringVar(value="stems")
        self.path_var = tk.StringVar(value="")
        self.title_var = tk.StringVar(value="")
        self.genre_var = tk.StringVar(value="Suno AI / Rock")
        self.bpm_var = tk.StringVar(value="")
        self.inst_var = tk.StringVar(value="OTO")

        self._build_ui()

    def _build_ui(self) -> None:
        bg = "#0b0f1c"
        card = "#131a2e"
        fg = "#eaf2ff"
        muted = "#8ca4cc"
        accent = "#00e5ff"

        header = tk.Frame(self, bg=bg)
        header.pack(fill="x", padx=24, pady=(20, 10))
        tk.Label(
            header,
            text="AIRBEAT SONG STUDIO",
            font=("Segoe UI", 20, "bold"),
            fg=accent,
            bg=bg,
        ).pack(anchor="w")
        tk.Label(
            header,
            text="Suno AI Stem Klasoru Ice Aktarici  •  Yapay Zekasiz DSP Stem Ayirici (HPSS)  •  Otomatik Guitar Hero Chart Uretici",
            font=("Segoe UI", 9),
            fg=muted,
            bg=bg,
        ).pack(anchor="w", pady=(2, 0))

        # Mod seçimi kartı
        mode_frame = tk.Frame(self, bg=card, highlightbackground="#253559", highlightthickness=1)
        mode_frame.pack(fill="x", padx=24, pady=8)

        tk.Label(mode_frame, text="1. KAYNAK TIPI", font=("Segoe UI", 10, "bold"), fg=accent, bg=card).pack(
            anchor="w", padx=16, pady=(12, 6)
        )
        rb_row = tk.Frame(mode_frame, bg=card)
        rb_row.pack(fill="x", padx=16, pady=(0, 12))

        tk.Radiobutton(
            rb_row,
            text="Suno AI Stem Klasoru (Onerilen — En Temiz)",
            variable=self.mode_var,
            value="stems",
            bg=card,
            fg=fg,
            selectcolor="#1d2b4d",
            activebackground=card,
            activeforeground=accent,
            font=("Segoe UI", 10),
        ).pack(side="left", padx=(0, 20))

        tk.Radiobutton(
            rb_row,
            text="Tek WAV Dosyasi (YZ'siz DSP HPSS Stem Ayrimi)",
            variable=self.mode_var,
            value="wav",
            bg=card,
            fg=fg,
            selectcolor="#1d2b4d",
            activebackground=card,
            activeforeground=accent,
            font=("Segoe UI", 10),
        ).pack(side="left")

        # Dosya/Klasör seçimi
        src_frame = tk.Frame(self, bg=card, highlightbackground="#253559", highlightthickness=1)
        src_frame.pack(fill="x", padx=24, pady=8)
        tk.Label(src_frame, text="2. SARKI / STEM KONUMU", font=("Segoe UI", 10, "bold"), fg=accent, bg=card).pack(
            anchor="w", padx=16, pady=(12, 6)
        )
        path_row = tk.Frame(src_frame, bg=card)
        path_row.pack(fill="x", padx=16, pady=(0, 14))

        tk.Entry(
            path_row,
            textvariable=self.path_var,
            bg="#0e1424",
            fg=fg,
            insertbackground=accent,
            relief="flat",
            font=("Consolas", 10),
        ).pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 10))

        tk.Button(
            path_row,
            text="SEC...",
            command=self._browse,
            bg="#0094cc",
            fg="#ffffff",
            activebackground="#00b7ff",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=16,
            pady=6,
            cursor="hand2",
        ).pack(side="right")

        # Meta bilgiler
        meta = tk.Frame(self, bg=card, highlightbackground="#253559", highlightthickness=1)
        meta.pack(fill="x", padx=24, pady=8)
        tk.Label(meta, text="3. SARKI BILGILERI", font=("Segoe UI", 10, "bold"), fg=accent, bg=card).pack(
            anchor="w", padx=16, pady=(12, 8)
        )

        grid = tk.Frame(meta, bg=card)
        grid.pack(fill="x", padx=16, pady=(0, 14))
        grid.columnconfigure(1, weight=1)
        grid.columnconfigure(3, weight=1)

        def add_field(r: int, c: int, lbl: str, var: tk.StringVar) -> None:
            tk.Label(grid, text=lbl, fg=muted, bg=card, font=("Segoe UI", 9)).grid(
                row=r, column=c, sticky="w", padx=(0, 8), pady=5
            )
            tk.Entry(
                grid,
                textvariable=var,
                bg="#0e1424",
                fg=fg,
                insertbackground=accent,
                relief="flat",
                font=("Segoe UI", 10),
            ).grid(row=r, column=c + 1, sticky="ew", padx=(0, 16), pady=5, ipady=4)

        add_field(0, 0, "Sarki Adi:", self.title_var)
        add_field(0, 2, "Tur / Etiket:", self.genre_var)
        add_field(1, 0, "BPM (Bos = Oto):", self.bpm_var)

        tk.Label(grid, text="Hedef Enstruman:", fg=muted, bg=card, font=("Segoe UI", 9)).grid(
            row=1, column=2, sticky="w", padx=(0, 8), pady=5
        )
        inst_combo = ttk.Combobox(
            grid,
            textvariable=self.inst_var,
            values=[
                "OTO",
                "GITAR + BATERI",
                "GITAR",
                "BATERI",
                "PIYANO",
                "MAESTRO",
                "SYNTH",
                "HEPSI",
            ],
            state="readonly",
        )
        inst_combo.grid(row=1, column=3, sticky="ew", padx=(0, 16), pady=5)

        # İşlem butonu & ilerleme
        act = tk.Frame(self, bg=bg)
        act.pack(fill="x", padx=24, pady=(10, 6))

        self.run_btn = tk.Button(
            act,
            text="ANALIZ ET VE AIRBEAT STUDIO'YA EKLE",
            command=self._start_process,
            bg="#00c896",
            fg="#07121c",
            activebackground="#2ef2bf",
            relief="flat",
            font=("Segoe UI", 11, "bold"),
            pady=10,
            cursor="hand2",
        )
        self.run_btn.pack(fill="x")

        self.progress = ttk.Progressbar(act, mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(10, 4))

        self.status_lbl = tk.Label(
            act,
            text=f"Hedef klasor: {self.songs_root}",
            fg=muted,
            bg=bg,
            font=("Consolas", 9),
            anchor="w",
        )
        self.status_lbl.pack(fill="x")

        # Log kutusu
        self.log_box = tk.Text(
            self,
            height=6,
            bg="#0e1424",
            fg="#c9e4ff",
            relief="flat",
            font=("Consolas", 9),
            state="disabled",
        )
        self.log_box.pack(fill="both", expand=True, padx=24, pady=(6, 18))

    def _log(self, msg: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", msg + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _browse(self) -> None:
        if self.mode_var.get() == "stems":
            p = filedialog.askdirectory(title="Suno AI Stem WAV Klasorunu Secin")
        else:
            p = filedialog.askopenfilename(title="WAV Sarki Dosyasi Secin", filetypes=[("WAV Audio", "*.wav")])
        if p:
            self.path_var.set(p)
            if not self.title_var.get().strip():
                base = os.path.basename(os.path.normpath(p))
                self.title_var.set(os.path.splitext(base)[0].replace("_", " ").title())

    def _start_process(self) -> None:
        src = self.path_var.get().strip()
        if not src or not os.path.exists(src):
            messagebox.showwarning("Eksik Kaynak", "Lutfen gecerli bir WAV dosyasi veya Stem klasoru secin.")
            return

        manual_bpm = None
        if self.bpm_var.get().strip():
            try:
                manual_bpm = int(self.bpm_var.get().strip())
            except ValueError:
                messagebox.showwarning("Hatali BPM", "BPM alani tam sayi olmali (veya bos birakin).")
                return

        self.run_btn.configure(state="disabled", text="ISLENIYOR...")
        self.progress["value"] = 0
        self._log(f"--- Islem basladi: {src} ---")

        def _cb(msg: str, frac: float) -> None:
            self.after(0, lambda: self._update_progress(msg, frac))

        def _worker() -> None:
            try:
                if self.mode_var.get() == "stems":
                    res = process_stems_folder(
                        src,
                        self.songs_root,
                        title=self.title_var.get(),
                        subtitle=self.genre_var.get() or "Suno AI Stems",
                        manual_bpm=manual_bpm,
                        difficulty="orta",
                        recommended_instrument=self.inst_var.get(),
                        progress_cb=_cb,
                    )
                else:
                    res = process_single_wav(
                        src,
                        self.songs_root,
                        title=self.title_var.get(),
                        subtitle=self.genre_var.get() or "DSP Stems",
                        manual_bpm=manual_bpm,
                        difficulty="orta",
                        recommended_instrument=self.inst_var.get(),
                        progress_cb=_cb,
                    )
                chart = res["chart"]
                summary = (
                    f"BASARILI! Klasor: {res['out_dir']}\n"
                    f"Enstruman: {chart.get('recommended_instrument', 'HEPSI')} | "
                    f"BPM: {chart['bpm']} | Sure: {chart['duration_sec']} sn | "
                    f"Nota Sayisi: {len(chart['events'])} | Stemler: {', '.join(chart['stems'])}"
                )
                self.after(0, lambda: self._on_done(True, summary))
            except Exception as e:
                self.after(0, lambda: self._on_done(False, f"HATA: {e}"))

        threading.Thread(target=_worker, daemon=True).start()

    def _update_progress(self, msg: str, frac: float) -> None:
        self.progress["value"] = int(max(0.0, min(1.0, frac)) * 100)
        self.status_lbl.configure(text=msg)
        self._log(f"[{int(frac * 100):3d}%] {msg}")

    def _on_done(self, ok: bool, summary: str) -> None:
        self.run_btn.configure(state="normal", text="ANALIZ ET VE AIRBEAT STUDIO'YA EKLE")
        self._log(summary)
        if ok:
            messagebox.showinfo(
                "Sarki Hazir!",
                summary + "\n\nArtik AirBeat Studio'yu acip [T] tusuyla bu sarkiyi calabilirsiniz!",
            )
        else:
            messagebox.showerror("Islem Hatasi", summary)


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        from scipy import ndimage, signal
        import numpy as np
        _ = signal.butter(2, 0.25)
        _ = ndimage.uniform_filter1d(np.ones(16, dtype=np.float32), size=3)
        sys.exit(0)
    app = AirBeatSongStudioApp()
    app.run() if hasattr(app, "run") else app.mainloop()
