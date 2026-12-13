# 🎸 AirBeat Studio — Commercial Pro & Kiosk Edition

Web kamerası karşısında el hareketlerinizle gerçek stüdyo şarkılarını **Guitar Hero / Maestro VR / Synthesia** kalitesinde çalmanızı sağlayan, hem **Yatay Sahne (16:9)** hem de **Dikey Kiosk Totem (9:16)** ekranlarla tam uyumlu interaktif müzik oyunu.

---

## ✨ Öne Çıkan Özellikler

- **5 Odaklı Performans Sahnesi (Saf Çoklu Stem Motoru):**
  1. **Bateri (`[1]`)**: Bagetsiz doğal el vuruşları + daralan zamanlama halkaları (`drums` stem kontrolü)
  2. **Gitar (`[2]`)**: 3D perspektifli Guitar Hero nota yolu + 2x SSAA mücevher notalar (`guitar` stem kontrolü)
  3. **Piyano (`[3]`)**: 4 geniş buzlu cam bölge + Synthesia süzülen ışık blokları (`piano` stem kontrolü)
  4. **Orkestra (`[4]`)**: Maestro şef halkaları + hacimsel sahne spot ışıkları + sol el crescendo (`strings` stem kontrolü)
  5. **Cyber DJ (`[5]`)**: Ableton Handtracking tarzı yüzen enerji halkaları + sol el gerçek zamanlı **DJ Low-Pass Filter**
- **3 Kademeli Zorluk Seviyesi (`[Z]` veya Lobi Seçici):**
  - **Çocuk / Kolay:** Seyrek hedefler, yavaş süzülme, tam şerit toleransı ve yumuşak ses koruması
  - **Standart:** Doğal insan kol/el ergonomisine uygun dengeli ritim akışı
  - **Usta / Hızlı:** Hızlı Guitar Hero komboları, birebir şerit isabeti ve `1.5x` skor çarpanı
- **Dikey Kiosk Totem (9:16) & Yatay Sahne (16:9) Desteği (`[D]`):**
  - Dikey kurulmuş Kiosk monitörlerini otomatik algılar veya tek tuşla `720x1280` ↔ `1280x720` arasında geçiş yapar; kamera görüntüsünü basıklaştırmadan oran koruyucu merkez kırpma uygular ve ayarları `kiosk_config.json` içinde hatırlar.
- **AirBeat Song Studio (`AirBeatSongStudio.exe` / `sarki_studyo.bat`):**
  - Suno AI stem klasörlerini veya tek bir `.wav` şarkıyı (yapay zeka gerektirmeyen saf DSP HPSS algoritmasıyla stem'lerine ayırarak) otomatik analiz eder ve 3 zorluk seviyesiyle oyuna ekler.

---

## 🚀 Tek Tıkla İndir ve Çalıştır (Standalone EXE)

👉 **[📥 AirBeatStudioKiosk-Windows-Portable.zip İndir (Son Sürüm)](https://github.com/yogruce/airbeat-studio-kiosk/releases/latest)**

1. `.zip` paketini bir klasöre çıkartın.
2. **`AirBeatStudioKiosk.exe`** dosyasına çift tıklayın (Python kurulumu gerektirmez).
3. Yeni şarkı eklemek için aynı klasördeki **`AirBeatSongStudio.exe`** aracını çalıştırın.

*(Kaynak koddan çalıştırmak için `baslat.bat` ve yeni şarkı eklemek için `sarki_studyo.bat` dosyalarını kullanabilirsiniz.)*

---

## ⌨️ Kısayollar

- **`[SPACE]` / `[ENTER]`**: Lobide seçili şarkının performansını başlat (3-2-1 geri sayım)
- **`[1]` – `[5]`**: Sahne / Enstrüman değiştir
- **`[T]`**: Seçili enstrümanın şarkıları arasında geçiş yap
- **`[Z]`**: Zorluk seviyesi değiştir (`Çocuk / Kolay` → `Standart` → `Usta / Hızlı`)
- **`[D]`**: `Dikey Kiosk (9:16)` ↔ `Yatay Sahne (16:9)` ekran yönü değiştir
- **`[F]`**: Tam Ekran (Fullscreen Kiosk)
- **`[V]`**: Sahne atmosferi değiştir (Stüdyo Cam, Sinematik, Siber Uzay, AI Konser Sahnesi)
- **`[S]`**: Stüdyo & Kiosk Ayarları
- **`[ESC]`**: Performansı bitirip Lobiye dön / Çıkış
