# İHA Görüntüsünden Gerçek Zamanlı Tespit ve Hedef Geolokasyonu
### YOLO + TensorRT (Jetson) → kamera/boresight kalibrasyonu → kolinearite + DEM → kovaryans yayılımı ve hata elipsi

Bir İHA'nın EO kamerasında tespit edilen hedefin **yer koordinatını** ve bu koordinatın
**ne kadar güvenilir olduğunu** kare başına hesaplayan uçtan uca zincir. Tespit edilen piksel;
İHA konumu (GNSS), platform yönelimi (INS), gimbal açıları, kamera iç yöneltmesi, boresight
ve sayısal yükseklik modeli (DEM) kullanılarak **kolinearite denklemleriyle** araziye
izdüşürülür; tüm bu girdilerin belirsizliği **analitik Jacobian ile** hedefe yayılır ve
%95 hata elipsi, CEP/CE90 ve LE90 olarak raporlanır.

Fotogrametri kısmı (dönüşüm zinciri, ışın-DEM kesişimi, kapalı fonksiyon türevi ile
Jacobian, CE hesabı, boresight kalibrasyonu) kütüphanesiz, sıfırdan NumPy/SciPy ile yazıldı.

| Modül | İçerik |
|---|---|
| `uavgeo/geodesy.py` | WGS-84 jeodezik ↔ ECEF ↔ yerel NED, eğrilik yarıçapları |
| `uavgeo/rotations.py` | Gövde/gimbal/kamera/boresight dönüşüm zinciri ve analitik türevleri |
| `uavgeo/camera.py` | Pinhole + Brown-Conrady distorsiyon, iteratif distorsiyon giderme |
| `uavgeo/dem.py` | Bilineer DEM, eğim, GeoTIFF (SRTM/GLO-30) yükleme, jeoid ondülasyonu notu |
| `uavgeo/geolocation.py` | İleri/ters kolinearite, ilk-kesişim garantili ışın-DEM kesişimi, **analitik Jacobian** |
| `uavgeo/covariance.py` | Hata modeli (MEMS / taktik INS presetleri), doğrusal yayılım, **Unscented**, **Monte Carlo**, hata bütçesi |
| `uavgeo/ellipse.py` | %95 elips, **kesin** CEP/CE90, LE90, 3-B elipsoit, GeoJSON çıktısı |
| `uavgeo/calibration/` | OpenCV iç yöneltme kalibrasyonu (σ'larla birlikte) ve YKN ile **boresight** kestirimi |
| `uavgeo/detection/` | NumPy YOLO ön/son işleme, **TensorRT engine kurucu (FP32/FP16/INT8 + entropi kalibratörü)**, CUDA event'li TRT backend |
| `uavgeo/telemetry.py` | Görüntü zaman damgasında poz enterpolasyonu (açı sarma dahil) ve açısal hızlar |
| `uavgeo/pipeline.py` | Kare → tespit → geolokasyon → kovaryans → rapor, aşama bazlı süre ölçümü |
| `scripts/` | Demolar, uçtan uca gecikme benchmark'ı, ONNX export, engine mAP karşılaştırması |
| `jetson/` | Jetson kurulum ve FP32/FP16/INT8 engine üretip ölçen betik |
| `tests/` | 29 test: geodezi, kolinearite tersinirliği, Jacobian, MC/UT uyumu, CE, kalibrasyon, NMS |

Matematiksel ayrıntılar: [docs/yontem.md](docs/yontem.md)

---

## Sonuçlar

Senaryo: 2500 m elipsoidal yükseklikte İHA, ~850-1200 m rakımlı sentetik 30 m DEM (Ankara
civarı koordinatlar), 30° HFOV 1920×1080 kamera, 35° aşağı bakan gimbal, MEMS AHRS + tek
frekanslı GNSS hata modeli. Tüm görseller `outputs/figures/` altında, aşağıdaki komutlarla
yeniden üretilebilir. Sayılar `outputs/demo_results.json` ve `outputs/calibration_results.json`'dan.

| | |
|---|---|
| ![senaryo](outputs/figures/scenario_map.png) | ![mc](outputs/figures/linear_vs_mc.png) |
| **Görüntü izdüşümü ve hedef elipsleri.** Eğik bakışta elipsler görüş hattı yönünde uzar; uzak kenardaki hedeflerde CE90 büyür. | **Doğrusal vs Unscented vs Monte Carlo.** 5000 MC örneğinin %95.4'ü doğrusal %95 elipsin içinde; üç kestirici örtüşüyor. |
| ![bütçe](outputs/figures/error_budget.png) | ![depresyon](outputs/figures/ce90_vs_depression.png) |
| **Hata bütçesi.** MEMS AHRS'de yatay varyansın %93'ü yönelimden gelir (σ ≈ 40 m). Taktik sınıf INS'e geçince toplam 5 kat düşer (σ ≈ 8 m) ve **baskın kaynak DEM olur** (%58). | **Bakış geometrisi ve arazi eğimi.** İHA'dan uzaklaşan 10° yamaçta $n^\top r \to 0$ olur; 16° depresyonda CE90 ≈ 0.95 km, 11.5°'de ≈ 12 km. İHA'ya bakan yamaçta aynı açıda 130 m. |

Referans hedef (piksel 1100, 650; eğik menzil 2588 m, depresyon 38.8°):

| Büyüklük | Değer |
|---|---|
| σ_K / σ_D / σ_Aşağı | 30.0 / 26.2 / 4.9 m (K-D korelasyonu −0.61) |
| %95 elips | 87.7 m × 42.6 m, büyük eksen azimutu 141° |
| CEP50 / CE90 / LE90 | 30.9 / 62.0 / 8.1 m |
| σ_K, σ_D: doğrusal / UT / MC (n=5000) | 30.0, 26.2 / 30.0, 26.2 / 29.7, 26.3 m |
| Analitik ↔ sayısal Jacobian maks. göreli fark | 2.4 × 10⁻⁷ |
| Doğrusal yayılım + CE90 süresi (CPU, hedef başına) | ~2 ms |

**Kalibrasyon** (`outputs/figures/calibration.png`): 25 sentetik satranç tahtası görüntüsünden
(0.2 px gürültü) fx = 3582.6 ± 1.7 px (gerçek 3582.8), geri izdüşüm RMS 0.28 px. 30° HFOV'da
k3 gözlemlenemiyor (σ ≈ 1.4 ≫ değer), sabitlendi. YKN tabanlı boresight kestirimi
(gerçek 0.15°/−0.10°/0.25°) 0.149°/−0.102°/0.246° buldu; YKN'lerin ortalama yatay
geolokasyon hatası **15.2 m → 1.1 m**.

**Doğrusallaştırma ne zaman bozulur?** Bu senaryolarda doğrusal CE90, MC'nin %3'ü içinde
kalıyor; sıyırma açısında doğrusal model hatayı hafifçe *fazla* tahmin ediyor (11.5°'de 11.9 km
vs 11.6 km) ve MC örneklerinin %0.8'i araziyi hiç kesmiyor (dağılım artık Gauss değil). Pratik
kural: kesişim açısı (incidence) ~80°'yi geçince doğrusal elips yerine UT/MC kullanılmalı ya da
tespit reddedilmeli.

### Gecikme

`scripts/benchmark_e2e.py` her kareyi yakalama → ön işleme → H2D → TensorRT → D2H → NMS →
geolokasyon + kovaryans aşamalarına ayırır; GPU aşamaları CUDA event'leriyle, gerisi
`perf_counter` ile ölçülür ve ortalama/p50/p95/p99 raporlanır.

**Bu depodaki ölçümler yalnızca geliştirme PC'sinde, ağ olmadan (sentetik backend) alındı.**
Kare başına 3 hedefte: ön işleme 3.1 ms, son işleme 1.6 ms, geolokasyon + kovaryans 6.2 ms
(hedef başına ~2 ms). Jetson üzerindeki FP32/FP16/INT8 sayıları cihazda
`jetson/build_engines.sh` ile üretilip aşağıdaki tabloya işlenecek; burada tahmini sayı
verilmedi.

| Model / hassasiyet | Cihaz | TRT GPU (trtexec, ms) | Uçtan uca p50 / p99 (ms) | mAP50-95 (VisDrone val) |
|---|---|---|---|---|
| YOLO11s FP32 | Jetson Orin | — | — | — |
| YOLO11s FP16 | Jetson Orin | — | — | — |
| YOLO11s INT8 (entropi, 500 hava görüntüsü) | Jetson Orin | — | — | — |

---

## Kurulum ve çalıştırma

```powershell
py -3 -m pip install -r requirements.txt
```

```powershell
py -3 -m pytest -q
```

```powershell
py -3 scripts/demo_geolocation.py
```

```powershell
py -3 scripts/demo_calibration.py
```

```powershell
py -3 scripts/benchmark_e2e.py --backend synthetic
```

Kendi kalibrasyon görüntülerinizle: `py -3 scripts/demo_calibration.py --images "data/calib/*.jpg" --pattern 9 6 --square 0.025`
→ `outputs/camera_calibrated.json` (σ'lar dahil), `benchmark_e2e.py --camera` ile kullanılır.

### Jetson üzerinde (JetPack 6.x, TensorRT ≥ 8.5)

```bash
bash jetson/setup_jetson.sh                       # MAXN + jetson_clocks, pycuda
python3 scripts/export_onnx.py --weights yolo11s.pt --imgsz 640   # statik şekilli ONNX
bash jetson/build_engines.sh models/yolo11s.onnx data/calib_images data/flight.mp4
python3 scripts/eval_accuracy.py --data configs/visdrone.yaml \
    --models models/yolo11s.pt models/yolo11s_fp16.engine models/yolo11s_int8.engine
```

Notlar:
* Engine'ler GPU mimarisine ve TensorRT sürümüne özgüdür; mutlaka hedef Jetson'da üretilmeli.
* INT8 kalibrasyonu **hava görüntüleriyle** yapılmalı; COCO tarzı yer seviyesi fotoğraflarla
  kalibre edip nadir/eğik İHA görüntüsünde çalıştırmak INT8 doğruluk kaybının yaygın nedenidir.
* INT8'de kuantize edilemeyen katmanlar FP16'ya düşer (`BuilderFlag.FP16` birlikte açık).
* Orin AGX/NX'te `--dla 0` ile DLA'ya yükleme denenebilir (GPU fallback açık).

## Gerçek veriye geçiş

* **DEM:** `GridDEM.from_geotiff("dem.tif", geoid_undulation=N)` — Copernicus GLO-30 veya SRTM,
  EPSG:4326'ya yeniden örneklenmiş. Jeoid ondülasyonu eklenmezse 30-40 m düşey sapma oluşur.
* **Telemetri:** MAVLink `GLOBAL_POSITION_INT`, `ATTITUDE`, `GIMBAL_DEVICE_ATTITUDE_STATUS`
  → `TelemetryBuffer.push`; kare pozlama zamanında `at(t)` ile enterpolasyon.
* **Hata modeli:** `ErrorModel` alanları INS/GNSS veri sayfası değerleriyle, iç yöneltme
  σ'ları kalibrasyon çıktısıyla, boresight σ'sı YKN kestiriminden doldurulur.

## Sınırlamalar

* Tek görüntü monoplotting: hedef DEM yüzeyinde varsayılır (bina çatısı vb. için DSM gerekir).
* Hata modeli girdiler arası korelasyonsuz kabul edilir (örn. GNSS/INS sıkı bağlı çözümde
  konum-yönelim korelasyonu); `ErrorModel.covariance()` tam matrisle değiştirilebilir.
* Aynı hedefin ardışık karelerden füzyonu yok; dikkat: yönelim ve boresight hataları
  kareler arasında **ilintilidir**, ortalamakla küçülmez.
* Jetson gecikme ve INT8 mAP sonuçları henüz cihazda ölçülmedi (yukarıdaki tablo).

## Lisans

Kod [MIT](LICENSE) lisansıyla dağıtılır. Üçüncü taraf veri setleri ve kütüphaneler kendi lisanslarına tabidir.
