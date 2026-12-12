# Teknik Mimari: Smart Grid FDIA Tespiti (LSTM-AE)

Bu belge, akıllı şebeke (Smart Grid) IoT telemetrisi üzerinde Sahte Veri Enjeksiyonu (FDIA) tespiti için geliştirilen uçtan uca veri işleme, eğitim ve anomali tespit hattının teknik mimarisini özetler.

## 1. Uçtan Uca Veri Akışı

```mermaid
flowchart LR
    A["IoT / PMU / Akıllı Sayaç Telemetrisi\n(6 Çok Değişkenli Ölçüm)"] --> B["Ön İşleme & Kayan Pencere\n(Normal Veri ile Scaler + Sliding Window)"]
    B --> C["LSTM-AE Denetimsiz Eğitim\n(Yalnızca Normal Eğitim Seti)"]
    C --> D["Yeniden Yapılandırma Hatası\n& Eşik Kalibrasyonu (Val Seti)"]
    D --> E["FDIA Anomali Tespiti\n& Metrik/Grafik Raporlama"]
```

## 2. Aşama Bazlı Teknik Tasarım

### 2.1. IoT / PMU / Akıllı Sayaç Telemetrisi (`src/data/generator.py`)
- Akıllı şebekedeki fiziksel yük dinamiklerini yansıtan çok değişkenli zaman serileri sentetik olarak üretilir: `voltage_pu`, `current_a`, `active_power_kw`, `reactive_power_kvar`, `frequency_hz`, `power_factor`.
- Günlük yük çevrimleri (periyodiklik), güç-akım-gerilim arasındaki korelasyonlar ve gerçekçi sensör gürültüsü modellenir.
- Test seti üzerinde **bias/offset**, **scaling**, **stealthy ramp/drift** ve **replay/freeze** FDIA saldırıları enjekte edilerek hem ikili (`0: normal`, `1: saldırı`) hem de saldırı türü etiketleri oluşturulur.

### 2.2. Ön İşleme ve Kayan Pencere (`src/data/preprocessing.py`)
- **Veri Sızıntısını Önleme (Leakage Prevention):** Ölçekleyici (`StandardScaler` / `MinMaxScaler`) yalnızca **normal eğitim (train)** verisine `fit` edilir; doğrulama (val) ve test setleri aynı parametrelerle dönüştürülür (`transform`).
- **Kayan Pencere (Sliding Window):** Zaman serisi, modelin zamansal örüntüleri öğrenebilmesi için `(N, seq_len, n_features)` boyutunda 3 boyutlu tensör pencerelerine bölünür.
- **Veri Bölünmesi:**
  - `train`: Yalnızca normal pencereler (model eğitimi için).
  - `val`: Yalnızca normal pencereler (erken durdurma / eşik kalibrasyonu için).
  - `test`: Normal + FDIA enjekte edilmiş pencereler (pencere düzeyi etiketlerle değerlendirme için).

### 2.3. LSTM-AE Denetimsiz Eğitim (`src/model/lstm_ae.py`)
- **Encoder:** Çok katmanlı LSTM ağı, `(batch, seq_len, input_dim)` girişini işleyerek son gizli durumdan sabit boyutlu bir **latent** vektör (`latent_dim`) çıkarır.
- **Bridge (Repeat Vector):** Latent vektör `seq_len` kez tekrarlanarak çözücü için zamansal giriş dizisi oluşturur.
- **Decoder:** Çözücü LSTM katmanları ve ardından gelen doğrusal katman (`Linear`), gizli temsili tekrar `(batch, seq_len, input_dim)` boyutuna yansıtır.
- **Kayıp Fonksiyonu:** Eğitim sırasında giriş penceresi $X$ ile yeniden yapılandırılmış pencere $\hat{X}$ arasındaki ortalama karesel hata (MSE) minimize edilir.

### 2.4. Yeniden Yapılandırma Hatası ve Eşik Kalibrasyonu (`src/model/detector.py`)
- Her test veya doğrulama penceresi için yeniden yapılandırma hatası (pencere bazlı MSE veya MAE) hesaplanır:
  $$e_i = \frac{1}{T \cdot F} \sum_{t=1}^{T} \sum_{f=1}^{F} (x_{i,t,f} - \hat{x}_{i,t,f})^2$$
- **Eşik (Threshold) Belirleme:** Normal doğrulama (`val`) setindeki hata dağılımı kullanılarak istatistiksel bir anomali eşiği kalibre edilir (ör. 99. yüzdelik dilim veya $\mu + 3\sigma$).

### 2.5. FDIA Anomali Tespiti ve Çıktılar (`src/train.py`)
- Test setindeki bir pencerenin yeniden yapılandırma hatası kalibre edilen eşiği aştığında ($e_i > \tau$) pencere **FDIA (anomali)** olarak sınıflandırılır.
- Genel sınıflandırma metrikleri (Precision, Recall, F1, ROC-AUC, Confusion Matrix) ve saldırı türüne göre tespit oranları hesaplanarak `outputs/` klasörüne JSON ve yeniden yapılandırma hatası dağılım/zaman serisi grafiği olarak kaydedilir.
