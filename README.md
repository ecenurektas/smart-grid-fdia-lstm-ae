# Akıllı Şebeke (Smart Grid) Sahte Veri Enjeksiyonu (FDIA) Tespiti — LSTM-AE

Bu proje, akıllı şebekelerdeki (Smart Grid) IoT tabanlı ölçüm cihazlarından ve uç birimlerden (edge devices) gelen çok değişkenli zaman serisi verileri üzerinde **Sahte Veri Enjeksiyonu Saldırılarını (False Data Injection Attacks — FDIA)** tespit etmek için **LSTM-Autoencoder (LSTM-AE)** tabanlı denetimsiz (unsupervised) bir anomali tespit hattı sunar.

## 1. Problem Tanımı (IoT ve Uç Cihaz Güvenliği Bağlamında)

Modern akıllı şebekeler; akıllı sayaçlar (smart meters), Fazör Ölçüm Birimleri (PMU) ve dağıtık SCADA/IoT uç cihazları aracılığıyla gerçek zamanlı gerilim, akım, güç ve frekans ölçümleri toplar. Bu telemetri verileri, kontrol merkezlerinde durum tahmini (state estimation), yük dengeleme ve arıza yönetimi kararlarını doğrudan belirler.

**Sahte Veri Enjeksiyonu (FDIA)** saldırılarında saldırgan, ağdaki sensör veya iletişim kanallarına müdahale ederek gerçek ölçümleri manipüle eder. Bu tür saldırılar:
- Şebeke operatörünün yanlış durum tahmini yapmasına,
- Hatalı yük yönlendirmelerine ve ekonomik kayıplara,
- Ekipman hasarına veya bölgesel elektrik kesintilerine yol açabilir.

Gerçek dünya sistemlerinde tüm olası saldırı vektörlerinin önceden etiketlenmesi zor olduğundan, bu projede **yalnızca normal (saldırısız) şebeke verisiyle eğitilen** bir LSTM-Autoencoder modeli kullanılmıştır. Model, normal zaman serisi örüntülerini düşük hata ile yeniden üretmeyi öğrenir; saldırı anında artan yeniden yapılandırma hatası (reconstruction error) sayesinde FDIA anomalilerini tespit eder.

## 2. Akıllı Şebeke Ölçüm Özellikleri ve FDIA Saldırı Türleri

### Ölçüm Özellikleri (Telemetry Features)
Veri üreteci, günlük yük periyodikliği, değişkenler arası korelasyon ve sensör gürültüsü içeren 6 temel akıllı şebeke ölçümü üretir:

| Özellik | Birim | Açıklama |
| :--- | :--- | :--- |
| `voltage_pu` | p.u. | Birim-başına şebeke gerilimi (nominal ~1.0 p.u.) |
| `current_a` | A | Hat akımı |
| `active_power_kw` | kW | Aktif güç tüketimi/akışı |
| `reactive_power_kvar` | kVAr | Reaktif güç |
| `frequency_hz` | Hz | Şebeke frekansı (nominal 50/60 Hz) |
| `power_factor` | - | Güç faktörü ($\cos \varphi$) |

### Simüle Edilen FDIA Saldırı Türleri
Test aşamasında modelin farklı saldırı senaryolarındaki dayanıklılığını ölçmek için dört temel FDIA türü enjekte edilir:

1. **Bias / Offset Injection (Sabit Sapma Enjeksiyonu):** Seçilen ölçüm kanallarına belirli bir zaman aralığında sabit bir pozitif veya negatif sapma eklenmesi.
2. **Scaling Attack (Ölçekleme Saldırısı):** Gerçek ölçüm değerlerinin belirli bir katsayı ile çarpılarak orantılı biçimde büyütülmesi veya küçültülmesi.
3. **Stealthy Ramp / Drift Attack (Gizli Rampa / Kayma Saldırısı):** Geleneksel statik eşik kontrollerini atlatmak amacıyla ölçümlere zamanla yavaşça artan/azalan doğrusal bir kayma eklenmesi.
4. **Replay / Freeze Attack (Tekrarlama / Dondurma Saldırısı):** Geçmişteki normal bir ölçüm penceresinin sisteme tekrar gönderilmesi veya sensör değerinin sabit bir noktada dondurulması.

## 3. LSTM-Autoencoder (LSTM-AE) Mimarisi

Model, çok değişkenli zaman serisi pencerelerini `(batch_size, seq_len, n_features)` biçiminde işler:

1. **Encoder LSTM:** Giriş zaman serisi penceresini ardışık olarak işler ve zamansal bağımlılıkları düşük boyutlu bir gizli temsile (**latent representation**) sıkıştırır.
2. **Repeat Vector:** Gizli temsil vektörü, pencere uzunluğu (`seq_len`) kadar tekrarlanarak çözücüye girdi oluşturur.
3. **Decoder LSTM:** Tekrarlanan gizli temsilden orijinal zaman serisi dinamiklerini geri üretir.
4. **Linear Projection:** Çözücü çıktısını tekrar `n_features` boyutuna yansıtarak yeniden yapılandırılmış pencereyi oluşturur.

Ayrıntılı veri akışı ve mimari tasarım için [docs/architecture.md](docs/architecture.md) dosyasına bakabilirsiniz.

## 4. Proje Yapısı

```text
smart-grid-fdia-lstm-ae/
├── .gitignore
├── README.md
├── requirements.txt
├── docs/
│   └── architecture.md        # Teknik mimari ve veri akışı özeti
├── outputs/                   # Eğitim metrikleri (JSON) ve hata grafikleri
└── src/
    ├── train.py               # Eğitim, eşik kalibrasyonu ve değerlendirme CLI aracı
    ├── data/
    │   ├── __init__.py
    │   ├── generator.py       # Akıllı şebeke telemetrisi ve FDIA saldırı üreteci
    │   └── preprocessing.py   # Ölçekleme, kayan pencere ve train/val/test bölme
    └── model/
        ├── __init__.py
        ├── lstm_ae.py         # PyTorch LSTMAutoencoder modeli
        └── detector.py        # Yeniden yapılandırma hatası, eşikleme ve metrikler
```

## 5. Kurulum ve Kullanım

### Gereksinimler
- Python 3.9+
- `requirements.txt` içinde listelenen kütüphaneler (`numpy`, `pandas`, `scikit-learn`, `torch`, `matplotlib`)

### Kurulum (Windows PowerShell)

```powershell
# Sanal ortam oluşturma ve etkinleştirme
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Bağımlılıkları yükleme
pip install -r requirements.txt
```

### Çalıştırma

Varsayılan ayarlarla veri üretimi, LSTM-AE eğitimi ve FDIA değerlendirmesini başlatmak için:

```powershell
py -3 src/train.py
```

Özel hiperparametrelerle çalıştırmak için:

```powershell
py -3 src/train.py --epochs 20 --seq-len 24 --batch-size 64 --output-dir outputs
```

Çalışma tamamlandığında değerlendirme metrikleri (JSON) ve yeniden yapılandırma hatası grafiği belirtilen `outputs/` klasörüne kaydedilir.

## 6. Değerlendirme Metrikleri

Modelin FDIA tespit performansı aşağıdaki metriklerle ölçülür:

- **Precision (Kesinlik):** Saldırı (anomali) olarak işaretlenen pencerelerin gerçekte ne kadarının FDIA içerdiğini gösterir. Yanlış alarm (False Positive) maliyetini ölçer.
- **Recall (Duyarlılık):** Gerçek FDIA pencerelerinin ne kadarının başarıyla yakalandığını gösterir. Kaçırılan saldırı (False Negative) riskini ölçer.
- **F1-Score:** Precision ve Recall metriklerinin harmonik ortalamasıdır; dengesiz anomali veri setlerinde genel başarıyı özetler.
- **ROC-AUC:** Farklı karar eşikleri boyunca modelin normal ve saldırı pencerelerini ayırt etme gücünü (eşikten bağımsız) ölçer.
- **Confusion Matrix (Karmaşıklık Matrisi):** Doğru/yanlış pozitif ve negatif sınıflandırma sayılarını (TP, FP, TN, FN) tablo olarak sunar.
- **Saldırı Türüne Göre Tespit Oranı (Per-Attack Detection Rate):** Bias, scaling, ramp ve replay saldırılarının her biri için ayrı tespit başarımını raporlar.
