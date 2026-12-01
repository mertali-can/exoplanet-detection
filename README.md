# Yapay Zekâyla Ötegezegen Keşfi

YZM0101 — Yapay Zekâya Giriş dersi için geliştirilen, yıldızların ışık eğrilerini sınıflandıran bir makine öğrenmesi projesi. Random Forest ile 1D CNN modellerini karşılaştırır. Çalışma, etiketli veriler üzerinde bir sınıflandırma deneyidir; yeni bir gezegenin keşfedildiğini veya doğrulandığını iddia etmez.

## Yöntem

- Her ışık eğrisinden Gaussian filtreyle hesaplanan yavaş trend çıkarılır ve z-skoru normalizasyonu uygulanır.
- Eğitim, doğrulama ve test ayrımlarında sınıf oranları korunur.
- CNN için yalnızca eğitim kümesindeki pozitif örnekler kaydırma, zaman yönünü ters çevirme ve gürültü ekleme ile artırılır. Random Forest sınıf ağırlıkları kullanır.
- CNN ağırlıkları doğrulama kümesindeki average precision değerine göre seçilir. Karar eşikleri doğrulama F1 skoruyla belirlenir.
- Precision, recall, F1, average precision ve karışıklık matrisi ile değerlendirme yapılır. Kod çıktılarında average precision, PR-AUC adıyla gösterilir.

## Kurulum ve çalıştırma

Python ve pip kurulu bir ortamda, proje klasöründe:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python proje.py
```

Linux / macOS:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python proje.py
```

Bağımlılık sürümleri henüz sabitlenmemiştir. PyTorch, kullanılabilir bir CUDA aygıtı gördüğünde GPU'yu, aksi hâlde CPU'yu kullanır. GPU desteği kurulu PyTorch paketine ve sisteme bağlıdır.

## Veri

Veri dosyaları repoya dahil değildir. `kepler_labelled_time_series.csv` dosyasını `proje.py` ile aynı klasöre yerleştirin veya `CSV_YOLU` ayarını değiştirin.

Beklenen biçim: her satır bir ışık eğrisi, `LABEL` sütunu 1 (gezegen yok) veya 2 (gezegen var), diğer sütunlar sayısal parlaklık ölçümleridir. Kaynak kod veriyi Kaggle Kepler verisi olarak tanımlar; kesin kaynak bağlantısı ve yerel dosyanın hazırlanma adımları henüz belgelenmemiştir.

## Çalışma modları

`proje.py` başındaki ayarlar:

| Ayar | Varsayılan | İşlev |
| --- | --- | --- |
| `CAPRAZ_DOGRULAMA` | `False` | Beş katlı değerlendirme ve metrik özeti |
| `ISI_HARITASI` | `True` | Modelleri eğitme, CNN örneklerinin ısı haritasını çizme ve demo dosyalarını kaydetme |
| `TEK_BOLME` | `False` | Tek eğitim/doğrulama/test ayrımıyla değerlendirme ve grafikler |

Birden fazla modu açmak ayrı eğitim çalıştırmaları başlatır. Varsayılan mod hazır `model.pt` dosyasını yüklemez; modeli yeniden eğitir. Epoch sayısı varsayılan olarak 30'dur.

## Dosyalar ve çıktılar

- `proje.py`: veri işleme, model eğitimi ve değerlendirme kodu.
- `requirements.txt`: Python bağımlılıkları.
- Çalışma moduna göre üretilen grafikler: `isi_haritasi.png`, `ornek_isik_egrileri.png`, `sonuclar.png`, `capraz_dogrulama.png`.
- Demo çıktıları: `model.pt` ve `demo_ornekleri.npz`. Bunları kullanan ayrı bir `app.py` bu repoda bulunmuyor.

Üretilen dosyalar Git takibi dışında tutulur. Bu README doğrulanmış bir performans skoru sunmuyor; sonuçlar ilgili değerlendirme modu çalıştırılarak elde edilmelidir.

## Sınırlılıklar

Isı haritası, öğrenilen özelliklerin ağırlıklı bir görselleştirmesidir. Modelin max pooling yapısı nedeniyle kesin bir karar açıklaması veya fiziksel geçiş kanıtı olarak yorumlanmamalıdır. Sınıf dengesizliği ve az sayıda pozitif örnek değerlendirme sonuçlarını etkileyebilir.

## Geliştirme notu

Proje geliştirilirken yapay zekâ araçlarından destek alınmıştır.
