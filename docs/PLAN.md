# Veri Madenciliği Projesi – Ana Plan

**Proje:** Oyuncu piyasa değeri tahmininde veri ön işlemenin etkisi
**Veri seti:** Transfermarkt Football Data (Kaggle: davidcariboo/player-scores) – `players`, `clubs`, `player_valuations`
**Problem türü:** Regression
**Algoritma:** Multiple Linear Regression (OLS)
**Hedef değişken:** `market_value_in_eur`
**Çalışma şekli:** Bireysel

> Bu dosya projenin tek referans planıdır. Repoda `docs/PLAN.md` olarak durur. Her faz bittiğinde kutucukları işaretleriz.

---

## 0. Sabit kararlar (değişmesi için sebep gerekir)

| Konu | Karar | Neden |
|---|---|---|
| Algoritma | Multiple Linear Regression (OLS) | Boşta; ön işlemeye duyarlı; kodu elle de yazılıp açıklanabilir |
| Hedef | `market_value_in_eur` (euro) | Çarpık dağılım, aykırı değer, eksik değer doğal olarak var |
| Eğitim/test ayrımı | %80/%20, `random_state=42`, hedefin desil dilimlerine göre **tabakalı** (stratified) | Test dağılımı eğitimle aynı kalır; ayrım dosyaya kaydedilir ve iki deneyde de aynıdır |
| Metrikler | MAE, MSE, RMSE, R², eğitim süresi | Ödev 7.3 |
| Metrik ölçeği | **Her zaman euro ölçeğinde** (log kullanılsa bile geri dönüştürülür) | Deney I ve II aynı ölçekte karşılaştırılmalı |
| Sızıntı kuralı | Ayrım **en başta** yapılır. Öğrenilen her şey (imputer, scaler, eşik değer, özellik seçimi, PCA, encoding istatistikleri) yalnızca eğitim verisine fit edilir | Ödev 6.3 |
| Yasak özellikler | `highest_market_value_in_eur`, geçmiş değerlemelerden türetilen her şey | Hedefle neredeyse aynı bilgi / sızıntı |
| Kullanılmayacak sütunlar | `total_market_value` (clubs, %100 boş), `image_url`, `url`, `player_code`, isim sütunları | Boş veya bilgi taşımıyor (ödevin "gereksiz özellik" maddesine örnek) |
| Referans tarih | Veri anlık görüntüsünün tarihi (`player_valuations.date` max = 2026-06-12) | Yaş/sözleşme süresi hesabı `today()` ile değil sabit tarihle yapılır; tekrar üretilebilirlik |
| Yapay hata | **Eklenmeyecek** | Ödev 14 |
| Model seçimi | Son pipeline konfigürasyonu **eğitim verisinde 5-katlı CV** ile seçilir, test seti yalnızca **bir kez** raporlanır | Test setine göre ayar yapmak sızıntıdır |

---

## 1. Depo mimarisi (VS Code + GitHub)

```
veri-madenciligi-projesi/
├── README.md                    # Nasıl çalıştırılır (ödev teslim şartı)
├── requirements.txt             # Kütüphane sürümleri (teslim şartı)
├── .gitignore
├── run_all.py                   # Tüm notebook/scriptleri sırayla çalıştırır (opsiyonel)
│
├── data/
│   ├── raw/                     # Orijinal CSV'ler. ASLA değiştirilmez
│   │   ├── players.csv
│   │   ├── clubs.csv
│   │   └── player_valuations.csv
│   ├── interim/                 # Birleştirilmiş ham tablo (temizlenmemiş)
│   ├── splits/                  # train_ids.csv, test_ids.csv (iki deney de bunu kullanır)
│   └── processed/               # Ön işlenmiş veri (teslim şartı)
│
├── notebooks/                   # Sunumda/sınıfta çalıştırılacak ana kod
│   ├── 00_kurulum_ve_veri_yukleme.ipynb
│   ├── 01_veri_tanima_ve_istatistik.ipynb
│   ├── 02_gorsellestirme.ipynb
│   ├── 03_benzerlik_ve_uzaklik.ipynb
│   ├── 04_veri_problemleri_denetimi.ipynb
│   ├── 05_deney1_baseline.ipynb
│   ├── 06_temizleme_ve_butunlestirme.ipynb
│   ├── 07_donusum_normalizasyon_ayriklastirma.ipynb
│   ├── 08_indirgeme_ozellik_secimi_pca.ipynb
│   ├── 09_deney2_tam_pipeline.ipynb
│   ├── 10_ablation_ve_ek_deneyler.ipynb
│   └── 11_karsilastirma_ve_sonuc.ipynb
│
├── src/dm/                      # Yalnızca tekrar eden yardımcılar
│   ├── config.py                # SEED, yollar, referans tarih, hedef adı
│   ├── io.py                    # Yükleme/kaydetme
│   ├── stats_manual.py          # Elle yazılmış istatistik formülleri (numpy)
│   ├── distances.py             # Elle yazılmış uzaklık/benzerlik fonksiyonları
│   ├── cleaning.py              # Temizleme fonksiyonları
│   ├── integration.py           # Tablo birleştirme ve tutarlılık kontrolü
│   ├── transform.py             # Scaler'lar, encoding, feature generation
│   ├── discretize.py            # Binning, smoothing, ChiMerge
│   ├── reduction.py             # Örnekleme, histogram/küme tabanlı indirgeme
│   ├── selection.py             # Filtre, forward/backward seçimi, PCA
│   ├── pipeline.py              # Sızıntısız sklearn Pipeline'ları
│   ├── model.py                 # OLS (elle + sklearn), eğitim/değerlendirme
│   ├── metrics.py               # MAE, MSE, RMSE, R² (elle + sklearn)
│   └── viz.py                   # Ortak grafik stilleri
│
├── results/
│   ├── figures/                 # PNG grafikler (sunumda kullanılır)
│   ├── tables/                  # CSV karşılaştırma tabloları
│   └── metrics/                 # JSON metrik çıktıları (E0, E1, ...)
│
├── presentation/
│   ├── sunum.pptx
│   ├── kod_parcaciklari.md      # Slayta konacak kısa kod bölümleri
│   └── soru_cevap_hazirlik.md   # Olası sorular ve cevaplar
│
└── docs/
    ├── PLAN.md                  # Bu dosya
    ├── YONTEM_KARARLARI.md      # Her yöntem: neden seçildi, nasıl uygulandı, sonucu ne oldu
    └── RAPOR.md                 # Kısa teknik rapor (opsiyonel, ödev istemiyor ama işe yarar)
```

**İki kural:**
1. **Hocanın "bunu nasıl hesapladın?" diyebileceği her şey notebook'ta görünür olur.** `src/` içine yalnızca tekrar eden yardımcılar girer. Böylece sınıfta "şu hücreyi değiştir" denince doğrudan yapabilirsin.
2. Notebook'lar **baştan sona sıfırdan çalışır** (Restart & Run All). Sınıfta çalıştırmak için bu şart.

**Ortam:** Python 3.11+, sanal ortam (`python -m venv .venv`). Kütüphaneler: pandas, numpy, scipy, scikit-learn, statsmodels, matplotlib, seaborn, plotly (treemap/paralel koordinat), missingno, wordcloud, squarify, networkx (opsiyonel), jupyter, python-pptx (sunum üretimi için bende).

**GitHub notları:** `player_valuations.csv` ~40 MB, `players.csv` ~19 MB. Hepsi 100 MB sınırının altında, yani normal commit yeterli. `appearances.csv` (198 MB) kullanılmayacak, repoya girmez. Notebook çıktılarını (grafikler) commit'te bırak, bende görebilmem için.

---

## 2. Çalışma modeli (sen, ben ve GitHub)

| Adım | Kim | Ne |
|---|---|---|
| 1 | Ben | Her faz için notebook kodunu hazırlar, açıklamalarıyla birlikte verir |
| 2 | Sen | VS Code'da çalıştırır, hataları ve çıktıları görürsün; kodu **okuyup anlarsın** |
| 3 | Sen | Commit + push |
| 4 | Ben | Repoyu okur, sonuçları/grafikleri kontrol eder, yorumları ve sunumu yazarım |

Repoyu bu oturuma bağlamam gerekecek. Private ise GitHub bağlantısı üzerinden erişim lazım, public ise link yeterli. Ayrıca "push etmeden önce bana şunu kontrol ettir" diyeceğim kritik noktalar var (özellikle split ve sızıntı kontrolü).

**Önemli:** Hoca bireysel soru soracak. Her fazın sonunda sana kısa bir **"bu notebook'ta ne yaptık, neden, hangi satır ne yapıyor" özeti** vereceğim. Onu okumadan sonraki faza geçmeyelim.

---

## 3. Fazlar ve çıktılar

Ödev puanı: veri özgünlüğü 10 · istatistik 10 · görselleştirme 10 · benzerlik/uzaklık 10 · **ön işleme 30** · model/deney 10 · sunum 10 · kod hâkimiyeti 10.

### Faz 0 – Kurulum ve hocaya bildirim
- [ ] Hocaya veri seti + problem + algoritma bildirimi (taslak sohbette) ve **onay beklenir**
- [ ] Repo, klasör yapısı, `requirements.txt`, `.gitignore`, `config.py`
- [ ] `00_kurulum_ve_veri_yukleme`: CSV'leri yükle, boyut/tip kontrolü
- **Çıktı:** Çalışan iskelet repo

### Faz 1 – Veri tanıma ve istatistik (ödev 5.1) → *10 puan*
`01_veri_tanima_ve_istatistik`
- Öznitelik türleri (nominal / ordinal / ikili / oransal-aralık), veri sözlüğü tablosu
- Merkezi eğilim: mean, **weighted mean** (ör. değeri kulüp bazında ağırlıklandırma), **trimmed mean**, median, mode
- Yayılım: varyans, standart sapma, **ortalama mutlak sapma**, çeyrekler, IQR, **beş sayı özeti**
- **Çarpıklık** (skewness) ve basıklık; log dönüşümü öncesi/sonrası
- **Normal dağılım analizi** (Q-Q, Shapiro/D'Agostino, histogram+normal eğri)
- Kovaryans/korelasyon **matrisleri** (Pearson, Spearman)
- **Ki-kare testi** ve **Cramér's V**: `position × foot`, `position × sub_position`, `foot × current_club_domestic_competition_id`
- **Kod gösterimi:** Her formül önce **numpy ile elle**, sonra scipy/pandas ile doğrulanır (`assert np.isclose(...)`)
- **Çıktı:** İstatistik tabloları (`results/tables/`) + her sonucun yorumu

### Faz 2 – Görselleştirme (ödev 5.2) → *10 puan*
`02_gorsellestirme` (ön işleme **öncesi** halleri; sonrası Faz 8'de aynı fonksiyonlarla çizilir)
- Temel: histogram, boxplot, quantile plot, Q-Q plot, scatter, scatter-matrix, bar chart, heatmap
- İleri düzey (veriye uyanlar): **pixel-oriented** (eksik değer matrisi), **parallel coordinates**, **tree-map** (lig → kulüp → toplam değer), **tag cloud** (uyruk), **geometric projection** (PCA/t-SNE 2B), **hierarchical visualization**, **dimensional stacking** (opsiyonel)
- Zaman serisi: `player_valuations` üzerinden seçili oyuncuların değer yörüngesi, yıla göre medyan değer
- Her grafiğe "ne gösteriyor / hangi yöntem / ne anlama geliyor" başlığı
- **Not:** Chernoff faces, stick figures, 3D cone trees gibi veriye uymayan yöntemleri sadece sayı artırmak için yapmıyoruz (ödev 12: ek puan vermiyor)

### Faz 3 – Benzerlik ve uzaklık (ödev 5.3) → *10 puan*
`03_benzerlik_ve_uzaklik`
- **Veri matrisi → uzaklık matrisi** (örneklem: 300 oyuncu, tabakalı; tam veri için bellek yetmez)
- Sayısal: Euclidean, Manhattan, Minkowski (p=3), **Supremum**; hepsi **elle** yazılır, scipy ile karşılaştırılır
- Kategorik: **Hamming**, **simple matching** (`foot`, `position`)
- İkili: **Jaccard**, simetrik/asimetrik ikili benzerlik (ör. `has_agent`, `has_caps`, `has_contract`, eksiklik bayrakları)
- **Kosinüs benzerliği** (sayısal özellik vektörleri)
- **Ordinal:** `age_group` veya değer dilimi (ordinal) için rank tabanlı uzaklık
- **Gower mesafesi:** Karışık tipli ana uzaklık (sayısal + kategorik + eksik değerli)
- Uygulama: "Bu oyuncuya en çok kim benziyor?" (örn. bilinen bir oyuncu için en yakın 5 komşu, her uzaklık ölçüsüyle ayrı ayrı), uzaklık matrisi heatmap'i, uzaklık tabanlı **olası aykırı değer** tespiti (ortalama k-NN uzaklığı)
- **Karşılaştırma:** Hangi ölçü hangi sorun için uygun? Gower neden karışık veride tercih edilir?

### Faz 4 – Veri problemleri denetimi (ödev 5.4 "Data Auditing") → *10 puan (veri seti niteliği)*
`04_veri_problemleri_denetimi`
Tek tabloda **problem envanteri** (sayı, yüzde, örnek, hangi yöntemle çözülecek):
| Problem | Kanıt (ön inceleme) | Çözüm yöntemi |
|---|---|---|
| Eksik hedef | 8.621 oyuncu | Modelden çıkarılır (zorunlu minimum, Deney I'de de) |
| Eksik özellikler | foot 5.893, boy 4.365, doğum ülkesi 5.885, milli takım 30.793+, sözleşme 18.569, menajer 23.296 | Mekanizma analizi (MCAR/MAR/MNAR), eksiklik bayrağı, doldurma karşılaştırması |
| Hatalı giriş | Boy min 17 cm, 13 oyuncu 150 altı/210 üstü | Mantık kuralı + IQR/Z-Score |
| Aşırı çarpık hedef | Çarpıklık ≈ 11,75; maks 200 milyon € | Log dönüşümü, aykırı değer yönetimi |
| Etiket olarak gömülü eksik | `position = "Missing"` (586) | NaN'a çevirme, `sub_position` ile tutarlılık |
| Tutarsız format | `net_transfer_record` metin (`+€5.90m`, `€-25.00m`), tarihler metin | Ayrıştırma, sayısal dönüşüm, birim standardizasyonu |
| Tutarsız/yetim anahtar | Oyuncuların ~%6'sında `current_club_id` kulüpler tablosunda yok | Entity identification, "kulüpsüz" kategorisi |
| Tamamen boş sütun | `clubs.total_market_value` | Atılır |
| Gereksiz özellik | url, image_url, player_code, isimler | Atılır |
| Fazlalık | `highest_market_value`, `position` ↔ `sub_position`, `current_club_id` ↔ `current_club_name` | Korelasyon/Cramér's V, sızıntı gerekçesiyle atılır |
| Çok kaynaklı veri | 3 tablo | Şema bütünleştirme |
| Farklı tipler | Sayısal, kategorik, tarih, metin | Encoding, dönüşüm |
| Yüksek kardinalite | 202 uyruk, 796 kulüp | Frekans/hedef encoding, gruplama |
| Dengesiz dağılım | foot, position | Raporlanır; regresyonda etkisi tartışılır |
| Tekrarlanan kayıt | Çok az (1 aday) | **Dürüstçe** raporlanır: veri seti tekrardan neredeyse arınmış |
| Tutarlılık (valuations ↔ players) | Kontrol edilecek | Son değerleme = `players.market_value`? |

Bu fazdaki her sayı notebook çıktısıyla desteklenir; tabloya tahmini sayı yazılmaz.

### Faz 5 – Deney I (baseline) (ödev 6.1) → *Model/deney 10 puan*
`05_deney1_baseline`
1. Ham tabloların birleştirilmesi (yalnızca anahtar eşleştirme, temizlik yok)
2. **Split:** hedefi dolu satırlar üzerinde tabakalı %80/%20, `train_ids/test_ids` kaydedilir
3. **Zorunlu minimum düzenleme** (sunumda madde madde yazılır):
   - Hedefi boş satırlar çıkarılır
   - Yalnızca doğrudan sayısal sütunlar kullanılır (boy, milli takım maç/gol, kulüp sayısal sütunları…)
   - OLS NaN kabul etmediği için kalan boşluklar **sabit 0** ile doldurulur (istatistik öğrenmeyen en zayıf seçenek)
4. OLS eğitilir; MAE/MSE/RMSE/R² (test ve eğitim), eğitim süresi
5. **Baseline-b (ek):** Eksik satırları silerek eğitim; **yalnızca ortak test gözlemleri** üzerinde değerlendirme (adil karşılaştırma)
6. Artık grafikleri, gerçek-tahmin grafiği

> Not: "Sabit 0 ile doldurma" kararını bu fazda veriye bakıp netleştiririz. Kural: Deney I ve II aynı test gözlemlerini kullanmalı.

### Faz 6 – Temizleme ve bütünleştirme (ödev 5.4, 5.5) → *ön işleme 30 puanın bir parçası*
`06_temizleme_ve_butunlestirme`
- **Bütünleştirme:** `players ⟕ clubs` (şema bütünleştirme, anahtar eşleştirme, eşleşmeyen kayıtlar için strateji), birim/format standardizasyonu (`net_transfer_record` → euro sayısı)
- **Çelişki giderme:** valuations ↔ players tutarlılığı, `position` ↔ `sub_position`
- **Temizleme:** hatalı boy → NaN (mantık kuralı), `"Missing"` → NaN, tip dönüşümleri, tekrar kontrolü
- **Eksik değer:** kayıt silme · sabit · ortalama · **medyan** · **mod** · **tahmin tabanlı (KNN / regresyon imputer)**, hepsi **yalnızca eğitimde fit**; karşılaştırma tablosu + eksiklik bayrakları
- **Aykırı değer:** IQR, Z-Score, **kümeleme tabanlı** (ör. DBSCAN/KMeans uzaklığı), uzaklık tabanlı (Faz 3); eşikler eğitimden hesaplanır; test seti **silinmez** (kırpma/winsorize eşiği eğitimden alınır)
- **Düzleştirme:** `player_valuations` zaman serisinde bin ortalamasıyla ve regresyonla düzleştirme (örnek gösterim)
- **Fazlalık analizi:** korelasyon/kovaryans, Cramér's V, VIF

### Faz 7 – Dönüşüm, normalizasyon, ayrıklaştırma (ödev 5.6, 5.7)
`07_donusum_normalizasyon_ayriklastirma`
- **Feature generation:** yaş (referans tarihe göre), sözleşmeye kalan süre, milli takım maç başına gol, kulüp düzeyi özellikleri (lig, kadro yaşı, yabancı oranı), pozisyon bazında boy z-skoru
- **Encoding:** one-hot (pozisyon, ayak), sıralı (ordinal), **frekans/hedef encoding** (uyruk, lig; hedef encoding yalnızca eğitim içi CV ile)
- **Hedef dönüşümü:** log1p (karşılaştırma: Box-Cox / Yeo-Johnson)
- **Normalizasyon karşılaştırması:** Min-Max · Z-Score · Decimal Scaling · MAD-standardizasyon (tahmin değişmez beklentisi + neden)
- **Ayrıklaştırma:** equal-width · equal-frequency · decision-tree tabanlı · ChiMerge · histogram/kümeleme tabanlı; **bin ortalaması / medyanı / sınırı ile düzleştirme**
- **Kavram hiyerarşisi:** `sub_position → position`, `lig → ülke`

### Faz 8 – İndirgeme, özellik seçimi, PCA (ödev 5.8, 5.9)
`08_indirgeme_ozellik_secimi_pca`
- **Veri indirgeme:** SRSWOR/SRSWR, **tabakalı örnekleme**, küme örnekleme, histogram analizi, kümeleme tabanlı indirgeme; **veri küpü/roll-up/drill-down** (`player_valuations`: yıl → ay → gün); başlangıç-sonuç boyutu, indirgeme oranı, bilgi kaybı tablosu (ödev 5.8 şartı)
- **Özellik seçimi:** filtre (f_regression, mutual information, korelasyon eşiği) · **forward / backward** (OLS ile) · birleşik · fazlalık/ilgisiz özellik çıkarma
- **PCA:** eğitimde fit, açıklanan varyans eğrisi, bileşen sayısı seçimi, öncesi/sonrası görselleştirme (ayrıca PCA'nın OLS yorumlanabilirliğine etkisi)
- **Not:** Branch & Bound üstel karmaşıklıkta olduğu ve bu veride anlamlı olmadığı için uygulanmaz, **gerekçesi sunumda söylenir**

### Faz 9 – Deney II (ödev 6.2) → *Model/deney 10 puan*
`09_deney2_tam_pipeline`
- **Tek bir sızıntısız `sklearn.Pipeline`** (ColumnTransformer + imputer + encoder + scaler + seçici + OLS), eğitimde fit, testte transform
- Konfigürasyon seçimi: **eğitimde 5-katlı CV** ile (test setine bakılmaz)
- Aynı split, aynı metrikler, aynı model ayarı → test sonuçları
- **İşlenmiş veri seti** `data/processed/` altına kaydedilir (teslim şartı)
- Veri kalitesi tablosu (ödev 8): kayıt sayısı, özellik sayısı, eksik değer, tekrar, aykırı değer, veri boyutu (önce/sonra) ve **her değişikliğin hangi yöntemden geldiği**
- Yeniden analiz ve yeniden görselleştirme (histogram, boxplot, korelasyon heatmap, PCA scatter, aynı fonksiyonlarla)

### Faz 10 – Ablation ve ek deneyler (ödev 10) → *yüksek puan göstergesi*
`10_ablation_ve_ek_deneyler`

**A. Kümülatif ablation (ödevdeki 1→6 tablosu gibi)**
| ID | Eklenen adım |
|---|---|
| E0 | Ham veri (Deney I) |
| E1 | + Temizleme (hatalı değerler, "Missing", tipler) |
| E2 | + Eksik değer doldurma (+ eksiklik bayrakları) |
| E3 | + Encoding ve feature generation |
| E4 | + Hedef log dönüşümü |
| E5 | + Aykırı değer yönetimi |
| E6 | + Ölçekleme |
| E7 | + Ayrıklaştırma (yaş vb.) |
| E8 | + Özellik seçimi |
| E9 | + PCA |
| E10 | Seçilen final pipeline (Deney II) |

**B. Tek tek katkı:** Her adım yalnızca baseline'a eklenerek (one-at-a-time) ve tam pipeline'dan **tek tek çıkarılarak** (leave-one-out) ölçülür. Adım sıralaması etkisini görmek için.

**C. Alternatif yöntem karşılaştırmaları**
- Doldurma: ortalama / medyan / mod / KNN / regresyon tabanlı
- Aykırı değer: IQR / Z-Score / kümeleme tabanlı / winsorize
- Ölçekleme: Min-Max / Z-Score / Decimal / MAD (beklenti: OLS tahmini değişmez, **bunun nedenini** açıklarız)
- Uzaklık: Euclidean / Manhattan / Minkowski, KNN imputer ve aykırı değer tespitinde
- Binning: equal-width / equal-frequency / tree / ChiMerge
- Özellik seçimi: filtre / forward / backward
- İndirgeme: örnekleme oranı (%10 … %100) vs RMSE ve süre
- Dönüşüm: log / Box-Cox / Yeo-Johnson

**D. OLS tanıları (önce/sonra):** Artık normalliği (Q-Q), heteroskedastisite (Breusch-Pagan), VIF, Cook's distance

**E. İstatistiksel güven:** 5-katlı CV ortalama±std; (opsiyonel) bootstrap ile test metriği güven aralığı

### Faz 11 – Karşılaştırma ve sonuçlar (ödev 7, 8, 9)
`11_karsilastirma_ve_sonuc`
- Deney I ↔ II tablosu (metrikler + süre), veri kalitesi tablosu
- Grafikler: metrik çubukları, gerçek-vs-tahmin, artık dağılımı, ablation basamak grafiği, boxplot/histogram önce-sonra, korelasyon heatmap önce-sonra, PCA önce-sonra, eğitim süresi
- **Bilimsel yorum:** Performans neden arttı/azaldı/değişmedi? (Ödev 15: artmak zorunda değil ama gerekçe şart)

### Faz 12 – Sunum, rapor, teslim paketi
- PPTX (aşağıda slayt planı), kod parçacıkları, soru-cevap hazırlığı
- README, `requirements.txt`, orijinal ve işlenmiş veri, kaynak linki, tüm çıktılar
- Son kontrol: temiz ortamda Restart & Run All

---

## 4. Yöntem kapsama matrisi (ödev §5'e karşılık)

**Uygulayacağız:** 5.1'in tamamı · 5.2 temel hepsi + veriye uyan ileri yöntemler · 5.3'ün büyük kısmı (Gower dahil) · 5.4–5.9'un veriye uyan yöntemleri (yukarıdaki fazlar).
**Uygulamayacağız (gerekçeyle):** Chernoff faces, stick figures, 3D cone trees, Branch & Bound; wavelet/lossy compression gibi bu problemde anlamlı olmayan yöntemler. *Opsiyonel:* `player_valuations` zaman serisinde DWT ile veri indirgeme gösterimi, zamanımız kalırsa.
Gerekçe: Ödev, veriye uygun olmayan yöntemlerin sayı artırmak için uygulanmasına ek puan vermiyor.

---

## 5. "Kodda nasıl hesapladınız?" stratejisi

Hocanın kod sorularına hazır olmak için iki katman:

1. **Elle yazılmış + doğrulanmış hesaplar:** Temel formüller `numpy` ile yazılır ve kütüphane sonucuyla karşılaştırılır. Notebook'ta bu görünür, sunumda **8–12 satırlık parçacık** olarak gösterilir.
2. **Slayt eki ("Kod Parçacıkları"):** Aşağıdaki 15 parçacık sunumda ek slayt olarak tutulur (yedek slaytlar); soru gelince doğrudan açılır.

| # | Parçacık |
|---|---|
| 1 | Ortalama / kırpılmış ortalama / ağırlıklı ortalama |
| 2 | IQR ile aykırı değer |
| 3 | Z-Score ile aykırı değer |
| 4 | Çarpıklık (elle) |
| 5 | Cramér's V |
| 6 | Euclidean / Manhattan / Minkowski / Supremum |
| 7 | Gower mesafesi |
| 8 | Kosinüs benzerliği |
| 9 | Min-Max / Z-Score / Decimal Scaling |
| 10 | Equal-width / equal-frequency binning + bin ortalamasıyla düzleştirme |
| 11 | PCA (kovaryans → özdeğer → açıklanan varyans) |
| 12 | Sızıntısız pipeline: `fit` yalnızca train |
| 13 | OLS kapalı form: β = (XᵀX)⁻¹Xᵀy |
| 14 | MAE / RMSE / R² (elle) |
| 15 | Tabakalı train/test ayrımı |

Her notebook'ta ilgili hücreler `# [SUNUM]` etiketiyle işaretlenir; slayta bunlar alınır.

**Soru-cevap hazırlığı (`soru_cevap_hazirlik.md`):** Her algoritma/yöntem için "ne yapar / neden seçtik / parametreleri ne / sonuç ne anlama geliyor" (örnek: OLS varsayımları nelerdir? VIF nedir? Neden log aldık? Neden scaling OLS'i değiştirmiyor? PCA yorumlanabilirliği neden azaltır? Veri sızıntısı nedir, nerede önledin?).

---

## 6. Sunum planı (≈ 30 ana slayt + yedek slaytlar)

Ödev 11'in 17 başlığına birebir uyar.

| Slayt | İçerik | Ödev başlığı |
|---|---|---|
| 1 | Başlık, öğrenci bilgisi | 1 |
| 2 | Problem ve amaç | 2 |
| 3–4 | Veri seti kaynağı, tablolar, genel özellikler | 3 |
| 5–6 | Veri problemleri envanteri (tek tablo + örnekler) | 4 |
| 7–9 | İstatistik yöntemleri ve bulgular | 5 |
| 10–13 | Görselleştirme (öncesi) | 6 |
| 14–16 | Benzerlik/uzaklık ölçümleri, Gower, komşu analizi | 7 |
| 17 | Problem ve algoritma (OLS, varsayımlar, neden seçtik) | 8 |
| 18 | Deney protokolü (split, metrikler, sızıntı önlemi) + akış şeması | 8 |
| 19 | Deney I sonuçları | 9 |
| 20–22 | Uygulanan ön işleme yöntemleri (akış şeması + yöntem tablosu) | 10 |
| 23 | Her yöntemin etkisi (ablation grafiği) | 11 |
| 24 | Deney II sonuçları + veri kalitesi tablosu | 12 |
| 25–26 | Deney I vs II karşılaştırma tabloları ve grafikler | 13 |
| 27–28 | Ek deneyler (alternatif yöntem karşılaştırmaları) | 14 |
| 29 | Önemli kod bölümleri (genel akış) | 15 |
| 30 | Sonuçlar ve değerlendirme, sınırlılıklar | 16 |
| 31 | Kaynakça | 17 |
| Yedek | 15 kod parçacığı, ek grafikler, OLS tanıları | – |

Her grafik slaytında üç satır: **ne gösteriyor / hangi yöntem / ne anlama geliyor** (ödev 9 şartı).

---

## 7. Dikkat noktaları

1. **Test seti kutsaldır.** Aykırı değer eşiği, doldurma değeri, scaler, seçilen özellikler, PCA yalnızca eğitimden; test yalnızca transform.
2. **Deney I ile II aynı test gözlemlerini kullanır** (aynı `test_ids.csv`).
3. **Metrik ölçeği her zaman euro.** Log dönüşümü yalnızca eğitim ve modelleme içindir.
4. **Veri kalitesi iyileşirken performans düşebilir.** Bu bir başarısızlık değil; nedeniyle birlikte raporlanır.
5. **Kayıt/özellik sayısının azalması tek başına başarı değil** (ödev 8). Etkisi performansla birlikte yorumlanır.
6. **Sayıları tahmin etmeyiz.** Sunumdaki her sayı, notebook çıktısından gelir.
7. **Hazır kod çalıştırmak yetmez.** Her notebook sonunda "Bu notebook'ta ne yaptım" özeti (sen yazarsın, ben yönlendiririm).

---

## 8. Riskler

| Risk | Önlem |
|---|---|
| Başka öğrenci aynı veri setini seçer | Hocaya **erken** bildirim; özgünlüğü hedef + birleşim + feature generation ile koru |
| Veri "fazla temiz" bulunur | Faz 4'te dürüst envanter; zengin eksik/aykırı/format/çok kaynak problemleri ve ablation ile derinlik |
| OLS ölçeklemeye duyarsız → "etkisi yok" sonucu | Bu bir bulgudur; nedeni açıklanır. Ağırlığı temizleme, log, aykırı, kodlama, seçim, PCA'ya veririz |
| Bellek/süre (656 bin satır valuations) | Örneklem + gerektiğinde `parquet`/dtype küçültme |
| Sızıntı hatası | Her faz sonunda sızıntı kontrol listesi (fit yalnızca train) |
| Sınıfta kod çalışmaz | Temiz ortamda "Restart & Run All" testi, `requirements.txt` sürüm sabitleme |

---

## 9. Açık sorular (sen yanıtla)

1. **Teslim/sunum tarihi** ne zaman? (Zaman planını ona göre sıkıştırırım.)
2. **Sunum süresi** kaç dakika? (Slayt sayısını ayarlarım.)
3. **Python sürümü** ve Jupyter mı VS Code notebook mu kullanacaksın?
4. **Repo** private mı public mı? (Bağlantı yöntemini ona göre kuracağım.)
5. Hocadan **onay** geldi mi? (Gelmeden Faz 5'ten sonrasına geçmeyelim; Faz 0–4 onaydan bağımsız ilerleyebilir.)

---

## Değişiklik notları (uygulama sırasında alınan kararlar)

- `src/dm/io.py` yerine **`loader.py`** kullanıldı (Python'un standart `io` modülüyle karışmasın diye).
- **Eğitim/test ayrımı Faz 5 yerine Faz 0'da (notebook 00)** yapılıyor; böylece tüm istatistik/görselleştirme analizleri yalnızca eğitim verisi üzerinde yapılabiliyor ve test seti baştan gizli kalıyor.
- Notebook 01'de tüm istatistikler eğitim verisi üzerinde; veri seti boyutları ve genel tablolar tam veri üzerinden raporlanıyor.
- Notebook 05'te Deney I için **zorunlu minimum özellik kümesi** `src/dm/config.py` içindeki `BASELINE_FEATURES` listesidir (11 sayısal ölçüm sütunu); eksikler sabit 0 ile doldurulur.
- Notebook 04 ön işleme öncesi veri kalitesi tablosunu `results/tables/04_veri_kalitesi_once.csv` olarak kaydeder; Faz 9'da aynı ölçütler sonrası için hesaplanıp karşılaştırılır.
- Deney I (baseline) sonuçları: `results/metrics/E0_deney1_baseline.json` (test R² = 0,189; RMSE = 5,46 milyon €).
