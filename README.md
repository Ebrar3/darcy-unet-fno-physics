# Darcy Akışı Vekil Modellerinde Fizik Bilgili Eğitim: U-Net ve FNO Karşılaştırması

İki boyutlu durağan Darcy akışı denkleminde (`-∇·(a(x)∇u(x)) = β`, `β = 1,0`, PDEBench `128×128`) az veri koşullarında (`N ∈ {100, 500, 1000}`) fizik bilgili kayıp fonksiyonunun (`L_veri + λ·L_fizik`) uzaysal evrişim tabanlı **2B U-Net** ve frekans tabanlı **2B FNO** (ek analiz olarak **hibrit U-FNO**) mimarileri üzerindeki etkisini inceleyen araştırma projesi kod deposu.

## Depo Yapısı

```text
darcy-unet-fno-physics/
├── src/
│   └── darcy_cozucu.py        # 5 noktalı harmonik ortalamalı FDM referans çözücü ve sentetik HDF5 üreticisi
├── notebooks/
│   └── darcy_test.ipynb       # Google Colab (T4 GPU) üzerinde PDEBench β = 1,0 ön çalışma defteri
├── figures/
│   ├── ornekler.png           # Veri seti giriş geçirgenlik (a) ve çıkış basınç (u) örnekleri
│   ├── egitim_egrisi.png      # 60 epoch ön eğitim bağıl L₂ hata eğrileri
│   └── tahminler.png          # Test örneği üzerinde FNO ve U-Net tahmin/hata haritaları
├── requirements.txt
└── README.md
```

## Ön Çalışma Bulguları (Altyapı Doğrulaması)

Ön testler, Google Colab NVIDIA T4 GPU ortamında PDEBench `β = 1,0` alt kümesiyle (1.000 eğitim örneği, 60 epoch) çalıştırılmıştır. Ön testte U-Net ~117 bin, FNO ise ~357 bin parametreye sahiptir; ana deneylerde her iki model ~350 bin parametre ve en fazla 200 epoch ile eşitlenerek, hız ölçümleri aynı donanımda tekrarlanacaktır.

| Yöntem / Model | Test Hatası (64×64) | Sıfır-Atışlı Aktarım (64×64 → 128×128) | Tek Örnek Süresi (128×128) |
| :--- | :---: | :---: | :---: |
| Klasik 5-Noktalı FDM | Referans | Referans | 77,5 ms (CPU) |
| 2B FNO (~357 bin param.) | %4,67 | %5,45 | 4,08 ms (GPU, ~19×) |
| 2B U-Net (~117 bin param.) | %17,51 | %70,88 | 0,82 ms (GPU, ~94×) |

![Örnek giriş ve çıkış haritaları](figures/ornekler.png)

![Eğitim bağıl hata eğrileri](figures/egitim_egrisi.png)

![FNO ve U-Net tahmin ve mutlak fark haritaları](figures/tahminler.png)

## Hızlı Başlangıç

```bash
pip install -r requirements.txt
python src/darcy_cozucu.py
```

- `src/darcy_cozucu.py`: Sentetik PDEBench uyumlu HDF5 dosyası üretir ve 5 noktalı harmonik ortalamalı Sonlu Farklar (FDM) çözücüsünün CPU süresini ölçer.
- `notebooks/darcy_test.ipynb`: Google Colab T4 GPU üzerinde resmi PDEBench `2D_DarcyFlow_beta1.0_Train.hdf5` verisini indirip U-Net ve FNO karşılaştırmasını çalıştırır.

## Proje Durumu (İş Paketleri)

- [x] Ön çalışma ve referans FDM çözücü doğrulaması
- [ ] **İP1–İP2:** Eşit kapasiteli (~350B param) salt veri odaklı eğitimler (`N ∈ {100, 500, 1000, 5000}`)
- [ ] **İP3:** Akı formunda fizik bilgili eğitim ve model başına `λ` optimizasyonu
- [ ] **İP4:** `64×64 → 128×128` çözünürlük aktarımı ve keskin sınır hatası analizi (hibrit U-FNO dahil)
- [ ] **İP5:** Çoklu başlangıç (`seed ∈ {0, 1, 2}`) ve Holm düzeltmeli eşleştirilmiş Wilcoxon analizi
