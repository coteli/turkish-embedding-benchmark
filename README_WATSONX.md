# Türkçe Embedding Benchmark v3 — Kurulum ve Çalıştırma Rehberi (MacBook M2 & watsonx.ai)

Bu çalışma, **SGK Fatura İnceleme Usul ve Esasları (`fiue.pdf`, 16 sayfa)** ile **SGK Sağlık Uygulama Tebliği (`sut.pdf`, 258 sayfa)** birleşik mevzuat korpusu (toplam **274 sayfa, 455 bölüm/madde**) üzerinde 4 embedding modelini ve **BM25 / Hibrit (RRF)** aramayı tek bir taşınabilir notebook (**`turkish_embedding_benchmark_v3.ipynb`**) içinde karşılaştırır:

| Model Anahtarı | Hugging Face ID | Parametre | Doğal Boyut (MRL) | Max Token | Özel Not |
|---|---|---:|---:|---:|---|
| `e5-large` | `intfloat/multilingual-e5-large` | ~560M | 1024 | 512 | `query:` / `passage:` öneki |
| `embeddinggemma-2` | `google/embeddinggemma-2` | ~270M (text) | 768 (512/256/128) | 8.192 | `vision_config=None, audio_config=None`, FP16 yasak (BF16/FP32), **gated** |
| `nomic-v2` | `nomic-ai/nomic-embed-text-v2-moe` | ~475M (~305M aktif) | 768 (256) | 512 | `trust_remote_code=True`, `einops` gerekli, offline `auto_map` yerelleştirmeli |
| `bilge-1b` | `BILGEM-AI/Bilge-embedding-1B` | ~1.3B | 2048 | 8.192* | Türkçe odaklı (TÜBİTAK BİLGEM), `trust_remote_code=True`, **gated** |

*\*Bilge-embedding-1B mimarisi 8.192 token destekler; kontrastif eğitim 2.048 token'a kadar optimize edilmiştir.*

---

## 1. Tek Dosyalık Mimari ve Gereken Girdiler

`turkish_embedding_benchmark_v3.ipynb` dışarıdan hiçbir yardımcı Python betiğine veya harici JSON soru dosyasına ihtiyaç duymaz (200 soruluk `dev/test` veri seti, 30 dereceli STS çifti ve 8 Türkçe tokenizer vitrin cümlesi doğrudan notebook içine gömülüdür).

Çalışma zamanında gereken dosyalar yalnızca şunlardır:
1. `fiue.pdf`
2. `sut.pdf`
3. 4 model ağırlığı (yerelde `./models/<model_klasoru>` veya çevrimiçi HF önbelleği; watsonx.ai üzerinde Data Asset `.zip` paketleri).

---

## 2. watsonx.ai On-Premise Runtime (`1g.18gb` MIG GPU)

Notebook modelleri **sıralı** olarak yükler; her model bitiminde GPU VRAM / sistem RAM'i ve `/tmp/models_benchmark_v3/<model>` klasörünü otomatik temizler.

| Kaynak | Minimum Güvenli | Önerilen (İdeal) | Gerekçe |
|---|---|---|---|
| **GPU** | `1g.18gb` (18 GB VRAM) | `1g.18gb` (BF16 destekli) | En büyük model (`Bilge-embedding-1B`) BF16'da ~5 GB VRAM kullanır. |
| **CPU** | 4 vCPU | 4–8 vCPU | 274 sayfa PDF ayrıştırma, BM25, ZIP açma ve bootstrap testleri için. |
| **RAM** | 16 GB | **24 GB veya 32 GB** | 1.3B ağırlıkların diskten RAM'e okunup GPU'ya aktarımı sırasında OOM riskini önler. |
| **Ephemeral `/tmp`** | 8 GB | 15+ GB | `CLEANUP_TMP_AFTER_MODEL = True` ayarıyla aynı anda yalnızca 1 model açılır. |

### Gerekli Python Paketleri (Air-Gapped Ortam İçin)
Notebook başındaki bağımlılık hücresi paketler kuruluysa hiçbir ağ isteği yapmaz. Kurum içi runtime'da şu paketler bulunmalıdır:
```text
sentence-transformers>=6.1.0
transformers>=5.18.0
torchvision
einops
pypdf
pandas
numpy
matplotlib
psutil
```

### watsonx.ai Project > Assets Bölümüne Yüklenecek Data Asset'ler
1. `multilingual-e5-large.zip`
2. `embeddinggemma-2.zip`
3. `nomic-embed-text-v2-moe.zip`
4. `bilge-embedding-1b.zip`
5. `fiue.pdf`
6. `sut.pdf`

Ardından `turkish_embedding_benchmark_v3.ipynb` dosyasını projeye aktarın ve **hiçbir parametreyi değiştirmeden** çalıştırın:
- Notebook `ibm_watson_studio_lib` ortamını otomatik algılar (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
- Hem Project Mount (`wslib.mount`) hem Data Asset indirme (`wslib.download_file`) modlarını destekler.
- Tüm çıktıları `results_v3_wx/` klasörüne yazar ve çalışma sonunda kendi kendine yeten **`yonetici_ozeti.html`** (tüm grafikler base64 gömülü, tek dosya olarak indirilip her tarayıcıda açılabilir) ile **`results_v3_wx_bundle.zip`** arşivini proje Data Asset'i olarak kaydeder.

---

## 3. Yerel (MacBook M2 16GB) Çalıştırma

```bash
cd /Users/avsarcoteli/Documents/embedding
source .venv/bin/activate

jupyter lab turkish_embedding_benchmark_v3.ipynb
```
- Hızlı duman testi (~5 dk) için Hücre 1'de `RUN_MODE = "quick"` seçilebilir; tam koşu için varsayılan `RUN_MODE = "full"` kullanılır.
- Yerel tam koşu çıktıları `results_v3/` klasörüne kaydedilir (`yonetici_ozeti.html`, `yonetici_ozeti.md`, 11 PNG grafik, 14 CSV tablosu ve `run_manifest.json`).
