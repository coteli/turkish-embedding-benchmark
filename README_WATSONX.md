# Türkçe Embedding Benchmark v4 — Kurulum ve Çalıştırma Rehberi (MacBook M2 & watsonx.ai)

Bu çalışma, **SGK Fatura İnceleme Usul ve Esasları (`fiue.pdf`, 16 sayfa)** ile **SGK Sağlık Uygulama Tebliği (`sut.pdf`, 258 sayfa)** birleşik mevzuat korpusu (toplam **274 sayfa, 455 bölüm/madde**) üzerinde 6 embedding modelini ve **BM25 / Hibrit (RRF)** aramayı tek bir taşınabilir notebook (**`turkish_embedding_benchmark_v4.ipynb`**) içinde karşılaştırır:

| Model Anahtarı | Hugging Face ID | Parametre | Doğal Boyut (MRL) | Max Token | Özel Not |
|---|---|---:|---:|---:|---|
| `e5-large` | `intfloat/multilingual-e5-large` | ~560M | 1024 | 512 | `query:` / `passage:` öneki |
| `bge-m3` | `BAAI/bge-m3` | ~568M | 1024 | 8.192 | Öneksiz kullanım, 8K çok dilli uzun bağlam (MIT) |
| `embeddinggemma-2` | `google/embeddinggemma-2` | ~270M (text) | 768 (512/256/128) | 8.192 | `vision_config=None, audio_config=None`, FP16 yasak (BF16/FP32), **gated** |
| `nomic-v2` | `nomic-ai/nomic-embed-text-v2-moe` | ~475M (~305M aktif) | 768 (256) | 512 | `trust_remote_code=True`, `einops` gerekli, offline `auto_map` yerelleştirmeli |
| `bilge-1b` | `BILGEM-AI/Bilge-embedding-1B` | ~1.3B | 2048 | 8.192* | Türkçe odaklı (TÜBİTAK BİLGEM), `trust_remote_code=True`, **gated** |
| `qwen3-4b` | `Qwen/Qwen3-Embedding-4B` | ~4B | 2560 (1024/768/512/256) | 32.768 | Görev yönergeli (`Instruct:`), `padding_side="left"`, 32K bağlam (Apache 2.0) |

*\*Bilge-embedding-1B mimarisi 8.192 token destekler; kontrastif eğitim 2.048 token'a kadar optimize edilmiştir.*

---

## 1. Tek Dosyalık Mimari ve Gereken Girdiler

`turkish_embedding_benchmark_v4.ipynb` dışarıdan hiçbir yardımcı Python betiğine veya harici JSON soru dosyasına ihtiyaç duymaz (200 soruluk `dev/test` veri seti, 30 dereceli STS çifti ve 8 Türkçe tokenizer vitrin cümlesi doğrudan notebook içine gömülüdür).

Çalışma zamanında gereken dosyalar yalnızca şunlardır:
1. `fiue.pdf`
2. `sut.pdf`
3. 6 model ağırlığı (yerelde `./models/<model_klasoru>` veya çevrimiçi HF önbelleği; watsonx.ai üzerinde Data Asset `.zip` paketleri).

---

## 2. watsonx.ai On-Premise Runtime (`1g.18gb` MIG GPU)

Notebook modelleri **sıralı** olarak yükler; her model bitiminde GPU VRAM / sistem RAM'i ve `/tmp/models_benchmark_v4/<model>` klasörünü otomatik temizler.

| Kaynak | Minimum Güvenli | Önerilen (İdeal) | Gerekçe |
|---|---|---|---|
| **GPU** | `1g.18gb` (16–18 GB VRAM) | `1g.18gb` (BF16 destekli) | En büyük model (`Qwen3-Embedding-4B`) BF16'da ~8,5–9,5 GB VRAM kullanır. |
| **CPU** | 4 vCPU | 4–8 vCPU | 274 sayfa PDF ayrıştırma, BM25, ZIP açma ve istatistik testleri için. |
| **RAM** | 16 GB | **24 GB veya 32 GB** | 4B ağırlıkların diskten RAM'e okunup GPU'ya aktarımı sırasında OOM riskini önler. |
| **Ephemeral `/tmp`** | 10 GB | 16+ GB | `CLEANUP_TMP_AFTER_MODEL = True` ayarıyla aynı anda yalnızca 1 model açılır (~7,7 GB maks.). |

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
2. `bge-m3.zip` *(Not: HF deposunu paketlerken `onnx/` ve `imgs/` klasörlerini hariç tutmak ZIP boyutunu ~4,3 GB yerine ~2,1 GB'da tutar)*
3. `embeddinggemma-2.zip`
4. `nomic-embed-text-v2-moe.zip`
5. `bilge-embedding-1b.zip`
6. `qwen3-embedding-4b.zip`
7. `fiue.pdf`
8. `sut.pdf`

Ardından `turkish_embedding_benchmark_v4.ipynb` dosyasını projeye aktarın ve **hiçbir parametreyi değiştirmeden** çalıştırın:
- Notebook `ibm_watson_studio_lib` ortamını otomatik algılar (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
- Hem Project Mount (`wslib.mount`) hem Data Asset indirme (`wslib.download_file`) modlarını destekler.
- Tüm çıktıları `results_v4_wx/` klasörüne yazar ve çalışma sonunda kendi kendine yeten **`yonetici_ozeti.html`** (tüm grafikler base64 gömülü, tek dosya olarak indirilip her tarayıcıda açılabilir) ile **`results_v4_wx_bundle.zip`** arşivini proje Data Asset'i olarak kaydeder.

---

## 3. Yerel (MacBook M2 16GB) Çalıştırma

```bash
cd /Users/avsarcoteli/Documents/embedding
source .venv/bin/activate

jupyter lab turkish_embedding_benchmark_v4.ipynb
```
- Hızlı duman testi (~5 dk) için Hücre 1'de `RUN_MODE = "quick"` seçilebilir; tam koşu için varsayılan `RUN_MODE = "full"` kullanılır.
- Yerel tam koşu çıktıları `results_v4/` klasörüne kaydedilir (`yonetici_ozeti.html`, `yonetici_ozeti.md`, 12 PNG grafik, 16 CSV tablosu (`reranker_uretim_siralamasi.csv`, `reranker_aday_havuzu_top20.csv` dahil) ve `run_manifest.json`).

---

## 4. 2. Aşama Reranker Benchmark v1 (`turkish_reranker_benchmark_v1.ipynb`)

Yerli **`Bilge-Embedding-1B (TÜBİTAK) + Okapi BM25 (Hibrit RRF)`** 1. aşama aday üreticisi üzerinde 3 açık kaynak çok dilli Reranker modelini (**`BAAI/bge-reranker-v2-m3`**, **`Qwen/Qwen3-Reranker-0.6B`**, **`Qwen/Qwen3-Reranker-4B`**) karşılaştırır.

### Hedef Donanım (`1× MIG 1g.18gb + 4 vCPU + 32 GB RAM`) Optimizasyonları
- **4 vCPU Thread Kilidi:** Konteyner `cgroup` CPU kotasını algılar; `TOKENIZERS_PARALLELISM=false`, `OMP/MKL/RAYON_NUM_THREADS=4` ve `torch.set_num_threads(4)` ile 128+ fiziksel sunucu çekirdeğinden kaynaklanan CFS kilitlenmesini engeller.
- **32 GB RAM Koruması:** `/tmp` RAM tabanlı (`tmpfs`) ise model ZIP'lerini otomatik disk tabanlı çalışma klasörüne açar; `low_cpu_mem_usage=True` + model bitiminde `libc.malloc_trim(0)` ile pod RAM tüketimini düşük tutar.
- **`logits_to_keep=1` + Canlı İlerleme:** Qwen3-Reranker modellerinde yalnızca son token lojiti hesaplanır (`use_cache=False`); her 10 saniyede bir canlı hız, kalan süre (ETA), GPU VRAM ve Pod RAM çıktısı basılır.

### Gerekli watsonx.ai Data Asset Dosyaları
1. `fiue.pdf`
2. `sut.pdf`
3. `bilge-embedding-1b.zip`
4. `bge-reranker-v2-m3.zip` *(Not: `onnx/` klasörü hariç paketlenebilir)*
5. `qwen3-reranker-0.6b.zip`
6. `qwen3-reranker-4b.zip`

Çıktılar `results_reranker_v1_wx/` klasörüne ve proje Data Asset'ine (`yonetici_ozeti.html` + `results_reranker_v1_wx_bundle.zip`) otomatik kaydedilir.
