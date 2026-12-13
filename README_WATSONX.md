# Türkçe Embedding Benchmark — Kurulum ve Çalıştırma Rehberi (MacBook M2 & watsonx.ai)

Bu çalışma, **SGK Fatura İnceleme Usul ve Esasları (`fiue.pdf`)** dokümanı ve genel Türkçe testleri üzerinde 4 embedding modelini karşılaştırır:

| Model Anahtarı | Hugging Face ID | Parametre | Doğal Boyut | Max Token | Özel Not |
|---|---|---:|---:|---:|---|
| `e5-large` | `intfloat/multilingual-e5-large` | ~560M | 1024 | 512 | `query:` / `passage:` öneki |
| `embeddinggemma-2` | `google/embeddinggemma-2` | ~270M (text) | 768 | 8.192 | `vision_config=None, audio_config=None`, FP16 yasak (BF16/FP32), **gated** |
| `nomic-v2` | `nomic-ai/nomic-embed-text-v2-moe` | ~475M (~305M aktif) | 768 | 512 | `trust_remote_code=True`, `einops` gerekli |
| `bilge-1b` | `BILGEM-AI/Bilge-embedding-1B` | ~1B | 2048 | 8.192* | Türkçe odaklı (TÜBİTAK BİLGEM), `trust_remote_code=True`, **gated** |

*\*Bilge-embedding-1B mimarisi 8.192 token destekler; kontrastif eğitim 2.048 token'a kadar optimize edilmiştir.*

---

## 1. watsonx.ai On-Premise Runtime Önerisi (`1g.18gb` MIG GPU)

Notebook modelleri **sıralı** olarak yükler, her model bitiminde GPU VRAM / sistem RAM'i ve (isteğe bağlı) `/tmp/models/<model>` klasörünü temizler.

| Kaynak | Minimum Güvenli | Önerilen (İdeal) | Gerekçe |
|---|---|---|---|
| **GPU** | `1g.18gb` (18 GB VRAM) | `1g.18gb` (BF16 destekli) | En büyük model (`Bilge-embedding-1B`) BF16'da ~4–6 GB VRAM kullanır. |
| **CPU** | 4 vCPU | 4–8 vCPU | PDF ayrıştırma, ZIP açma ve tokenizer paralelliği için. |
| **RAM** | 16 GB | **24 GB veya 32 GB** | 1B ağırlıkların diskten RAM'e okunup GPU'ya aktarımı sırasında OOM riskini sıfırlar. |
| **Ephemeral `/tmp`** | 8 GB | 15+ GB | `CLEANUP_TMP_AFTER_MODEL = True` ayarıyla tek seferde yalnızca 1 model açılır (~4 GB). |

### Gerekli Python Paketleri (Air-Gapped Ortam İçin)
Kurum içi PyPI / wheel deposundan şu paketler runtime'a kurulmalıdır:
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
*(Not: `google/embeddinggemma-2` text-only kullanılsa bile processor başlatma sırasında `torchvision` ve `transformers>=5.18` ister. `nomic-embed-text-v2-moe` ise `transformers 5.x` ile uyumlu çalışması için notebook içindeki otomatik `get_extended_attention_mask` uyumluluk katmanını kullanır.)*

---

## 2. Air-Gapped Ortam İçin Model ve Veri Paketleme

İnternet erişimi olan bir bilgisayarda (ör. bu MacBook'ta):

1. Gated modeller için Hugging Face lisans onayını tamamlayın:
   - `https://huggingface.co/google/embeddinggemma-2`
   - `https://huggingface.co/BILGEM-AI/Bilge-embedding-1B`
2. İndirme ve ZIP paketleme betiğini çalıştırın:
```bash
source .venv/bin/activate
HF_TOKEN="hf_xxx..." python download_and_package_models.py --zip
```
3. Aşağıdaki dosyaları watsonx.ai **Project > Assets** bölümüne **Data Asset** olarak yükleyin:
   - `multilingual-e5-large.zip`
   - `embeddinggemma-2.zip`
   - `nomic-embed-text-v2-moe.zip`
   - `bilge-embedding-1b.zip`
   - `fiue.pdf`
   - `fiue_qa_dataset.json` (`data/fiue_qa_dataset.json` dosyasını yükleyin)
4. `turkish_embedding_benchmark.ipynb` dosyasını projeye aktarın ve çalıştırın. Notebook, `ibm_watson_studio_lib` mount yolunu otomatik algılar.

---

## 3. Yerel (MacBook M2 16GB) Çalıştırma

```bash
cd /Users/avsarcoteli/Documents/embedding
source .venv/bin/activate

# (İsteğe bağlı) Modelleri ./models klasörüne önceden indirin:
HF_TOKEN="hf_xxx..." python download_and_package_models.py

# Jupyter Lab ile notebook'u açın:
jupyter lab turkish_embedding_benchmark.ipynb
```

Notebook çalıştığında tüm çıktılar `results/` klasörüne otomatik kaydedilir:
- `results/benchmark_summary.csv` — Ana yönetici karşılaştırma tablosu
- `results/category_breakdown.csv` — Soru kategorisine göre MRR@5 ve Hit@1 kırılımı
- `results/tokenizer_analysis.csv` — Token sayısı, sıkıştırma oranı ve truncation analizi
- `results/query_details.csv` — 36 sorunun her biri için model bazlı Top-1 sonuçları
- `results/charts/*.png` — Sunuma hazır 5 yüksek çözünürlüklü Türkçe grafik
- `results/yonetici_ozeti.md` ve `results/yonetici_ozeti.html` — Tek sayfalık Türkçe yönetici özet raporu
