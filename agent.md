# AGENT.md — Türkçe Embedding Modelleri Benchmark Projesi v4 (SGK / watsonx.ai)

Bu dosya, bu depoyu devralacak yapay zekâ ajanları ve mühendisler için projenin amacını, tek dosyalık **`v4`** (Reranker odaklı) mimarisini, birleşik mevzuat veri setini (`fiue.pdf` + `sut.pdf`), kurumsal **on-premise watsonx.ai** uyarlamalarını, tarihsel `v2` bulgularının istatistiksel yeniden değerlendirmesini ve çalışma kurallarını tek merkezde özetler.

---

## 1. Proje Amacı ve Kapsam

Bu proje, **Sosyal Güvenlik Kurumu (SGK)** kurumsal RAG ve anlamsal arama senaryolarında TÜBİTAK BİLGEM tarafından geliştirilen **`BILGEM-AI/Bilge-embedding-1B`** modelini, önde gelen çok dilli embedding modelleri ve **BM25 / Hibrit (RRF)** arama temel çizgileriyle istatistiksel olarak savunulabilir, yansız ve tekrarlanabilir biçimde karşılaştırmak için hazırlanmıştır.

- **Ana hedef ortam:** Kurum içi internete kapalı (*air-gapped*) **IBM watsonx.ai** (`NVIDIA H200 MIG 1g.18gb`, BF16 destekli, önerilen 4 vCPU / 24 GB RAM, min. güvenli 4 vCPU / 16 GB RAM).
- **Yerel geliştirme/doğrulama ortamı:** **MacBook M2 (16 GB Unified RAM, Apple Silicon MPS + BF16)**.
- **Birleşik Türkçe mevzuat korpusu (274 sayfa, 455 bölüm/madde, ~124 bin kelime):**
  1. **SGK Fatura İnceleme Usul ve Esasları (`fiue.pdf`)** — 16 sayfa, 32 bölüm, ~5.800 kelime.
  2. **SGK Sağlık Uygulama Tebliği (`sut.pdf`)** — 258 sayfa, 423 aktif madde (Resmî Gazete değişiklik notları, mülga hükümler ve son yürürlük dipnot bloğu temizlenmiş), ~118.400 kelime.
- **Tek dosyalık mimari:** Tüm ayrıştırıcılar, 200 soruluk gömülü veri seti, saf-`numpy` BM25/hibrit motoru, istatistiksel testler ve base64 grafik gömülü HTML rapor üreticisi tek bir taşınabilir notebook olan **`turkish_embedding_benchmark_v4.ipynb`** içinde yer alır.
- **GitHub Deposu:** `https://github.com/coteli/turkish-embedding-benchmark`

---

## 2. Değerlendirilen 6 Embedding Modeli ve Kritik Teknik Kurallar

| Anahtar | Model (`repo_id`) | Parametre | Vektör Boyutu | Max Token | Eşit Bütçeli Resmî Sorgu Yönergeleri (`Dev` Seçimli) | Özel Teknik Gereksinim / Dikkat Noktası |
|---|---|---:|---:|---:|---|---|
| `bilge-1b` | `BILGEM-AI/Bilge-embedding-1B` | 1.3B (Türkçe) | 2048 | 8.192 *(2.048 kontrastif optimize)* | (1) `prompt_name="query"`, (2) Resmî mevzuat yönergesi (`Yönerge: Verilen soruya cevap veren mevzuat maddesini getirin\nSorgu: `); dokümanda `prompt_name="document"` | `trust_remote_code=True`, Hugging Face'te **gated**. Byte-level BPE tokenizer `tokenizer.decode([tid])` ile çözümlenir. |
| `qwen3-4b` | `Qwen/Qwen3-Embedding-4B` | 4B | 2560 *(MRL: 1024/768/512/256)* | 32.768 | (1) `prompt_name="query"`, (2) Resmî İngilizce görev yönergesi (`Instruct: Given a Turkish social security or healthcare regulation question...\nQuery:`); doküman yönergesiz | `padding_side="left"`, `transformers>=4.51.0` (watsonx `5.27.1` tam uyumlu), `encode_batch_cuda=8`. BF16'da ~8,5–9,5 GB VRAM ile `1g.18gb` MIG dilimine sığar. |
| `bge-m3` | `BAAI/bge-m3` | 568M | 1024 | 8.192 | Öneksiz ham sorgu ve doküman (`{bölüm} \| {metin}`) | XLM-RoBERTa RetroMAE 8K uzun bağlam. ZIP paketlerken `onnx/` hariç tutulabilir; `resolve_model_source` alt klasör `onnx/config.json` dosyalarını otomatik filtreler. |
| `embeddinggemma-2` | `google/embeddinggemma-2` | ~270M *(text-only)* | 768 *(MRL: 512/256/128)* | 8.192 | (1) `prompt_name="SearchQuery"`, (2) `prompt_name="QuestionAnswering"`; dokümanda `title: {bölüm} \| text: {metin}` | `config_kwargs={"vision_config": None, "audio_config": None}` ile text-only yüklenir. **Asla `float16` kullanılmaz** (BF16 veya FP32). `torchvision`, `transformers>=5.18.0`, `sentence-transformers>=6.1.0` gerektirir. |
| `nomic-v2` | `nomic-ai/nomic-embed-text-v2-moe` | 475M *(305M aktif MoE)* | 768 *(MRL: 256)* | 512 | `search_query: ...`; dokümanda `search_document: {bölüm} \| {metin}` | `trust_remote_code=True`, `einops` gerektirir. Harici `auto_map` referansları `localize_offline_model_config(...)` ile yerelleştirilir; `transformers>=5.x` için `PreTrainedModel.get_extended_attention_mask` yaması şarttır. |
| `e5-large` | `intfloat/multilingual-e5-large` | 560M | 1024 | 512 | `query: ...`; dokümanda `passage: {bölüm} \| {metin}` | Standart XLM-RoBERTa SentencePiece tokenizer. |

*7. sistem olarak saf `numpy` **Okapi BM25** (`Tam Kelime` vs `Türkçe F5 Önek Kök`, dev kümesinde seçilir) ve her modelin **`Dense + BM25` RRF (`k=60`)** hibrit birleşimi aynı tablolarda raporlanır.*

---

## 3. Depo Yapısı ve Dosya Haritası

```text
.
├── agent.md                                # Bu proje ve ajan rehberi
├── README_WATSONX.md                       # MacBook M2 ve air-gapped watsonx.ai çalıştırma kılavuzu
├── .gitignore                              # models/, model_zips/, .venv/, cache_v4/ ve ağırlıklar hariç
├── fiue.pdf                                # SGK Fatura İnceleme Usul ve Esasları (16 sayfa, 32 bölüm)
├── sut.pdf                                 # SGK Sağlık Uygulama Tebliği (258 sayfa, 423 aktif madde)
├── turkish_embedding_benchmark_v4.ipynb    # 1. AŞAMA EMBEDDING BENCHMARK (6 model, 200 soru, BM25/RRF, CI/Holm, HTML rapor)
├── turkish_reranker_benchmark_v1.ipynb     # 2. AŞAMA RERANKER BENCHMARK (Yerli Bilge-1B + BM25 üzerinde BGE-v2-m3, Qwen3-0.6B, Qwen3-4B)
├── bilge_değerlendirme.docx                # Önceki yönetici değerlendirme Word dokümanı
├── results/                                # Tarihsel v1 yerel MacBook M2 sonuçları (korunur)
├── results_v2/                             # Tarihsel v2 yerel MacBook M2 sonuçları (korunur)
├── results_v2_wx/                          # Tarihsel v2 kurum watsonx.ai (H200 MIG 1g.18gb) sonuçları (korunur)
├── results_v3_wx/                          # Tarihsel v3 watsonx.ai çıktıları (4 model, MRR odaklı; korunur)
├── results_v4/                             # v4 yerel çalıştırma çıktıları (otomatik oluşur)
└── results_v4_wx/                          # v4 kurum watsonx.ai çıktıları (otomatik oluşur + Data Asset yüklenir)
```

> **Git dışında tutulan (`.gitignore`) yerel dizinler:**
> `models/` (~11,9 GB açılmış model klasörleri), `model_zips/` (~12,7 GB watsonx.ai ZIP paketleri), `.venv/` (Python 3.12 sanal ortamı), `cache_v4/` (yerel vektör önbelleği). Bu klasörleri **asla** Git'e eklemeyin.

---

## 4. Benchmark v4 Reranker Odaklı Mimari (v3 Üzerine)

Canlı mimari `Embedding + BM25 Hibrit (Top-20) → Cross-Encoder Reranker → LLM` olduğundan embedding modeli **doğru maddeyi #1'e koymaya değil, Reranker penceresine (Top-20) eksiksiz sokmaya** göre sıralanır.

- **Reranker Aday Skoru (100):** `%35 Hibrit Recall@20 + %25 Saf Embedding Recall@20 + %20 Hibrit Recall@10 + %20 Hibrit MRR@10` (`STAGE1_QUALITY_WEIGHTS`). Sorgu yönergesi, chunk profili ve BM25 varyantı **yalnızca dev** kümesinde bu ölçüte göre seçilir.
- **Üretim Uygunluk Sıralaması (#1→#6):** Kalite (%55) + sorgu hızı (%15) + uzun bağlam kırpılmaması & Türkçe token verimliliği (%15) + depolama/VRAM ekonomisi (%15) (`PROD_RANKING_WEIGHTS`). Grup A (istatistiksel eşdeğer) modelleri net sıraya dizer; ilk 2 model Reranker finalisti olarak `run_manifest.json` → `recommended_stage2_reranker_finalists` alanına yazılır.
- **Reranker penceresi analizi:** Top-5/10/20/50 Recall, Reranker'a ulaşamayan kayıp soru adedi ve BM25 eksiklerini kurtarma oranı raporlanır.
- **2. aşama girdisi:** `reranker_aday_havuzu_top20.csv` (her sistem × 200 soru için Hibrit/Dense Top-20 chunk ID'leri) Reranker benchmark'ına doğrudan girdi olur.
- **Kuantizasyon kriteri:** Depolama şemaları MRR yerine **Recall@20 kaybı ≤ 1 puan** şartıyla seçilir (Reranker tavanını korumak için).
- **Not:** Reranker modellerinin kendisi (`BAAI/bge-reranker-v2-m3`, `Qwen3-Reranker`) v4 notebook'unda değerlendirilmez; ayrı bir 2. aşama çalışmasıdır.

## 4.0. Benchmark v3 Metodolojisi (v4'ün Tabanı; v2 Eksikliklerinin Giderilmesi)

### 4.1. Birleşik Mevzuat Korpusu ve 200 Soruluk Gömülü Veri Seti
- **274 sayfalık gerçekçi korpus (`fiue.pdf` + `sut.pdf`):** `P3_Standart (160w/30w)` profilinde **1.262 chunk** (`55 fiue + 1.207 sut`), `P1_Madde_Bazli (80w/15w)` profilinde **2.446 chunk** üretir; `v2`'deki 55 chunk'lık tavan etkisi (*Hit@5 saturation*) ortadan kaldırılır.
- **200 soruluk gömülü set (harici JSON gerektirmez):**
  - **36 `fiue` sorusu** (`Q01`–`Q36`: 12 Doğrudan Kural, 12 Günlük Türkçe, 12 Çeldiricili — `v2` sürekliliği ve parite kontrolü için korunmuştur).
  - **144 `sut` sorusu** (`S001`–`S144`: 6 SUT bölümüne orantılı dağılan 48 Doğrudan Kural, 48 düşük sözcük örtüşmeli Günlük Türkçe [medyan Jaccard `0,056`], 48 Çeldiricili kardeş madde sorusu).
  - **20 Kapsam Dışı / Cevapsız soru** (`U001`–`U020`: SGK alanında gerçekçi görünen ancak `fiue.pdf` ve `sut.pdf` içinde cevabı bulunmayan eşikleme/halüsinasyon testi soruları).
  - **30 Dereceli STS çifti** (`STS01`–`STS30`: `0,0–5,0` dereceli 15 pozitif + olumsuzlama/sayısal eşik/basamak terslemeli zor negatifler içeren 15 negatif çift).

### 4.2. Sıfır Veri Sızıntısı (`Dev / Test` Ayrımı) ve Eşit Prompt Bütçesi
- Sorular `(belge × kategori)` katmanlarında deterministik olarak **`%30 dev` (60 soru: 54 cevaplı + 6 cevapsız)** ve **`%70 test` (140 soru: 126 cevaplı + 14 cevapsız)** olarak bölünür.
- Chunk/overlap profili (`P1`–`P5`), her modelin resmî sorgu yönergeleri, BM25 kökleme varyantı ve kapsam dışı soru ret eşiği ($\tau$) **yalnızca `dev` kümesinde** seçilir; tüm nihai metrikler **`test` kümesinde** raporlanır.
- Birincil tablo adil kıyaslama için **Ortak Sabit Profil (`P3_Standart: 160w/30w`)** sonuçlarını, ikincil tablo ise `dev` üzerinde sıfır kırpılma şartıyla seçilen **Model-Optimum Profil** sonuçlarını sunar.

### 4.3. İstatistiksel Titizlik, Saf Retrieval Skoru ve Operasyonel Eksenler
- **İstatistiksel testler:** Her metrik **%95 eşleştirilmiş bootstrap güven aralığı (`10.000` tekrar)** ile raporlanır. Model çiftleri `MRR@10` üzerinde **eşleştirilmiş işaret-çevirme permütasyon testi**, `Hit@1` üzerinde **tam (exact) McNemar testi** ve **Holm-Bonferroni** çoklu karşılaştırma düzeltmesiyle sınanır; ayrışmayan modeller aynı eşdeğerlik harfini (`Grup A`) alır.
- **Saf Retrieval Kalite Skoru (100):** `0,60 × Makro-MRR@10 + 0,40 × Hit@5`. Ölçeğe/anizotropiye bağımlı ham STS farkı ve maliyet ekseni olan tokenizer sayısı kalite puanına karıştırılmaz. Ayrıca **1.000 senaryolu Dirichlet ağırlık duyarlılık analizi** ile sıralama kararlılığı ölçülür.
- **Ölçekten bağımsız eşikleme ve STS:** Kapsam dışı soru ayırma gücü Top-1 skoru üzerinden **ROC-AUC** ile; 30 çiftlik STS ise **ROC-AUC** ve dereceli **Spearman $\rho$** ile ölçülür.
- **Adil hız ve kuantizasyon/MRL analizi:** İndeksleme hızı tüm modellerde **aynı 512 sabit `P3` metni ve aynı `batch_size = 16`** ile ölçülür. Vektör DB maliyeti için **FP32, FP16, int8, 1-bit Binary (+ Top-100 FP16 rerank)** ve resmî **Matryoshka (`EmbeddingGemma-2`: 512/256/128d, `Nomic-v2`: 256d)** depolama–kalite eğrisi çıkarılır.

---

## 5. Tarihsel `v2` Sonuçlarının İstatistiksel Değerlendirmesi (`results_v2_wx/` — 36 `fiue` Sorusu)

Önceki `v2` çalışmasında kurum içi **NVIDIA H200 MIG `1g.18gb`** üzerinde 36 `fiue.pdf` sorusunda elde edilen bulgular istatistiksel yeniden analizle şu gerçeği ortaya koymuştur:

1. **36 soruluk küçük `fiue.pdf` setinde 4 modelin retrieval başarımı istatistiksel olarak eşdeğerdir:** Eşleştirilmiş bootstrap analizinde `EmbeddingGemma-2` (`MRR@5 = 0,931 [0,833–1,000]`), `Bilge-Embedding-1B` (`0,911 [0,831–0,979]`), `Multilingual-E5-Large` (`0,903 [0,806–0,972]`) ve `Nomic-Embed-v2-MoE` (`0,896 [0,806–0,965]`) güven aralıkları geniş ölçüde örtüşmektedir (`Bilge − Gemma` farkı `−0,020`, %95 CI `[−0,130, +0,094]`). `v2` puan kartındaki büyük farkın ~%80'i retrieval'dan değil, model anizotropisine duyarlı 10 çiftlik ham STS kosinüs farkından kaynaklanmıştır.
2. **H200 GPU üzerinde operasyonel hız ve Türkçe temsil bulguları geçerlidir:** MacBook M2'de yavaş görünen `Bilge-Embedding-1B` (`3,4 ch/sn`), kurum içi **NVIDIA H200 MIG `1g.18gb`** üzerinde **`132,0 ch/sn`** toplu hız, **`9,4 ms`** tek sorgu gecikmesi ve **5,04 GB VRAM** ile üretim açısından rekabetçi çalışmış; ek olarak `fiue.pdf` üzerinde **%22,3 daha az Türkçe token** (`1,84 tok/kelime`) ve **8.192 token** uzun bağlam kapasitesi sağlamıştır. `Multilingual-E5-Large` en yüksek ham indeksleme hızını (`328,1 ch/sn`, `1,46 GB VRAM`), `EmbeddingGemma-2` ve `Nomic-v2` ise en düşük doğal vektör boyutunu (`768d`) sunmuştur.
3. **`v3`'ün amacı:** 274 sayfalık `fiue.pdf + sut.pdf` korpusu ve 200 soruluk `dev/test` ayrımıyla modeller arasındaki gerçek ölçek farkını, hibrit BM25 kazancını ve kuantizasyon takasını istatistiksel anlamlılık testlerine bağlı dürüst bir yönetici raporuyla (`yonetici_ozeti.html`) ortaya koymaktır.

---

## 6. Çalıştırma Komutları ve Ajan Kuralları

### 6.1. Yerel Ortam (MacBook M2) ve watsonx.ai Çalıştırma
```bash
cd /Users/avsarcoteli/Documents/embedding
source .venv/bin/activate

# Etkileşimli çalıştırma:
jupyter lab turkish_embedding_benchmark_v4.ipynb

# Başsız (headless) tam çalıştırma:
.venv/bin/python -c "
import nbformat
from nbclient import NotebookClient
nb = nbformat.read('turkish_embedding_benchmark_v4.ipynb', as_version=4)
NotebookClient(nb, timeout=14400, kernel_name='python3', resources={'metadata': {'path': '.'}}).execute()
nbformat.write(nb, 'turkish_embedding_benchmark_v4.ipynb')
"
```
- **watsonx.ai üzerinde çalıştırma:** Projeye Data Asset olarak 6 model `.zip` paketi + `fiue.pdf` + `sut.pdf` yüklenir ve `turkish_embedding_benchmark_v4.ipynb` **hiçbir kod değişikliği yapılmadan** çalıştırılır. Notebook ortamı otomatik algılar, çıktıları `results_v4_wx/` dizinine yazar ve `yonetici_ozeti.html` ile `results_v4_wx_bundle.zip` arşivini proje Data Asset'i olarak kaydeder.

### 6.2. Gelecek Ajanlar İçin Zorunlu Kurallar
- **Tek dosya kuralını koru:** Harici yardımcı `.py` betikleri veya harici soru `.json` dosyaları ekleme; tüm akış `turkish_embedding_benchmark_v4.ipynb` içinde kendi kendine yeten biçimde kalmalıdır.
- **Air-gapped uyumluluğunu bozma:** `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, koşullu `pip` kontrolü, `localize_offline_model_config(...)`, `wslib.download_file(...)` fallback'i, `wslib.upload_file(...)` sonuç yedeklemesi ve `PreTrainedModel.get_extended_attention_mask` yamasını koru.
- **FP16 yasağı:** `google/embeddinggemma-2` dahil hiçbir model yüklemesinde `torch.float16` kullanma; her zaman `torch.bfloat16` (destekleniyorsa) veya `torch.float32` seç.
- **İstatistiksel dürüstlük ve yönetici dostu rapor dili kuralı:** Arka planda Holm-Bonferroni düzeltmeli eşleştirilmiş permütasyon testi (`p < 0,05`) korunur; bir model yalnızca diğer tüm modellerden anlamlı biçimde üstünse "tek başına lider" olarak adlandırılır, aksi durumda "istatistiksel olarak eşdeğer başarı grubu (`Grup A`)" dili kullanılır. Üretilen `yonetici_ozeti.html` ve `yonetici_ozeti.md` raporlarında ise `McNemar`, `Holm`, `permütasyon`, `Dirichlet`, `Spearman`, `Jaccard`, `anizotropi` gibi nadir teknik terimler kullanılmaz; `%95 Güven Aralığı`, `p-Değeri (p < 0,05)`, `ROC-AUC (Ayırt Etme Gücü)`, `Sıralama Korelasyonu` ve `Medyan / P95` gibi sade ve açıklanmış yönetici dili korunur.
- **Sıralı bellek temizliği ve dizin ayrımı:** Modeller sırayla yüklenip `cleanup_model(...)` ile temizlenmeli; tarihsel `results/`, `results_v2/`, `results_v2_wx/` dizinlerinin üzerine yazılmamalıdır.
- **Git hijyeni:** Büyük model ağırlıklarını (`models/`, `model_zips/`, `cache_v4/`, `*.safetensors`, `*.bin`, `*.zip`) ve gizli anahtarları asla commit etme.
