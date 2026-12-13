# Türkçe Embedding Modelleri Benchmark — Yönetici Özet Raporu

- **Tarih:** 2026-12-13 18:53
- **Çalışma Ortamı:** Yerel (MPS — Apple Silicon MPS)
- **Test Dokümanı:** SGK Fatura İnceleme Usul ve Esasları (`fiue.pdf`, 16 sayfa, 32 bölüm, 55 ortak chunk)
- **Değerlendirme Seti:** 36 etiketli SGK sorusu (3 kategori) + 10 genel Türkçe STS çifti + 220 chunk ölçekli hız testi

## Öne Çıkan Bulgular
- **En Yüksek Türkçe Retrieval Başarımı:** `Nomic-Embed-v2-MoE` — **Hit@1: %77.8**, **Hit@5: %94.4**, **MRR@5: 0.8481**
- **En Verimli Türkçe Tokenizer:** `Bilge-Embedding-1B (TÜBİTAK)` — tüm `fiue.pdf` yalnızca **10,765 token** (1.84 token/kelime)
- **En Hızlı Toplu İndeksleme:** `Nomic-Embed-v2-MoE` — **16.0 chunk/sn** (tek sorgu: 92.8 ms)
- **En Düşük Vektör DB Depolama Maliyeti:** `Nomic-Embed-v2-MoE` — 1M chunk için **2.86 GB (FP32)** / **1.43 GB (FP16)**
- **Bilge-Embedding-1B Değerlendirmesi:** Bilge-Embedding-1B, diğer modellerin ortalamasına kıyasla aynı SGK dokümanını %22.3 daha az token ile temsil etmiş; MRR@5 skorunda en yakın rakibine göre -0.3 puan fark oluşturmuştur (2048 boyutlu vektörleri nedeniyle 1M chunk başına 7.63 GB FP32 depolama gerektirir).

## Ana Karşılaştırma Tablosu

| Model | Parametre | Max Token | Vektör Boyutu | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | MRR@5 | STS Ayrım Marjı | fiue.pdf Toplam Token | Tek Sorgu (ms) | Hız (chunk/sn) | 1M Chunk DB (GB, FP32) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nomic-Embed-v2-MoE | 475M (305M aktif) | 512 | 768 | 77.8 | 91.7 | 94.4 | 0.8481 | 0.0611 | 12678 | 92.8 | 16.0 | 2.86 |
| Bilge-Embedding-1B (TÜBİTAK) | 1B (Türkçe) | 8192 | 2048 | 75.0 | 94.4 | 97.2 | 0.8449 | 0.2943 | 10765 | 99.5 | 2.7 | 7.63 |
| EmbeddingGemma-2 (Text) | 270M (text) | 8192 | 768 | 69.4 | 94.4 | 94.4 | 0.8009 | 0.0225 | 16194 | 42.8 | 5.8 | 2.86 |
| Multilingual-E5-Large | 560M | 512 | 1024 | 69.4 | 91.7 | 94.4 | 0.7972 | 0.0274 | 12678 | 37.5 | 6.6 | 3.81 |

## Soru Kategorisine Göre MRR@5 Kırılımı

| Model | Doğrudan Kural | Günlük Türkçe / Paraphrase | Çeldiricili / İnce Ayrım |
| --- | --- | --- | --- |
| Nomic-Embed-v2-MoE | 0.8917 | 0.7917 | 0.8611 |
| Bilge-Embedding-1B (TÜBİTAK) | 0.8125 | 0.875 | 0.8472 |
| EmbeddingGemma-2 (Text) | 0.7778 | 0.7222 | 0.9028 |
| Multilingual-E5-Large | 0.8361 | 0.6528 | 0.9028 |

## Grafikler
- ![Retrieval Başarımı](charts/01_retrieval_basarimi.png)
- ![Kategori Kırılımı](charts/02_kategori_kirilimi.png)
- ![Tokenizer Verimliliği](charts/03_tokenizer_verimliligi.png)
- ![Hız ve Gecikme](charts/04_hiz_ve_gecikme.png)
- ![Karar Haritası](charts/05_karar_haritasi.png)