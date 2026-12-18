# Türkçe Embedding Modelleri Benchmark v4 — Reranker Öncesi 1. Aşama Seçim ve Yönetici Karar Raporu

- **Tarih:** 2026-12-17 07:05 | **Mod:** `full` | **Git Commit:** `offline/unknown`
- **Ortam & Donanım:** watsonx.ai (`CUDA` — NVIDIA H200 MIG 1g.18gb)
- **Hedef Kurumsal Mimari:** `1. Aşama: Embedding + BM25 Hibrit (Top-20 Aday Üretimi) ➔ 2. Aşama: Cross-Encoder Reranker ➔ 3. Aşama: LLM`
- **Birleşik Mevzuat Korpusu:** `fiue.pdf` (16 syf, 32 bölüm) + `sut.pdf` (258 syf, 423 aktif madde) = **274 sayfa, 455 bölüm/madde, 132,327 kelime** (`P3_Standart`: 1262 metin parçası)
- **Soru Kümesi:** Toplam **200** soru (54 cevaplı Dev + 126 cevaplı Test + 20 Cevapsız) ve **30** Türkçe anlamsal benzerlik çifti

## 1. Tek Bakışta Sonuç ve Reranker Finalist Önerisi
> 2. aşamasında Reranker kullanılacak kurumsal RAG mimarisinde, en yüksek saf aday havuzu puanını Qwen3-Embedding-4B (Reranker Aday Skoru: 96.72/100 [%95 Güven Aralığı: 94.07–98.83], Hibrit Top-20 Yakalama: %98.4, 126 soruda yalnızca 1 kayıp) elde etmiştir. Saf aday yakalama tavanında [Qwen3-Embedding-4B, Nomic-Embed-v2-MoE, Bilge-Embedding-1B (TÜBİTAK), Multilingual-E5-Large, EmbeddingGemma-2 (Text), BGE-M3 (BAAI)] modelleri istatistiksel olarak eşdeğer üst grubu (Grup A, p ≥ 0,05) oluşturduğundan; Reranker öncesi sorgu hızı bütçesi (%15), uzun SUT maddelerinde kırpılmama ve Türkçe verimliliği (%15) ile vektör DB/VRAM ekonomisi (%15) birlikte değerlendirildiğinde kurumsal üretim tercih sıralamasında #1 sırada BGE-M3 (BAAI) (94.5/100) öne çıkmaktadır. Bir sonraki Reranker karşılaştırma aşamasına [BGE-M3 (BAAI), Bilge-Embedding-1B (TÜBİTAK)] finalistleriyle ilerlenmesi önerilir.

## 2. Reranker Mimarisi İçin Nihai Kurumsal Tercih Sıralaması (#1 → #6)
| Tercih Sırası | Model | Kalite Başarı Grubu | Üretim Uygunluk Skoru (100) | Aday Kalitesi Puanı (100) | Sorgu Hızı Puanı (100) | Uzun Bağlam & Türkçe Puanı (100) | Depolama & VRAM Puanı (100) | Hibrit Top-20 Recall (%) | Reranker Kayıp Soru (Adet) | Tek Sorgu P95 (ms) | En Ekonomik Kayıpsız Şema | Önerilen Rol ve Öne Çıkan Özellik |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| #1 | BGE-M3 (BAAI) | Grup A | 94.47 | 95.27 | 99.1 | 94.5 | 86.8 | 97.6 | 2 | 15.7 | Binary + Top100 Rerank (1024b) (0.12 GB) | 1. Öncelikli Üretim & Reranker Finalisti: 8K uzun bağlamda sıfır kırpılma; düşük sorgu gecikmesi (P95: 15.7 ms); ekonomik DB boyutu (0.12 GB/1M) |
| #2 | Bilge-Embedding-1B (TÜBİTAK) | Grup A | 86.5 | 95.79 | 84.5 | 100.0 | 41.0 | 98.4 | 1 | 15.5 | Binary 1-bit (2048b) (0.24 GB) | 2. Öncelikli Reranker Test Finalisti: en yüksek Reranker Top-20 tavanı (%98.4); 8K uzun bağlamda sıfır kırpılma; en verimli Türkçe tokenizer (1.64 tok/kelime) |
| #3 | EmbeddingGemma-2 (Text) | Grup A | 84.28 | 95.68 | 36.1 | 88.2 | 86.8 | 98.0 | 2 | 48.7 | Binary + Top100 Rerank (768b) (0.09 GB) | Güçlü Yedek Aday: en yüksek Reranker Top-20 tavanı (%98.0); 8K uzun bağlamda sıfır kırpılma; ekonomik DB boyutu (0.09 GB/1M) |
| #4 | Multilingual-E5-Large | Grup A | 84.16 | 95.79 | 85.6 | 69.6 | 54.6 | 98.0 | 2 | 19.4 | int8 (1024d) (0.96 GB) | Alternatif Aday (#4): en yüksek Reranker Top-20 tavanı (%98.0); 512-token sınırı nedeniyle uzun maddelerde %42 kırpılma dikkat noktası |
| #5 | Nomic-Embed-v2-MoE | Grup A | 75.88 | 96.35 | 46.9 | 69.5 | 36.2 | 98.4 | 2 | 27.7 | int8 (768d) (0.72 GB) | Alternatif Aday (#5): en yüksek Reranker Top-20 tavanı (%98.4); 512-token sınırı nedeniyle uzun maddelerde %42 kırpılma dikkat noktası |
| #6 | Qwen3-Embedding-4B | Grup A | 73.61 | 96.72 | 29.8 | 84.0 | 22.3 | 98.4 | 1 | 39.5 | Binary 1-bit (2560b) (0.30 GB) | Alternatif Aday (#6): en yüksek Reranker Top-20 tavanı (%98.4); 32K uzun bağlamda sıfır kırpılma |

## 3. Saf Reranker Aday Üretici Tablosu (Ortak Sabit Profil `P3_Standart`, Test Kümesi)
| Sistem | Başarı Grubu | Reranker Aday Skoru (100) | Aday Skoru %95 Güven Aralığı | Hibrit Top-20 Recall (%) | Hibrit Top-10 Recall (%) | Hibrit Top-50 Recall (%) | Saf Embedding Recall@20 (%) | Günlük TR Hibrit Recall@20 (%) | Reranker Kayıp Soru (Adet) | BM25 Kurtarma (%) | Hibrit MRR@10 | Saf Embedding MRR@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-Embedding-4B | A | 96.72 | [94.07 – 98.83] | 98.4 | 97.6 | 98.8 | 97.6 | 96.4 | 1 | 57.1 | 0.9175 | 0.8816 |
| Nomic-Embed-v2-MoE | A | 96.35 | [93.65 – 98.46] | 98.4 | 97.2 | 98.8 | 97.6 | 95.2 | 2 | 71.4 | 0.9027 | 0.8513 |
| Bilge-Embedding-1B (TÜBİTAK) | AB | 95.79 | [93.23 – 97.87] | 98.4 | 97.2 | 98.8 | 96.8 | 96.4 | 1 | 57.1 | 0.8845 | 0.8187 |
| Multilingual-E5-Large | AB | 95.79 | [92.85 – 98.14] | 98.0 | 97.6 | 98.4 | 96.8 | 95.2 | 2 | 57.1 | 0.8877 | 0.848 |
| EmbeddingGemma-2 (Text) | AB | 95.68 | [92.84 – 97.99] | 98.0 | 97.2 | 98.4 | 96.8 | 96.4 | 2 | 57.1 | 0.8863 | 0.8247 |
| BGE-M3 (BAAI) | AB | 95.27 | [92.26 – 97.77] | 97.6 | 96.8 | 98.8 | 95.6 | 94.0 | 2 | 57.1 | 0.8916 | 0.8229 |
| BM25 (Kelime Temelli) | B | 92.59 | [88.60 – 96.01] | 95.2 | 92.5 | 98.4 | 95.2 | 86.9 | 5 | 0.0 | 0.8476 | 0.8476 |

## 4. Geliştirme (Dev) Kümesinde Seçilen Model-Optimum Profil Tablosu (Test Kümesi)
| Sistem | Profil | Seçilen Sorgu Yönergesi (Dev) | Kırpılan Chunk | Dev Aday Skoru (100) | Reranker Aday Skoru (100) | Aday Skoru %95 Güven Aralığı | Hibrit Top-20 Recall (%) | Saf Embedding Recall@20 (%) | Reranker Kayıp Soru (Adet) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-Embedding-4B | 240w / 45w (Orta-Uzun) | Resmî Mevzuat Yönergesi (Instruct) | 0 | 94.83 | 96.66 | [94.46 – 98.38] | 98.8 | 97.2 | 1 |
| Nomic-Embed-v2-MoE | 160w / 30w (Standart) | Resmî Önek (search_query:) | 0 | 92.52 | 96.35 | [93.62 – 98.45] | 98.4 | 97.6 | 2 |
| BM25 (Kelime Temelli) | 400w / 75w (Uzun Bağlam) | BM25 (Türkçe F5 Önek Kök) | 0 | 91.01 | 96.16 | [93.98 – 97.86] | 98.8 | 98.8 | 1 |
| EmbeddingGemma-2 (Text) | 240w / 45w (Orta-Uzun) | Resmî SearchQuery | 0 | 94.21 | 95.99 | [93.43 – 98.04] | 98.8 | 96.0 | 1 |
| Bilge-Embedding-1B (TÜBİTAK) | 240w / 45w (Orta-Uzun) | Resmî Mevzuat Yönergesi | 0 | 93.86 | 95.88 | [93.43 – 97.85] | 98.8 | 96.4 | 1 |
| Multilingual-E5-Large | 160w / 30w (Standart) | Resmî Önek (query:) | 0 | 92.95 | 95.79 | [92.88 – 98.08] | 98.0 | 96.8 | 2 |
| BGE-M3 (BAAI) | 400w / 75w (Uzun Bağlam) | Resmî Öneksiz Sorgu | 0 | 94.24 | 95.61 | [93.14 – 97.62] | 98.8 | 96.0 | 1 |

## 5. İkili Model Karşılaştırmaları ve İstatistiksel Fark Analizi
| Sistem A | Sistem B | Karşılaştırma Türü | Aday Skoru Farkı (A − B) | Farkın %95 Güven Aralığı | Top-20 Yakalama Üstünlüğü (A / B Soru) | p-Değeri (Düzeltilmiş) | İstatistiksel Sonuç (p < 0,05) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-Embedding-4B | Nomic-Embed-v2-MoE | Embedding Modelleri Arası | 0.38 | [-1.07 – +1.69] | 1 / 0 | 1.0 | Fark Yok (Eşdeğer) |
| Qwen3-Embedding-4B | Bilge-Embedding-1B (TÜBİTAK) | Embedding Modelleri Arası | 0.94 | [-0.16 – +2.13] | 0 / 0 | 1.0 | Fark Yok (Eşdeğer) |
| Qwen3-Embedding-4B | Multilingual-E5-Large | Embedding Modelleri Arası | 0.93 | [+0.17 – +1.86] | 1 / 0 | 0.3075 | Fark Yok (Eşdeğer) |
| Qwen3-Embedding-4B | EmbeddingGemma-2 (Text) | Embedding Modelleri Arası | 1.04 | [+0.13 – +2.10] | 1 / 0 | 0.5109 | Fark Yok (Eşdeğer) |
| Qwen3-Embedding-4B | BGE-M3 (BAAI) | Embedding Modelleri Arası | 1.45 | [-0.14 – +3.58] | 1 / 0 | 1.0 | Fark Yok (Eşdeğer) |
| Qwen3-Embedding-4B | BM25 (Kelime Temelli) | BM25 Tek Başına ile | 4.14 | [+1.57 – +7.25] | 4 / 0 | 0.0231 | Anlamlı Fark Var |
| Nomic-Embed-v2-MoE | Bilge-Embedding-1B (TÜBİTAK) | Embedding Modelleri Arası | 0.56 | [-0.80 – +1.98] | 0 / 1 | 1.0 | Fark Yok (Eşdeğer) |
| Nomic-Embed-v2-MoE | Multilingual-E5-Large | Embedding Modelleri Arası | 0.56 | [-0.87 – +2.13] | 0 / 0 | 1.0 | Fark Yok (Eşdeğer) |
| Nomic-Embed-v2-MoE | EmbeddingGemma-2 (Text) | Embedding Modelleri Arası | 0.66 | [-0.69 – +2.39] | 1 / 1 | 1.0 | Fark Yok (Eşdeğer) |
| Nomic-Embed-v2-MoE | BGE-M3 (BAAI) | Embedding Modelleri Arası | 1.07 | [-0.63 – +3.30] | 1 / 1 | 1.0 | Fark Yok (Eşdeğer) |
| Nomic-Embed-v2-MoE | BM25 (Kelime Temelli) | BM25 Tek Başına ile | 3.76 | [+1.38 – +6.58] | 4 / 1 | 0.044 | Anlamlı Fark Var |
| Bilge-Embedding-1B (TÜBİTAK) | Multilingual-E5-Large | Embedding Modelleri Arası | -0.0 | [-1.49 – +1.48] | 1 / 0 | 1.0 | Fark Yok (Eşdeğer) |
| Bilge-Embedding-1B (TÜBİTAK) | EmbeddingGemma-2 (Text) | Embedding Modelleri Arası | 0.1 | [-1.00 – +1.12] | 1 / 0 | 1.0 | Fark Yok (Eşdeğer) |
| Bilge-Embedding-1B (TÜBİTAK) | BGE-M3 (BAAI) | Embedding Modelleri Arası | 0.51 | [-0.92 – +2.56] | 1 / 0 | 1.0 | Fark Yok (Eşdeğer) |
| Bilge-Embedding-1B (TÜBİTAK) | BM25 (Kelime Temelli) | BM25 Tek Başına ile | 3.2 | [+0.95 – +5.89] | 4 / 0 | 0.1064 | Fark Yok (Eşdeğer) |
| Multilingual-E5-Large | EmbeddingGemma-2 (Text) | Embedding Modelleri Arası | 0.11 | [-1.17 – +1.38] | 1 / 1 | 1.0 | Fark Yok (Eşdeğer) |
| Multilingual-E5-Large | BGE-M3 (BAAI) | Embedding Modelleri Arası | 0.52 | [-1.34 – +2.73] | 1 / 1 | 1.0 | Fark Yok (Eşdeğer) |
| Multilingual-E5-Large | BM25 (Kelime Temelli) | BM25 Tek Başına ile | 3.2 | [+0.47 – +6.28] | 4 / 1 | 0.4384 | Fark Yok (Eşdeğer) |
| EmbeddingGemma-2 (Text) | BGE-M3 (BAAI) | Embedding Modelleri Arası | 0.41 | [-0.98 – +2.28] | 1 / 1 | 1.0 | Fark Yok (Eşdeğer) |
| EmbeddingGemma-2 (Text) | BM25 (Kelime Temelli) | BM25 Tek Başına ile | 3.1 | [+0.60 – +6.04] | 4 / 1 | 0.4301 | Fark Yok (Eşdeğer) |
| BGE-M3 (BAAI) | BM25 (Kelime Temelli) | BM25 Tek Başına ile | 2.69 | [-0.29 – +5.77] | 4 / 1 | 1.0 | Fark Yok (Eşdeğer) |

## 6. Reranker Pencere Genişliği (Top-5/10/20/50) ve BM25 Kurtarma Analizi
| Model | Saf Embedding Recall@20 (%) | BM25 Recall@20 (%) | Hibrit Top-5 Recall (%) | Hibrit Top-10 Recall (%) | Hibrit Top-20 Recall (%) | Hibrit Top-50 Recall (%) | Reranker'a Ulaşamayan Soru (Adet) | BM25 Eksiklerini Kurtarma (%) | Günlük TR Hibrit Recall@20 (%) | Hibrit MRR@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Multilingual-E5-Large | 96.8 | 95.2 | 94.3 | 97.6 | 98.0 | 98.4 | 2 | 57.1 | 95.2 | 0.8877 |
| BGE-M3 (BAAI) | 95.6 | 95.2 | 92.7 | 96.8 | 97.6 | 98.8 | 2 | 57.1 | 94.0 | 0.8916 |
| EmbeddingGemma-2 (Text) | 96.8 | 95.2 | 95.1 | 97.2 | 98.0 | 98.4 | 2 | 57.1 | 96.4 | 0.8863 |
| Nomic-Embed-v2-MoE | 97.6 | 95.2 | 94.7 | 97.2 | 98.4 | 98.8 | 2 | 71.4 | 95.2 | 0.9027 |
| Bilge-Embedding-1B (TÜBİTAK) | 96.8 | 95.2 | 94.7 | 97.2 | 98.4 | 98.8 | 1 | 57.1 | 96.4 | 0.8845 |
| Qwen3-Embedding-4B | 97.6 | 95.2 | 95.1 | 97.6 | 98.4 | 98.8 | 1 | 57.1 | 96.4 | 0.9175 |

## 7. Belge Havuzu Ölçek Etkisi (`fiue` 16 Sayfa → `fiue + sut` 274 Sayfa)
| Sistem | fiue Soruları (Sadece fiue, 55 ch) Recall@20 (%) | fiue Soruları (Birleşik fiue+sut, 1262 ch) Recall@20 (%) | Ölçek Farkı (Recall@20, puan) | SUT Soruları (Birleşik fiue+sut) Recall@20 (%) | Birleşik Korpus Saf Embedding MRR@10 |
| --- | --- | --- | --- | --- | --- |
| Multilingual-E5-Large | 100.0 | 87.5 | -12.5 | 99.0 | 0.848 |
| BGE-M3 (BAAI) | 100.0 | 85.4 | -14.6 | 98.0 | 0.8229 |
| EmbeddingGemma-2 (Text) | 100.0 | 87.5 | -12.5 | 99.0 | 0.8247 |
| Nomic-Embed-v2-MoE | 100.0 | 91.7 | -8.3 | 99.0 | 0.8513 |
| Bilge-Embedding-1B (TÜBİTAK) | 100.0 | 91.7 | -8.3 | 98.0 | 0.8187 |
| Qwen3-Embedding-4B | 100.0 | 87.5 | -12.5 | 100.0 | 0.8816 |
| BM25 (Kelime Temelli) | 100.0 | 91.7 | -8.3 | 96.1 | 0.8476 |

## 8. Kapsam Dışı / Cevapsız Soru Filtreleme ve Türkçe Anlamsal Benzerlik
| Sistem | Cevapsız Ayırma ROC-AUC (Test) | Cevapsız Ayırma ROC-AUC (Tüm 200 Soru) | Benzerlik Karar Eşiği | Test Cevaplı Kapsama (%) | Test Yanlış Cevap Verme Oranı (%) | Anlam Ayrımı ROC-AUC (30 Çift) | Uzman Puanı Sıralama Korelasyonu (30 Çift) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Multilingual-E5-Large | 0.9478 | 0.9681 | 0.8378 | 96.8 | 28.6 | 0.5733 | 0.2417 |
| BGE-M3 (BAAI) | 0.941 | 0.9592 | 0.5872 | 88.1 | 21.4 | 0.6311 | 0.3079 |
| EmbeddingGemma-2 (Text) | 0.9722 | 0.98 | 0.7312 | 96.8 | 21.4 | 0.6222 | 0.3217 |
| Nomic-Embed-v2-MoE | 0.9303 | 0.9569 | 0.5006 | 92.1 | 28.6 | 0.5156 | 0.1412 |
| Bilge-Embedding-1B (TÜBİTAK) | 0.9563 | 0.975 | 0.537 | 92.9 | 21.4 | 0.9289 | 0.7135 |
| Qwen3-Embedding-4B | 0.9802 | 0.9861 | 0.5432 | 99.2 | 57.1 | 0.7733 | 0.5513 |
| BM25 (Kelime Temelli) | 0.8339 | 0.8544 | 20.3456 | 87.3 | 71.4 | nan | nan |

## 9. Farklı Reranker Öncelik Senaryolarında Sıralama Kararlılığı (1.000 Senaryo)
| Model | Mevcut Skorlarla 1. Olma (%) | Yanılma Payı Dahil 1. Olma (%) | Senaryo Medyan Skoru | Senaryo Skor Aralığı |
| --- | --- | --- | --- | --- |
| Qwen3-Embedding-4B | 100.0 | 51.6 | 97.56 | 96.5 – 98.4 |
| Nomic-Embed-v2-MoE | 0.0 | 22.9 | 97.2 | 95.3 – 98.3 |
| Bilge-Embedding-1B (TÜBİTAK) | 0.0 | 16.0 | 97.2 | 96.5 – 98.3 |
| Multilingual-E5-Large | 0.0 | 0.0 | 96.99 | 95.3 – 97.9 |
| EmbeddingGemma-2 (Text) | 0.0 | 2.4 | 97.12 | 96.5 – 97.9 |
| BGE-M3 (BAAI) | 0.0 | 7.1 | 96.1 | 94.1 – 97.5 |

## 10. Sabit Girdili Hız, Gecikme, Bellek ve Depolama
| Model | Parametre | Vektör Boyutu | Dtype | Toplu Hız (chunk/sn) | Toplu Hız (token/sn) | Tek Sorgu Medyan (ms) | Tek Sorgu P95 (ms) | GPU Bellek (MB) | 1M Chunk FP32 (GB) | 1M Chunk FP16 (GB) | 1M Chunk int8 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Multilingual-E5-Large | 560M | 1024 | bfloat16 | 181.5 | 47298.0 | 13.0 | 19.4 | 1266.9 | 3.81 | 1.91 | 0.95 |
| BGE-M3 (BAAI) | 568M | 1024 | bfloat16 | 183.5 | 47456.0 | 12.7 | 15.7 | 1281.2 | 3.81 | 1.91 | 0.95 |
| EmbeddingGemma-2 (Text) | 270M (text) | 768 | bfloat16 | 84.3 | 25787.0 | 37.6 | 48.7 | 1722.5 | 2.86 | 1.43 | 0.72 |
| Nomic-Embed-v2-MoE | 475M (305M aktif) | 768 | bfloat16 | 47.1 | 12383.0 | 26.8 | 27.7 | 2109.5 | 2.86 | 1.43 | 0.72 |
| Bilge-Embedding-1B (TÜBİTAK) | 1.3B (Türkçe) | 2048 | bfloat16 | 88.4 | 18632.0 | 12.7 | 15.5 | 2844.4 | 7.63 | 3.81 | 1.91 |
| Qwen3-Embedding-4B | 4B | 2560 | bfloat16 | 14.3 | 5133.0 | 31.1 | 39.5 | 8594.9 | 9.54 | 4.77 | 2.38 |

## 11. Türkçe Tokenizer Verimliliği
| Model | Etkin Max Token | fiue.pdf Token | sut.pdf Token | Birleşik Toplam Token | fiue Token/Kelime | Birleşik Token/Kelime |
| --- | --- | --- | --- | --- | --- | --- |
| Multilingual-E5-Large | 512 | 12678 | 238026 | 250704 | 2.165 | 1.895 |
| BGE-M3 (BAAI) | 8192 | 12678 | 238026 | 250704 | 2.165 | 1.895 |
| EmbeddingGemma-2 (Text) | 8192 | 16194 | 290873 | 307067 | 2.766 | 2.321 |
| Nomic-Embed-v2-MoE | 512 | 12678 | 238026 | 250704 | 2.165 | 1.895 |
| Bilge-Embedding-1B (TÜBİTAK) | 8192 | 10765 | 205631 | 216396 | 1.839 | 1.635 |
| Qwen3-Embedding-4B | 32768 | 18312 | 342871 | 361183 | 3.128 | 2.729 |

## 12. Modellerin Top-20 Yakalamada En Çok Ayrıştığı 8 Test Sorusu
| ID | Belge | Kategori | Soru | Beklenen Madde | Qwen3-Embedding-4B | Nomic-Embed-v2-MoE | Bilge-Embedding-1B (TÜBİTAK) | Multilingual-E5-Large | EmbeddingGemma-2 (Text) | BGE-M3 (BAAI) | BM25 (Kelime Temelli) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S077 | SUT | Günlük Türkçe / Paraphrase | Asıl hastalığın ilacı mideye dokunmasın ya da yan etki yapmasın diye yanına eklenen koruyucu ilaç için doktorun kağıda ayrı bir hastalık adı daha yazması şart mıdır? | sut::4.1.1 | Top-20'de (#1, sut::4.1.1) | Top-20 Dışı (#33) | Top-20 Dışı (#32) | Top-20'de (#1, sut::4.1.1) | Kaçtı (>50) | Top-20 Dışı (#28) | Top-20'de (#12, sut::4.2.14.C) |
| S084 | SUT | Günlük Türkçe / Paraphrase | Hamilelik boyunca kan sulandırıcı iğne kullanması gereken anne adayına kadın doğum doktoru tek seferde en uzun kaç aylık rapor çıkarabilir? | sut::4.2.7 | Top-20'de (#1, sut::4.2.7) | Top-20'de (#3, sut::4.2.37.A) | Kaçtı (>50) | Top-20'de (#3, sut::2.4.4.İ-1-2) | Top-20'de (#1, sut::4.2.7) | Top-20'de (#12, sut::4.2.37.A) | Top-20'de (#11, sut::4.2.17.A) |
| S094 | SUT | Günlük Türkçe / Paraphrase | Hastanede yatan hastaya günlük verilen haplar hizmet döküm listesine kutu olarak mı yoksa içtiği adet üzerinden mi işlenir? | sut::5.3.1.C | Top-20'de (#3, sut::4.1.2) | Top-20'de (#1, sut::5.3.1.C) | Top-20'de (#1, sut::5.3.1.C) | Kaçtı (>50) | Top-20'de (#5, sut::4.1.6) | Top-20'de (#3, sut::4.1.2) | Top-20'de (#1, sut::5.3.1.C) |
| S068 | SUT | Günlük Türkçe / Paraphrase | Sevk edildiği şehirdeki hastaneye gittiğinde o bölümün doktoru olmadığı için muayene olamadan geri dönen hastanın yol parası hangi şartla ödenir? | sut::2.6.9 | Top-20'de (#2, sut::2.6.1.A) | Top-20'de (#1, sut::2.6.9) | Top-20'de (#7, sut::2.6.1) | Top-20'de (#1, sut::2.6.9) | Top-20'de (#5, sut::2.6.2) | Top-20'de (#2, sut::2.6.1.B-3) | Top-20 Dışı (#28) |
| S076 | SUT | Günlük Türkçe / Paraphrase | Tuvalet kontrolü olmayan hastalarda devletin aylık bez ödemesi günlük en çok kaç adet bez üzerinden hesaplanır? | sut::3.3.34 | Top-20'de (#1, sut::3.3.34) | Top-20'de (#2, sut::3.3.34) | Top-20'de (#1, sut::3.3.34) | Top-20'de (#2, sut::2.2.1.B-1) | Top-20'de (#1, sut::3.3.34) | Top-20'de (#2, sut::3.3.34) | Top-20 Dışı (#42) |
| S079 | SUT | Günlük Türkçe / Paraphrase | Köylere mobil araçla giden aile doktorunun bilgisayar sistemi yokken kağıda elle yazdığı ilaç listesi eczanede geçerli sayılır mı? | sut::4.1.5 | Top-20'de (#2, sut::3.3.3.Ç) | Top-20'de (#17, sut::6.3.3) | Top-20'de (#1, sut::4.1.5) | Top-20'de (#5, sut::4.1.5) | Top-20'de (#2, sut::4.1.4) | Top-20'de (#3, sut::3.3.3.Ç) | Top-20 Dışı (#39) |
| Q19 | FIUE | Günlük Türkçe / Paraphrase | Nefes ölçüm testi değerleri düşük çıkan hastada solunum yolunu uyarma testi ödenir mi? | fiue::GÖĞÜS HASTALIKLARI | Top-20'de (#8, sut::3.3.6.B) | Top-20'de (#6, sut::3.3.6.A-1) | Top-20'de (#5, sut::3.3.6.A-1) | Top-20'de (#7, sut::3.3.6.A-1) | Top-20'de (#19, sut::3.3.6.A-1) | Kaçtı (>50) | Top-20'de (#1, fiue::GÖĞÜS HASTALIKLARI) |
| S071 | SUT | Günlük Türkçe / Paraphrase | Göz hastalığı sebebiyle raporla lens kullanan kişilerin lens temizleme ve saklama suyunu SGK karşılar mı? | sut::3.3.3.C | Top-20'de (#2, sut::3.3.3.C) | Top-20'de (#6, sut::4.2.33.D) | Top-20'de (#1, sut::3.3.3.C) | Top-20'de (#9, sut::3.3.3) | Top-20'de (#2, sut::3.3.3.C) | Top-20 Dışı (#38) | Top-20'de (#4, fiue::GÖZ HASTALIKLARI) |