# Türkçe Embedding Modelleri Benchmark v3 — Yönetici Özet Raporu

- **Tarih:** 2026-12-16 07:00 | **Mod:** `full` | **Git Commit:** `offline/unknown`
- **Ortam & Donanım:** watsonx.ai (`CUDA` — NVIDIA H200 MIG 1g.18gb)
- **Birleşik Mevzuat Korpusu:** `fiue.pdf` (16 syf, 32 bölüm) + `sut.pdf` (258 syf, 423 aktif madde) = **274 sayfa, 455 bölüm/madde, 132,327 kelime** (`P3_Standart`: 1262 metin parçası)
- **Soru Kümesi:** Toplam **200** soru (54 cevaplı Dev + 126 cevaplı Test + 20 Cevapsız) ve **30** Türkçe anlamsal benzerlik cümle çifti

## 1. Tek Bakışta Sonuç
> Birleşik mevzuat (fiue + sut) test kümesinde (126 cevaplı soru) en yüksek arama skorunu Qwen3-Embedding-4B (MRR@10 = 0.882 [%95 Güven Aralığı: 0.831–0.927]) elde etmiş olmakla birlikte, üst gruptaki [Qwen3-Embedding-4B, Nomic-Embed-v2-MoE, Multilingual-E5-Large, BGE-M3 (BAAI), Bilge-Embedding-1B (TÜBİTAK), EmbeddingGemma-2 (Text)] modelleri arasındaki arama başarımı farkı istatistiksel olarak anlamlı değildir (p ≥ 0,05; küçük puan farkları örneklem yanılma payı içinde kaldığından tümü Grup A başarı kümesindedir). Bu nedenle nihai model seçimi yalnızca küçük MRR puan farkına değil; uzun metin kapasitesi (8K–32K), Türkçe token verimliliği, vektör depolama maliyeti ve sorgu yanıt hızı dengesine dayandırılmalıdır.

## 2. Ana Sonuç Tablosu (Ortak Sabit Profil `P3_Standart`, Test Kümesi)
| Sistem | Başarı Grubu | Retrieval Kalite Skoru (100) | Test MRR@10 | MRR@10 %95 Güven Aralığı | Test Hit@1 (%) | Test Hit@5 (%) | Test Recall@20 (%) | Test nDCG@10 | Kural MRR@10 | Günlük TR MRR@10 | Çeldiricili MRR@10 | Düşük Örtüşme MRR@10 | Hibrit (RRF) MRR@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-Embedding-4B | A | 90.99 | 0.8816 | [0.831 – 0.927] | 82.5 | 95.2 | 97.6 | 0.9014 | 0.9107 | 0.8056 | 0.9286 | 0.8047 | 0.9175 |
| Nomic-Embed-v2-MoE | A | 87.9 | 0.8513 | [0.797 – 0.902] | 79.4 | 92.1 | 97.6 | 0.8782 | 0.9444 | 0.6577 | 0.9518 | 0.7333 | 0.9027 |
| Multilingual-E5-Large | A | 87.71 | 0.848 | [0.794 – 0.899] | 78.6 | 92.1 | 96.8 | 0.8728 | 0.9036 | 0.6882 | 0.9524 | 0.7446 | 0.8877 |
| BM25 (Kelime Temelli) | A | 87.68 | 0.8476 | [0.789 – 0.900] | 79.4 | 92.1 | 95.2 | 0.8628 | 0.9643 | 0.6459 | 0.9325 | 0.752 | 0.8476 |
| BGE-M3 (BAAI) | A | 86.52 | 0.8229 | [0.766 – 0.877] | 74.6 | 92.9 | 95.6 | 0.8502 | 0.8877 | 0.6358 | 0.9452 | 0.699 | 0.8916 |
| Bilge-Embedding-1B (TÜBİTAK) | A | 86.26 | 0.8187 | [0.762 – 0.872] | 73.8 | 92.9 | 96.8 | 0.8475 | 0.8571 | 0.6981 | 0.9008 | 0.7107 | 0.8845 |
| EmbeddingGemma-2 (Text) | A | 85.99 | 0.8247 | [0.765 – 0.881] | 76.2 | 91.3 | 96.8 | 0.8504 | 0.8371 | 0.6786 | 0.9583 | 0.7037 | 0.8863 |

## 3. Geliştirme (Dev) Kümesinde Seçilen Model-Optimum Profil Tablosu (Test Kümesi)
| Sistem | Profil | Seçilen Sorgu Yönergesi (Dev) | Kırpılan Chunk | Dev MRR@10 | Test MRR@10 | MRR@10 %95 Güven Aralığı | Test Hit@1 (%) | Test Hit@5 (%) | Test Recall@20 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nomic-Embed-v2-MoE | 120w / 20w (Kısa) | Resmî Önek (search_query:) | 0 | 0.8192 | 0.8774 | [0.827 – 0.924] | 82.5 | 94.4 | 97.4 |
| Qwen3-Embedding-4B | 240w / 45w (Orta-Uzun) | Resmî Genel Sorgu (prompt_name='query') | 0 | 0.9367 | 0.8561 | [0.802 – 0.905] | 79.4 | 92.9 | 97.2 |
| BM25 (Kelime Temelli) | 240w / 45w (Orta-Uzun) | BM25 (Türkçe F5 Önek Kök) | 0 | 0.811 | 0.8543 | [0.798 – 0.905] | 80.2 | 92.1 | 98.0 |
| Multilingual-E5-Large | 160w / 30w (Standart) | Resmî Önek (query:) | 0 | 0.892 | 0.848 | [0.793 – 0.899] | 78.6 | 92.1 | 96.8 |
| EmbeddingGemma-2 (Text) | 400w / 75w (Uzun Bağlam) | Resmî SearchQuery | 0 | 0.8435 | 0.8373 | [0.782 – 0.889] | 76.2 | 92.1 | 95.2 |
| Bilge-Embedding-1B (TÜBİTAK) | 400w / 75w (Uzun Bağlam) | Resmî Mevzuat Yönergesi | 0 | 0.8997 | 0.8261 | [0.766 – 0.882] | 77.0 | 92.1 | 98.0 |
| BGE-M3 (BAAI) | 240w / 45w (Orta-Uzun) | Resmî Öneksiz Sorgu | 0 | 0.8534 | 0.7993 | [0.738 – 0.857] | 72.2 | 88.1 | 95.2 |

## 4. İkili Model Karşılaştırmaları ve İstatistiksel Fark Analizi
| Sistem A | Sistem B | Karşılaştırma Türü | MRR@10 Puan Farkı (A − B) | Farkın %95 Güven Aralığı | 1. Sıra Üstünlüğü (A / B Soru) | p-Değeri (Düzeltilmiş) | İstatistiksel Sonuç (p < 0,05) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-Embedding-4B | Nomic-Embed-v2-MoE | Embedding Modelleri Arası | 0.0303 | [-0.015 – +0.076] | 11 / 7 | 1.0 | Fark Yok (Eşdeğer) |
| Qwen3-Embedding-4B | Multilingual-E5-Large | Embedding Modelleri Arası | 0.0336 | [-0.005 – +0.073] | 11 / 6 | 1.0 | Fark Yok (Eşdeğer) |
| Qwen3-Embedding-4B | BM25 (Kelime Temelli) | BM25 Kelime Araması ile | 0.0341 | [-0.025 – +0.093] | 15 / 11 | 1.0 | Fark Yok (Eşdeğer) |
| Qwen3-Embedding-4B | BGE-M3 (BAAI) | Embedding Modelleri Arası | 0.0587 | [+0.017 – +0.104] | 14 / 4 | 0.1455 | Fark Yok (Eşdeğer) |
| Qwen3-Embedding-4B | Bilge-Embedding-1B (TÜBİTAK) | Embedding Modelleri Arası | 0.0629 | [+0.017 – +0.113] | 16 / 5 | 0.1455 | Fark Yok (Eşdeğer) |
| Qwen3-Embedding-4B | EmbeddingGemma-2 (Text) | Embedding Modelleri Arası | 0.0569 | [+0.014 – +0.102] | 12 / 4 | 0.1534 | Fark Yok (Eşdeğer) |
| Nomic-Embed-v2-MoE | Multilingual-E5-Large | Embedding Modelleri Arası | 0.0033 | [-0.041 – +0.048] | 9 / 8 | 1.0 | Fark Yok (Eşdeğer) |
| Nomic-Embed-v2-MoE | BM25 (Kelime Temelli) | BM25 Kelime Araması ile | 0.0037 | [-0.047 – +0.052] | 10 / 10 | 1.0 | Fark Yok (Eşdeğer) |
| Nomic-Embed-v2-MoE | BGE-M3 (BAAI) | Embedding Modelleri Arası | 0.0284 | [-0.013 – +0.072] | 12 / 6 | 1.0 | Fark Yok (Eşdeğer) |
| Nomic-Embed-v2-MoE | Bilge-Embedding-1B (TÜBİTAK) | Embedding Modelleri Arası | 0.0326 | [-0.016 – +0.082] | 14 / 7 | 1.0 | Fark Yok (Eşdeğer) |
| Nomic-Embed-v2-MoE | EmbeddingGemma-2 (Text) | Embedding Modelleri Arası | 0.0266 | [-0.019 – +0.074] | 11 / 7 | 1.0 | Fark Yok (Eşdeğer) |
| Multilingual-E5-Large | BM25 (Kelime Temelli) | BM25 Kelime Araması ile | 0.0005 | [-0.057 – +0.058] | 12 / 13 | 1.0 | Fark Yok (Eşdeğer) |
| Multilingual-E5-Large | BGE-M3 (BAAI) | Embedding Modelleri Arası | 0.0251 | [-0.014 – +0.066] | 12 / 7 | 1.0 | Fark Yok (Eşdeğer) |
| Multilingual-E5-Large | Bilge-Embedding-1B (TÜBİTAK) | Embedding Modelleri Arası | 0.0294 | [-0.026 – +0.085] | 16 / 10 | 1.0 | Fark Yok (Eşdeğer) |
| Multilingual-E5-Large | EmbeddingGemma-2 (Text) | Embedding Modelleri Arası | 0.0234 | [-0.030 – +0.078] | 13 / 10 | 1.0 | Fark Yok (Eşdeğer) |
| BM25 (Kelime Temelli) | BGE-M3 (BAAI) | BM25 Kelime Araması ile | 0.0246 | [-0.025 – +0.075] | 13 / 7 | 1.0 | Fark Yok (Eşdeğer) |
| BM25 (Kelime Temelli) | Bilge-Embedding-1B (TÜBİTAK) | BM25 Kelime Araması ile | 0.0289 | [-0.028 – +0.087] | 17 / 10 | 1.0 | Fark Yok (Eşdeğer) |
| BM25 (Kelime Temelli) | EmbeddingGemma-2 (Text) | BM25 Kelime Araması ile | 0.0229 | [-0.039 – +0.084] | 16 / 12 | 1.0 | Fark Yok (Eşdeğer) |
| BGE-M3 (BAAI) | Bilge-Embedding-1B (TÜBİTAK) | Embedding Modelleri Arası | 0.0042 | [-0.045 – +0.054] | 13 / 12 | 1.0 | Fark Yok (Eşdeğer) |
| BGE-M3 (BAAI) | EmbeddingGemma-2 (Text) | Embedding Modelleri Arası | -0.0018 | [-0.054 – +0.051] | 10 / 12 | 1.0 | Fark Yok (Eşdeğer) |
| Bilge-Embedding-1B (TÜBİTAK) | EmbeddingGemma-2 (Text) | Embedding Modelleri Arası | -0.006 | [-0.058 – +0.045] | 11 / 14 | 1.0 | Fark Yok (Eşdeğer) |

## 5. Hibrit Arama (Embedding + BM25) Etkisi
| Model | Dense Test MRR@10 | BM25 Test MRR@10 | Hibrit (RRF) Test MRR@10 | Hibrit Kazanç (MRR@10) | Dense Hit@5 (%) | Hibrit Hit@5 (%) | Dense Kural MRR@10 | Hibrit Kural MRR@10 | Dense Günlük TR MRR@10 | Hibrit Günlük TR MRR@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Multilingual-E5-Large | 0.848 | 0.8476 | 0.8877 | 0.0396 | 92.1 | 94.4 | 0.9036 | 0.9365 | 0.6882 | 0.7504 |
| BGE-M3 (BAAI) | 0.8229 | 0.8476 | 0.8916 | 0.0687 | 92.9 | 92.9 | 0.8877 | 0.9627 | 0.6358 | 0.736 |
| EmbeddingGemma-2 (Text) | 0.8247 | 0.8476 | 0.8863 | 0.0616 | 91.3 | 95.2 | 0.8371 | 0.9464 | 0.6786 | 0.7641 |
| Nomic-Embed-v2-MoE | 0.8513 | 0.8476 | 0.9027 | 0.0514 | 92.1 | 95.2 | 0.9444 | 0.9643 | 0.6577 | 0.7755 |
| Bilge-Embedding-1B (TÜBİTAK) | 0.8187 | 0.8476 | 0.8845 | 0.0658 | 92.9 | 95.2 | 0.8571 | 0.9484 | 0.6981 | 0.7567 |
| Qwen3-Embedding-4B | 0.8816 | 0.8476 | 0.9175 | 0.0359 | 95.2 | 95.2 | 0.9107 | 0.9444 | 0.8056 | 0.8476 |

## 6. Belge Havuzu Ölçek Etkisi (`fiue` 16 Sayfa → `fiue + sut` 274 Sayfa)
| Sistem | fiue Soruları (Sadece fiue, 55 ch) Test MRR@10 | fiue Soruları (Birleşik fiue+sut, 1262 ch) Test MRR@10 | Ölçek Farkı (MRR@10) | SUT Soruları (Birleşik fiue+sut) Test MRR@10 |
| --- | --- | --- | --- | --- |
| Multilingual-E5-Large | 0.7678 | 0.6757 | -0.092 | 0.8886 |
| BGE-M3 (BAAI) | 0.7441 | 0.6144 | -0.1297 | 0.872 |
| EmbeddingGemma-2 (Text) | 0.7612 | 0.6056 | -0.1556 | 0.8762 |
| Nomic-Embed-v2-MoE | 0.8337 | 0.7157 | -0.1181 | 0.8832 |
| Bilge-Embedding-1B (TÜBİTAK) | 0.8046 | 0.6507 | -0.1539 | 0.8582 |
| Qwen3-Embedding-4B | 0.874 | 0.6858 | -0.1882 | 0.9277 |
| BM25 (Kelime Temelli) | 0.9062 | 0.8333 | -0.0729 | 0.8509 |

## 7. Kapsam Dışı / Cevapsız Soru Filtreleme ve Türkçe Anlamsal Benzerlik
| Sistem | Cevapsız Ayırma ROC-AUC (Test) | Cevapsız Ayırma ROC-AUC (Tüm 200 Soru) | Benzerlik Karar Eşiği | Test Cevaplı Kapsama (%) | Test Yanlış Cevap Verme Oranı (%) | Anlam Ayrımı ROC-AUC (30 Çift) | Uzman Puanı Sıralama Korelasyonu (30 Çift) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Multilingual-E5-Large | 0.9478 | 0.9681 | 0.8378 | 96.8 | 28.6 | 0.5733 | 0.2417 |
| BGE-M3 (BAAI) | 0.941 | 0.9592 | 0.5872 | 88.1 | 21.4 | 0.6311 | 0.3079 |
| EmbeddingGemma-2 (Text) | 0.9722 | 0.98 | 0.7312 | 96.8 | 21.4 | 0.6222 | 0.3217 |
| Nomic-Embed-v2-MoE | 0.9303 | 0.9569 | 0.5006 | 92.1 | 28.6 | 0.5156 | 0.1412 |
| Bilge-Embedding-1B (TÜBİTAK) | 0.9563 | 0.975 | 0.537 | 92.9 | 21.4 | 0.9289 | 0.7135 |
| Qwen3-Embedding-4B | 0.9802 | 0.9861 | 0.5432 | 99.2 | 57.1 | 0.7733 | 0.5513 |
| BM25 (Kelime Temelli) | 0.8339 | 0.8544 | 20.3456 | 87.3 | 71.4 | nan | nan |

## 8. Farklı Kurumsal Öncelik Senaryolarında Sıralama Kararlılığı (1.000 Senaryo)
| Model | Mevcut Skorlarla 1. Olma (%) | Yanılma Payı Dahil 1. Olma (%) | Senaryo Medyan Skoru | Senaryo Skor Aralığı |
| --- | --- | --- | --- | --- |
| Qwen3-Embedding-4B | 100.0 | 93.9 | 86.58 | 80.7 – 94.8 |
| Nomic-Embed-v2-MoE | 0.0 | 3.0 | 81.1 | 66.5 – 91.4 |
| Multilingual-E5-Large | 0.0 | 1.7 | 81.32 | 69.4 – 91.4 |
| BGE-M3 (BAAI) | 0.0 | 0.0 | 78.53 | 64.2 – 92.0 |
| Bilge-Embedding-1B (TÜBİTAK) | 0.0 | 1.2 | 79.56 | 70.1 – 92.2 |
| EmbeddingGemma-2 (Text) | 0.0 | 0.2 | 79.59 | 68.3 – 90.6 |

## 9. Sabit Girdili Hız, Gecikme, Bellek ve Depolama
| Model | Parametre | Vektör Boyutu | Dtype | Toplu Hız (chunk/sn) | Toplu Hız (token/sn) | Tek Sorgu Medyan (ms) | Tek Sorgu P95 (ms) | GPU Bellek (MB) | 1M Chunk FP32 (GB) | 1M Chunk FP16 (GB) | 1M Chunk int8 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Multilingual-E5-Large | 560M | 1024 | bfloat16 | 181.8 | 47396.0 | 12.7 | 19.4 | 1266.9 | 3.81 | 1.91 | 0.95 |
| BGE-M3 (BAAI) | 568M | 1024 | bfloat16 | 183.9 | 47569.0 | 8.6 | 15.7 | 1281.2 | 3.81 | 1.91 | 0.95 |
| EmbeddingGemma-2 (Text) | 270M (text) | 768 | bfloat16 | 83.2 | 25434.0 | 33.0 | 45.3 | 1722.5 | 2.86 | 1.43 | 0.72 |
| Nomic-Embed-v2-MoE | 475M (305M aktif) | 768 | bfloat16 | 47.0 | 12343.0 | 26.6 | 29.2 | 2109.5 | 2.86 | 1.43 | 0.72 |
| Bilge-Embedding-1B (TÜBİTAK) | 1.3B (Türkçe) | 2048 | bfloat16 | 88.2 | 18602.0 | 12.8 | 17.0 | 2844.4 | 7.63 | 3.81 | 1.91 |
| Qwen3-Embedding-4B | 4B | 2560 | bfloat16 | 14.3 | 5122.0 | 30.6 | 39.2 | 8594.9 | 9.54 | 4.77 | 2.38 |

## 10. Türkçe Tokenizer Verimliliği
| Model | Etkin Max Token | fiue.pdf Token | sut.pdf Token | Birleşik Toplam Token | fiue Token/Kelime | Birleşik Token/Kelime |
| --- | --- | --- | --- | --- | --- | --- |
| Multilingual-E5-Large | 512 | 12678 | 238026 | 250704 | 2.165 | 1.895 |
| BGE-M3 (BAAI) | 8192 | 12678 | 238026 | 250704 | 2.165 | 1.895 |
| EmbeddingGemma-2 (Text) | 8192 | 16194 | 290873 | 307067 | 2.766 | 2.321 |
| Nomic-Embed-v2-MoE | 512 | 12678 | 238026 | 250704 | 2.165 | 1.895 |
| Bilge-Embedding-1B (TÜBİTAK) | 8192 | 10765 | 205631 | 216396 | 1.839 | 1.635 |
| Qwen3-Embedding-4B | 32768 | 18312 | 342871 | 361183 | 3.128 | 2.729 |

## 11. Modellerin En Çok Ayrıştığı 8 Test Sorusu
| ID | Belge | Kategori | Soru | Beklenen Madde | Qwen3-Embedding-4B | Nomic-Embed-v2-MoE | Multilingual-E5-Large | BM25 (Kelime Temelli) | BGE-M3 (BAAI) | Bilge-Embedding-1B (TÜBİTAK) | EmbeddingGemma-2 (Text) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q08 | FIUE | Doğrudan Kural | ANA sonucu pozitif olmadan anti-ENA tetkiki ödenir mi? | fiue::ENFEKSİYON HASTALIKLARI VE KLİNİK MİKROBİYOLOJİ | #1 (fiue::ENFEKSİYON HASTALIKLARI VE KLİNİK MİKROBİYOLOJİ) | #1 (fiue::ENFEKSİYON HASTALIKLARI VE KLİNİK MİKROBİYOLOJİ) | #1 (fiue::ENFEKSİYON HASTALIKLARI VE KLİNİK MİKROBİYOLOJİ) | #1 (fiue::ENFEKSİYON HASTALIKLARI VE KLİNİK MİKROBİYOLOJİ) | #1 (fiue::ENFEKSİYON HASTALIKLARI VE KLİNİK MİKROBİYOLOJİ) | #11 (fiue::RADYOLOJİ) | #17 (sut::4.2.1.C-7) |
| S077 | SUT | Günlük Türkçe / Paraphrase | Asıl hastalığın ilacı mideye dokunmasın ya da yan etki yapmasın diye yanına eklenen koruyucu ilaç için doktorun kağıda ayrı bir hastalık adı daha yazması şart mıdır? | sut::4.1.1 | #1 (sut::4.1.1) | >20 (sut::4.1.4) | #1 (sut::4.1.1) | #12 (sut::4.2.14.C) | >20 (sut::4.1.4) | >20 (sut::4.1.3) | >20 (sut::4.2) |
| S061 | SUT | Günlük Türkçe / Paraphrase | Sobadan sızan gazla zehirlenip acilen basınçlı oksijen kabinine alınan hasta için önceden kurul kağıdı çıkarılmış olması şartı aranır mı? | sut::2.4.4.B | #1 (sut::2.4.4.B) | #6 (sut::3.3.6.B) | #5 (sut::3.3.6.B) | #1 (sut::2.4.4.B) | #9 (sut::3.3.6.B) | #10 (sut::3.3.6.B) | #1 (sut::2.4.4.B) |
| S084 | SUT | Günlük Türkçe / Paraphrase | Hamilelik boyunca kan sulandırıcı iğne kullanması gereken anne adayına kadın doğum doktoru tek seferde en uzun kaç aylık rapor çıkarabilir? | sut::4.2.7 | #1 (sut::4.2.7) | #3 (sut::4.2.37.A) | #3 (sut::2.4.4.İ-1-2) | #11 (sut::4.2.17.A) | #12 (sut::4.2.37.A) | >20 (sut::4.2.15.A) | #1 (sut::4.2.7) |
| Q22 | FIUE | Günlük Türkçe / Paraphrase | Burun sırtında şekil düzeltmek için ezilerek konulan kıkırdak parçaları estetik sayılıp kesintiye girer mi? | fiue::PLASTİK VE REKONSTRÜKTİF CERRAHİ | #1 (fiue::PLASTİK VE REKONSTRÜKTİF CERRAHİ) | #1 (fiue::PLASTİK VE REKONSTRÜKTİF CERRAHİ) | #15 (sut::3.3.4.A) | #1 (fiue::PLASTİK VE REKONSTRÜKTİF CERRAHİ) | #5 (sut::3.3.23) | #1 (fiue::PLASTİK VE REKONSTRÜKTİF CERRAHİ) | #1 (fiue::PLASTİK VE REKONSTRÜKTİF CERRAHİ) |
| S072 | SUT | Günlük Türkçe / Paraphrase | Şeker hastasının elinde ilacı varken doktor kağıda yalnızca kaleme takılan tek kullanımlık ince iğne uçlarını yazarsa eczaneden karşılanır mı? | sut::3.3.5 | #1 (sut::3.3.5) | #5 (sut::4.1.4) | #1 (sut::3.3.5) | #1 (sut::3.3.5) | #1 (sut::3.3.5) | #2 (sut::4.1.2) | #17 (sut::3.3.2) |
| S092 | SUT | Günlük Türkçe / Paraphrase | Ameliyat olacak hastanın yakınlarına hastane tarafından dışarıdan kan buldurulup para ödetilirse SGK bu masrafı aileye geri ödeyip hastaneden tahsil eder mi? | sut::4.6 | #1 (sut::4.6) | #1 (sut::4.6) | #1 (sut::4.6) | #5 (sut::2.4.2.B-1) | #1 (sut::4.6) | #2 (sut::3.3.19) | #15 (sut::2.5.3.C-1) |
| S094 | SUT | Günlük Türkçe / Paraphrase | Hastanede yatan hastaya günlük verilen haplar hizmet döküm listesine kutu olarak mı yoksa içtiği adet üzerinden mi işlenir? | sut::5.3.1.C | #3 (sut::4.1.2) | #1 (sut::5.3.1.C) | >20 (sut::4.1.2) | #1 (sut::5.3.1.C) | #3 (sut::4.1.2) | #1 (sut::5.3.1.C) | #5 (sut::4.1.6) |