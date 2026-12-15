# Türkçe Embedding Modelleri Benchmark v3 — Yönetici Özet Raporu

- **Tarih:** 2026-12-15 06:10 | **Mod:** `full` | **Git Commit:** `offline/unknown`
- **Ortam & Donanım:** watsonx.ai (`CUDA` — NVIDIA H200 MIG 1g.18gb)
- **Birleşik Mevzuat Korpusu:** `fiue.pdf` (16 syf, 32 bölüm) + `sut.pdf` (258 syf, 423 aktif madde) = **274 sayfa, 455 bölüm/madde, 132,327 kelime** (`P3_Standart`: 1262 chunk)
- **Soru Kümesi:** Toplam **200** soru (54 cevaplı Dev + 126 cevaplı Test + 20 Cevapsız) ve **30** dereceli STS çifti

## 1. Tek Bakışta Sonuç
> Birleşik mevzuat (fiue + sut) test kümesinde (126 cevaplı soru) en yüksek nokta skoru Nomic-Embed-v2-MoE (MRR@10 = 0.851 [%95 CI: 0.797–0.902]) elde etmiş olmakla birlikte, üst gruptaki [Nomic-Embed-v2-MoE, Multilingual-E5-Large, Bilge-Embedding-1B (TÜBİTAK), EmbeddingGemma-2 (Text)] modelleri arasındaki retrieval farkı istatistiksel olarak anlamlı değildir (Holm düzeltmeli permütasyon p ≥ 0,05; Grup A eşdeğerlik kümesi). Bu nedenle nihai model seçimi yalnızca ham MRR farkına değil; uzun bağlam (8K), Türkçe token verimliliği, depolama bütçesi (FP16/int8/MRL) ve sorgu gecikmesi takasına dayandırılmalıdır.

## 2. Ana Sonuç Tablosu (Ortak Sabit Profil `P3_Standart`, Test Kümesi)
| Sistem | İstatistik Grubu | Retrieval Kalite Skoru (100) | Test MRR@10 | MRR@10 %95 CI | Test Hit@1 (%) | Test Hit@5 (%) | Test Recall@20 (%) | Test nDCG@10 | Kural MRR@10 | Günlük TR MRR@10 | Çeldiricili MRR@10 | Düşük Örtüşme MRR@10 | Hibrit (RRF) MRR@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nomic-Embed-v2-MoE | A | 87.9 | 0.8513 | [0.797 – 0.902] | 79.4 | 92.1 | 97.6 | 0.8782 | 0.9444 | 0.6577 | 0.9518 | 0.7333 | 0.9027 |
| Multilingual-E5-Large | A | 87.71 | 0.848 | [0.794 – 0.899] | 78.6 | 92.1 | 96.8 | 0.8728 | 0.9036 | 0.6882 | 0.9524 | 0.7446 | 0.8877 |
| BM25 (Kelime Temelli) | A | 87.68 | 0.8476 | [0.789 – 0.900] | 79.4 | 92.1 | 95.2 | 0.8628 | 0.9643 | 0.6459 | 0.9325 | 0.752 | 0.8476 |
| Bilge-Embedding-1B (TÜBİTAK) | A | 86.26 | 0.8187 | [0.762 – 0.872] | 73.8 | 92.9 | 96.8 | 0.8475 | 0.8571 | 0.6981 | 0.9008 | 0.7107 | 0.8845 |
| EmbeddingGemma-2 (Text) | A | 85.99 | 0.8247 | [0.765 – 0.881] | 76.2 | 91.3 | 96.8 | 0.8504 | 0.8371 | 0.6786 | 0.9583 | 0.7037 | 0.8863 |

## 3. Dev Kümesinde Seçilen Model-Optimum Profil Tablosu (Test Kümesi)
| Sistem | Profil | Seçilen Sorgu Yönergesi (Dev) | Kırpılan Chunk | Dev MRR@10 | Test MRR@10 | MRR@10 %95 CI | Test Hit@1 (%) | Test Hit@5 (%) | Test Recall@20 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nomic-Embed-v2-MoE | 120w / 20w (Kısa) | Resmî Önek (search_query:) | 0 | 0.8192 | 0.8774 | [0.827 – 0.924] | 82.5 | 94.4 | 97.4 |
| BM25 (Kelime Temelli) | 240w / 45w (Orta-Uzun) | BM25 (Türkçe F5 Önek Kök) | 0 | 0.811 | 0.8543 | [0.798 – 0.905] | 80.2 | 92.1 | 98.0 |
| Multilingual-E5-Large | 160w / 30w (Standart) | Resmî Önek (query:) | 0 | 0.892 | 0.848 | [0.793 – 0.899] | 78.6 | 92.1 | 96.8 |
| EmbeddingGemma-2 (Text) | 400w / 75w (Uzun Bağlam) | Resmî SearchQuery | 0 | 0.8435 | 0.8373 | [0.782 – 0.889] | 76.2 | 92.1 | 95.2 |
| Bilge-Embedding-1B (TÜBİTAK) | 400w / 75w (Uzun Bağlam) | Resmî Mevzuat Yönergesi | 0 | 0.8997 | 0.8261 | [0.766 – 0.882] | 77.0 | 92.1 | 98.0 |

## 4. Sistem Çiftleri İstatistiksel Anlamlılık Testleri (Holm Düzeltmeli)
| Sistem A | Sistem B | Key_A | Key_B | Kapsam | ΔMRR@10 (A - B) | %95 CI Alt | %95 CI Üst | Permütasyon p (Ham) | Permütasyon p (Holm) | Hit@1 Üstünlük (A>B / B>A) | McNemar Exact p (Ham) | Anlamlı Fark (Holm p < 0.05) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nomic-Embed-v2-MoE | Multilingual-E5-Large | nomic-v2 | e5-large | Embedding Çifti (6'lı Holm) | 0.0033 | -0.0403 | 0.0464 | 0.8896 | 1.0 | 9 / 8 | 1.0 | Hayır (Eşdeğer) |
| Nomic-Embed-v2-MoE | BM25 (Kelime Temelli) | nomic-v2 | bm25 | BM25 Karşılaştırması (10'lu Holm) | 0.0037 | -0.0451 | 0.054 | 0.8865 | 1.0 | 10 / 10 | 1.0 | Hayır (Eşdeğer) |
| Nomic-Embed-v2-MoE | Bilge-Embedding-1B (TÜBİTAK) | nomic-v2 | bilge-1b | Embedding Çifti (6'lı Holm) | 0.0326 | -0.0151 | 0.0822 | 0.1982 | 1.0 | 14 / 7 | 0.1892 | Hayır (Eşdeğer) |
| Nomic-Embed-v2-MoE | EmbeddingGemma-2 (Text) | nomic-v2 | embeddinggemma-2 | Embedding Çifti (6'lı Holm) | 0.0266 | -0.0197 | 0.0741 | 0.2741 | 1.0 | 11 / 7 | 0.4807 | Hayır (Eşdeğer) |
| Multilingual-E5-Large | BM25 (Kelime Temelli) | e5-large | bm25 | BM25 Karşılaştırması (10'lu Holm) | 0.0005 | -0.0567 | 0.0576 | 0.9864 | 1.0 | 12 / 13 | 1.0 | Hayır (Eşdeğer) |
| Multilingual-E5-Large | Bilge-Embedding-1B (TÜBİTAK) | e5-large | bilge-1b | Embedding Çifti (6'lı Holm) | 0.0294 | -0.0266 | 0.0846 | 0.3048 | 1.0 | 16 / 10 | 0.3269 | Hayır (Eşdeğer) |
| Multilingual-E5-Large | EmbeddingGemma-2 (Text) | e5-large | embeddinggemma-2 | Embedding Çifti (6'lı Holm) | 0.0234 | -0.0303 | 0.0768 | 0.403 | 1.0 | 13 / 10 | 0.6776 | Hayır (Eşdeğer) |
| BM25 (Kelime Temelli) | Bilge-Embedding-1B (TÜBİTAK) | bm25 | bilge-1b | BM25 Karşılaştırması (10'lu Holm) | 0.0289 | -0.028 | 0.0869 | 0.3324 | 1.0 | 17 / 10 | 0.2478 | Hayır (Eşdeğer) |
| BM25 (Kelime Temelli) | EmbeddingGemma-2 (Text) | bm25 | embeddinggemma-2 | BM25 Karşılaştırması (10'lu Holm) | 0.0229 | -0.0398 | 0.0833 | 0.4724 | 1.0 | 16 / 12 | 0.5716 | Hayır (Eşdeğer) |
| Bilge-Embedding-1B (TÜBİTAK) | EmbeddingGemma-2 (Text) | bilge-1b | embeddinggemma-2 | Embedding Çifti (6'lı Holm) | -0.006 | -0.0587 | 0.0449 | 0.8199 | 1.0 | 11 / 14 | 0.69 | Hayır (Eşdeğer) |

## 5. Hibrit Arama (Dense + BM25 RRF) Etkisi
| Model | Key | Dense Test MRR@10 | BM25 Test MRR@10 | Hibrit (RRF) Test MRR@10 | Hibrit Kazanç (vs Dense ΔMRR@10) | Dense Hit@5 (%) | Hibrit Hit@5 (%) | Dense Kural MRR@10 | Hibrit Kural MRR@10 | Dense Günlük TR MRR@10 | Hibrit Günlük TR MRR@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Multilingual-E5-Large | e5-large | 0.848 | 0.8476 | 0.8877 | 0.0396 | 92.1 | 94.4 | 0.9036 | 0.9365 | 0.6882 | 0.7504 |
| EmbeddingGemma-2 (Text) | embeddinggemma-2 | 0.8247 | 0.8476 | 0.8863 | 0.0616 | 91.3 | 95.2 | 0.8371 | 0.9464 | 0.6786 | 0.7641 |
| Nomic-Embed-v2-MoE | nomic-v2 | 0.8513 | 0.8476 | 0.9027 | 0.0514 | 92.1 | 95.2 | 0.9444 | 0.9643 | 0.6577 | 0.7755 |
| Bilge-Embedding-1B (TÜBİTAK) | bilge-1b | 0.8187 | 0.8476 | 0.8845 | 0.0658 | 92.9 | 95.2 | 0.8571 | 0.9484 | 0.6981 | 0.7567 |

## 6. Ölçek Etkisi (`fiue` 16 Sayfa → `fiue + sut` 274 Sayfa)
| Sistem | Key | fiue Soruları (Sadece fiue, 55 ch) Test MRR@10 | fiue Soruları (Birleşik fiue+sut, 1262 ch) Test MRR@10 | Ölçek Kaybı (ΔMRR@10) | SUT Soruları (Birleşik fiue+sut) Test MRR@10 |
| --- | --- | --- | --- | --- | --- |
| Multilingual-E5-Large | e5-large | 0.7678 | 0.6757 | -0.092 | 0.8886 |
| EmbeddingGemma-2 (Text) | embeddinggemma-2 | 0.7612 | 0.6056 | -0.1556 | 0.8762 |
| Nomic-Embed-v2-MoE | nomic-v2 | 0.8337 | 0.7157 | -0.1181 | 0.8832 |
| Bilge-Embedding-1B (TÜBİTAK) | bilge-1b | 0.8046 | 0.6507 | -0.1539 | 0.8582 |
| BM25 (Kelime Temelli) | bm25 | 0.9062 | 0.8333 | -0.0729 | 0.8509 |

## 7. Kapsam Dışı / Cevapsız Soru Ayırma ve Dereceli STS
| Sistem | Key | Cevapsız Ayırma ROC-AUC (Test) | Cevapsız Ayırma ROC-AUC (Tüm 200 Soru) | Dev Seçilen Eşik (τ) | Test Cevaplı Kapsama (%) | Test Yanlış Cevap Verme Oranı (%) | STS ROC-AUC (30 Çift) | STS Spearman ρ (30 Çift) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Multilingual-E5-Large | e5-large | 0.9478 | 0.9681 | 0.8378 | 96.8 | 28.6 | 0.5733 | 0.2417 |
| EmbeddingGemma-2 (Text) | embeddinggemma-2 | 0.9722 | 0.98 | 0.7312 | 96.8 | 21.4 | 0.6222 | 0.3217 |
| Nomic-Embed-v2-MoE | nomic-v2 | 0.9303 | 0.9569 | 0.5006 | 92.1 | 28.6 | 0.5156 | 0.1412 |
| Bilge-Embedding-1B (TÜBİTAK) | bilge-1b | 0.9563 | 0.975 | 0.537 | 92.9 | 21.4 | 0.9289 | 0.7135 |
| BM25 (Kelime Temelli) | bm25 | 0.8339 | 0.8544 | 20.3456 | 87.3 | 71.4 | nan | nan |

## 8. Puan Kartı Ağırlık Duyarlılığı (1.000 Dirichlet Senaryosu)
| Model | Key | Nokta Tahmini 1. Olma (%) | Bootstrap + Ağırlık 1. Olma (%) | Ağırlıklı Skor Medyan | Ağırlıklı Skor Min-Maks |
| --- | --- | --- | --- | --- | --- |
| Nomic-Embed-v2-MoE | nomic-v2 | 29.1 | 25.3 | 81.1 | 66.5 – 91.4 |
| Multilingual-E5-Large | e5-large | 60.1 | 39.7 | 81.32 | 69.4 – 91.4 |
| Bilge-Embedding-1B (TÜBİTAK) | bilge-1b | 10.8 | 19.9 | 79.56 | 70.1 – 92.2 |
| EmbeddingGemma-2 (Text) | embeddinggemma-2 | 0.0 | 15.1 | 79.59 | 68.3 – 90.6 |

## 9. Sabit Girdili Hız, Gecikme, Bellek ve Depolama
| Model | Key | Parametre | Vektör Boyutu | Dtype | Sabit Test Chunk | Sabit Batch | Toplu Hız (chunk/sn) | Toplu Hız (token/sn) | Tek Sorgu Medyan (ms) | Tek Sorgu P95 (ms) | Yükleme Süresi (sn, bilgi) | GPU Bellek (MB) | GPU Bellek Tipi | Process RAM (MB) | 1M Chunk FP32 (GB) | 1M Chunk FP16 (GB) | 1M Chunk int8 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Multilingual-E5-Large | e5-large | 560M | 1024 | bfloat16 | 512 | 16 | 179.4 | 46773.0 | 12.8 | 19.2 | 3.15 | 1264.4 | CUDA Peak | 2408.8 | 3.81 | 1.91 | 0.95 |
| EmbeddingGemma-2 (Text) | embeddinggemma-2 | 270M (text) | 768 | bfloat16 | 512 | 16 | 83.5 | 25523.0 | 33.6 | 45.6 | 2.86 | 2788.3 | CUDA Peak | 2772.2 | 2.86 | 1.43 | 0.72 |
| Nomic-Embed-v2-MoE | nomic-v2 | 475M (305M aktif) | 768 | bfloat16 | 512 | 16 | 46.9 | 12318.0 | 26.7 | 31.2 | 5.23 | 2626.2 | CUDA Peak | 3001.0 | 2.86 | 1.43 | 0.72 |
| Bilge-Embedding-1B (TÜBİTAK) | bilge-1b | 1.3B (Türkçe) | 2048 | bfloat16 | 512 | 16 | 88.3 | 18618.0 | 12.6 | 15.3 | 1.17 | 4659.1 | CUDA Peak | 2788.1 | 7.63 | 3.81 | 1.91 |

## 10. Türkçe Tokenizer Verimliliği
| Model | Key | Etkin Max Token | fiue.pdf Token | sut.pdf Token | Birleşik Toplam Token | fiue Token/Kelime | Birleşik Token/Kelime |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Multilingual-E5-Large | e5-large | 512 | 12678 | 238026 | 250704 | 2.165 | 1.895 |
| EmbeddingGemma-2 (Text) | embeddinggemma-2 | 8192 | 16194 | 290873 | 307067 | 2.766 | 2.321 |
| Nomic-Embed-v2-MoE | nomic-v2 | 512 | 12678 | 238026 | 250704 | 2.165 | 1.895 |
| Bilge-Embedding-1B (TÜBİTAK) | bilge-1b | 8192 | 10765 | 205631 | 216396 | 1.839 | 1.635 |

## 11. Modellerin En Çok Ayrıştığı 8 Test Sorusu
| ID | Belge | Kategori | Soru | Beklenen Madde | Nomic-Embed-v2-MoE | Multilingual-E5-Large | BM25 (Kelime Temelli) | Bilge-Embedding-1B (TÜBİTAK) | EmbeddingGemma-2 (Text) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q08 | FIUE | Doğrudan Kural | ANA sonucu pozitif olmadan anti-ENA tetkiki ödenir mi? | fiue::ENFEKSİYON HASTALIKLARI VE KLİNİK MİKROBİYOLOJİ | #1 (fiue::ENFEKSİYON HASTALIKLARI VE KLİNİK MİKROBİYOLOJİ) | #1 (fiue::ENFEKSİYON HASTALIKLARI VE KLİNİK MİKROBİYOLOJİ) | #1 (fiue::ENFEKSİYON HASTALIKLARI VE KLİNİK MİKROBİYOLOJİ) | #11 (fiue::RADYOLOJİ) | #17 (sut::4.2.1.C-7) |
| S094 | SUT | Günlük Türkçe / Paraphrase | Hastanede yatan hastaya günlük verilen haplar hizmet döküm listesine kutu olarak mı yoksa içtiği adet üzerinden mi işlenir? | sut::5.3.1.C | #1 (sut::5.3.1.C) | >20 (sut::4.1.2) | #1 (sut::5.3.1.C) | #1 (sut::5.3.1.C) | #5 (sut::4.1.6) |
| S068 | SUT | Günlük Türkçe / Paraphrase | Sevk edildiği şehirdeki hastaneye gittiğinde o bölümün doktoru olmadığı için muayene olamadan geri dönen hastanın yol parası hangi şartla ödenir? | sut::2.6.9 | #1 (sut::2.6.9) | #1 (sut::2.6.9) | >20 (sut::2.6.2) | #7 (sut::2.6.1) | #5 (sut::2.6.2) |
| S061 | SUT | Günlük Türkçe / Paraphrase | Sobadan sızan gazla zehirlenip acilen basınçlı oksijen kabinine alınan hasta için önceden kurul kağıdı çıkarılmış olması şartı aranır mı? | sut::2.4.4.B | #6 (sut::3.3.6.B) | #5 (sut::3.3.6.B) | #1 (sut::2.4.4.B) | #10 (sut::3.3.6.B) | #1 (sut::2.4.4.B) |
| S092 | SUT | Günlük Türkçe / Paraphrase | Ameliyat olacak hastanın yakınlarına hastane tarafından dışarıdan kan buldurulup para ödetilirse SGK bu masrafı aileye geri ödeyip hastaneden tahsil eder mi? | sut::4.6 | #1 (sut::4.6) | #1 (sut::4.6) | #5 (sut::2.4.2.B-1) | #2 (sut::3.3.19) | #15 (sut::2.5.3.C-1) |
| S072 | SUT | Günlük Türkçe / Paraphrase | Şeker hastasının elinde ilacı varken doktor kağıda yalnızca kaleme takılan tek kullanımlık ince iğne uçlarını yazarsa eczaneden karşılanır mı? | sut::3.3.5 | #5 (sut::4.1.4) | #1 (sut::3.3.5) | #1 (sut::3.3.5) | #2 (sut::4.1.2) | #17 (sut::3.3.2) |
| S077 | SUT | Günlük Türkçe / Paraphrase | Asıl hastalığın ilacı mideye dokunmasın ya da yan etki yapmasın diye yanına eklenen koruyucu ilaç için doktorun kağıda ayrı bir hastalık adı daha yazması şart mıdır? | sut::4.1.1 | >20 (sut::4.1.4) | #1 (sut::4.1.1) | #12 (sut::4.2.14.C) | >20 (sut::4.1.3) | >20 (sut::4.2) |
| Q22 | FIUE | Günlük Türkçe / Paraphrase | Burun sırtında şekil düzeltmek için ezilerek konulan kıkırdak parçaları estetik sayılıp kesintiye girer mi? | fiue::PLASTİK VE REKONSTRÜKTİF CERRAHİ | #1 (fiue::PLASTİK VE REKONSTRÜKTİF CERRAHİ) | #15 (sut::3.3.4.A) | #1 (fiue::PLASTİK VE REKONSTRÜKTİF CERRAHİ) | #1 (fiue::PLASTİK VE REKONSTRÜKTİF CERRAHİ) | #1 (fiue::PLASTİK VE REKONSTRÜKTİF CERRAHİ) |