# Türkçe Reranker Benchmark v1 — Yerli Bilge-Embedding-1B + BM25 Üzerinde 3 Reranker Karar Raporu

- **Tarih:** 2026-12-18 06:51 | **Mod:** `full` | **Ortam:** watsonx.ai (Offline) (`CUDA` — NVIDIA H200 MIG 1g.18gb, 4 vCPU, 32.0 GB RAM)
- **1. Aşama Yerli Aday Üretici:** `Bilge-Embedding-1B (TÜBİTAK)` (Resmî Mevzuat Yönergesi) + `Okapi BM25 (Türkçe F5 Önek Kök)`
- **2. Aşama Reranker Modelleri:** BGE-Reranker-v2-m3 (BAAI), Qwen3-Reranker-0.6B, Qwen3-Reranker-4B
- **Korpus & Veri Seti:** `fiue.pdf + sut.pdf` (274 sayfa, 1,262 parça) | 200 soru (54 dev / 126 test / 20 cevapsız)

## 1. Tek Bakışta Yönetici Kararı
> Yerli Bilge-Embedding-1B (TÜBİTAK) + BM25 Hibrit 1. aşama aday havuzu (Top-20) üzerine 2. aşama Reranker eklendiğinde en yüksek arama doğruluğunu Qwen3-Reranker-4B elde ederek Test MRR@10 skorunu 0.8845 → 0.9616 (+0.0771, %95 GA [0.934 – 0.987]), ilk sırada tam isabeti (Hit@1) %83.3 → %93.7 (+10.3 puan; Saf Bilge-1B'ye göre +19.8 puan) ve ilk 3 sonuç isabetini (Hit@3) %92.9 → %99.2 seviyesine taşımıştır. Üst gruptaki [Qwen3-Reranker-4B, BGE-Reranker-v2-m3 (BAAI), Qwen3-Reranker-0.6B] modelleri arasındaki MRR@10 farkı örneklem yanılma payı içinde kaldığından (p ≥ 0,05, Grup A), kalite, hız ve tek 16 GB GPU bellek ekonomisini birleştiren Üretim Uygunluk Sıralamasında #1 BGE-Reranker-v2-m3 (BAAI) (93.1/100) birincil üretim tercihi olarak öne çıkmaktadır.

## 2. Üretim Uygunluk Sıralaması (#1 → #3) ve Tek 16 GB GPU Dağıtım Durumu
| Üretim Tercih Sırası | Reranker | Parametre | Başarı Grubu | Üretim Uygunluk Skoru (100) | Kalite Puanı (100) | Cevapsız Ayırma Puanı (100) | Test MRR@10 | Hit@1 (%) | Hit@3 (%) | Uçtan Uca Medyan / P95 (ms) | Bilge-1B + Reranker Toplam VRAM | Tek 16 GB MIG GPU Dağıtım Durumu |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| #1 | BGE-Reranker-v2-m3 (BAAI) | 568M | A | 93.14 | 94.2 | 98.14 | 0.9458 | 91.3 | 97.6 | 136 / 149 ms | 6.60 GB (2.82 + 3.78) | Tek 16 GB GPU'da Birlikte Çalışır (~6.6 / 16 GB) |
| #2 | Qwen3-Reranker-4B | 4.0B | A | 87.23 | 96.02 | 99.61 | 0.9616 | 93.7 | 99.2 | 2701 / 2874 ms | 15.38 GB (2.82 + 12.56) | 2 × 16 GB GPU Gerekir (~15.4 GB) |
| #3 | Qwen3-Reranker-0.6B | 0.6B | A | 86.89 | 91.27 | 96.47 | 0.9175 | 87.3 | 96.0 | 993 / 1123 ms | 13.45 GB (2.82 + 10.63) | Tek 16 GB GPU'da Birlikte Çalışır (~13.4 / 16 GB) |

## 3. Reranker Öncesi vs Sonrası Ana Sonuç Tablosu (Test Kümesi)
| Sistem | Aşama | Test MRR@10 | MRR@10 %95 Güven Aralığı | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | Recall@5 (%) | nDCG@5 | Kural MRR@10 | Günlük TR MRR@10 | Çeldiricili MRR@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 (Kelime Temelli — 1. Aşama) | 1. Aşama (Reranker'sız) | 0.8476 | [0.789 – 0.900] | 79.4 | 89.7 | 92.1 | 91.1 | 0.8586 | 0.9643 | 0.6459 | 0.9325 |
| Bilge-Embedding-1B (Saf — TÜBİTAK) | 1. Aşama (Reranker'sız) | 0.8187 | [0.762 – 0.872] | 73.8 | 90.5 | 92.9 | 91.8 | 0.837 | 0.8571 | 0.6981 | 0.9008 |
| Bilge-1B + BM25 Hibrit (1. Aşama Baz) | 1. Aşama (Reranker'sız) | 0.8845 | [0.836 – 0.929] | 83.3 | 92.9 | 95.2 | 94.7 | 0.8954 | 0.9484 | 0.7567 | 0.9484 |
| Bilge-1B (Saf) → BGE-Reranker-v2-m3 (BAAI) (Top-20) | 2. Aşama (Saf → Reranker) | 0.9341 | [0.895 – 0.968] | 90.5 | 96.0 | 96.8 | 95.9 | 0.936 | 0.9722 | 0.854 | 0.9762 |
| Bilge-1B + BM25 → BGE-Reranker-v2-m3 (BAAI) (Top-10 Hızlı) | 2. Aşama (Hibrit → Reranker) | 0.9397 | [0.901 – 0.972] | 91.3 | 96.0 | 97.6 | 97.1 | 0.9445 | 0.9762 | 0.8667 | 0.9762 |
| Bilge-1B + BM25 → BGE-Reranker-v2-m3 (BAAI) (Top-20 Standart) | 2. Aşama (Hibrit → Reranker) | 0.9458 | [0.911 – 0.975] | 91.3 | 97.6 | 98.4 | 97.5 | 0.9485 | 0.9762 | 0.8851 | 0.9762 |
| Bilge-1B + BM25 → BGE-Reranker-v2-m3 (BAAI) (Top-30 Geniş) | 2. Aşama (Hibrit → Reranker) | 0.9456 | [0.911 – 0.975] | 91.3 | 97.6 | 98.4 | 97.5 | 0.9485 | 0.9762 | 0.8844 | 0.9762 |
| Bilge-1B (Saf) → Qwen3-Reranker-0.6B (Top-20) | 2. Aşama (Saf → Reranker) | 0.9061 | [0.860 – 0.947] | 86.5 | 94.4 | 96.0 | 95.1 | 0.914 | 0.9821 | 0.7758 | 0.9603 |
| Bilge-1B + BM25 → Qwen3-Reranker-0.6B (Top-10 Hızlı) | 2. Aşama (Hibrit → Reranker) | 0.9144 | [0.872 – 0.953] | 87.3 | 96.0 | 96.8 | 96.3 | 0.9237 | 0.9762 | 0.8065 | 0.9603 |
| Bilge-1B + BM25 → Qwen3-Reranker-0.6B (Top-20 Standart) | 2. Aşama (Hibrit → Reranker) | 0.9175 | [0.876 – 0.954] | 87.3 | 96.0 | 97.6 | 96.7 | 0.9255 | 1.0 | 0.7923 | 0.9603 |
| Bilge-1B + BM25 → Qwen3-Reranker-0.6B (Top-30 Geniş) | 2. Aşama (Hibrit → Reranker) | 0.9131 | [0.870 – 0.952] | 87.3 | 95.2 | 96.8 | 95.9 | 0.9191 | 1.0 | 0.779 | 0.9603 |
| Bilge-1B (Saf) → Qwen3-Reranker-4B (Top-20) | 2. Aşama (Saf → Reranker) | 0.9429 | [0.905 – 0.976] | 92.1 | 96.0 | 96.0 | 95.5 | 0.9431 | 0.9677 | 0.8968 | 0.9643 |
| Bilge-1B + BM25 → Qwen3-Reranker-4B (Top-10 Hızlı) | 2. Aşama (Hibrit → Reranker) | 0.9524 | [0.917 – 0.980] | 92.9 | 97.6 | 97.6 | 97.1 | 0.956 | 0.9643 | 0.9286 | 0.9643 |
| Bilge-1B + BM25 → Qwen3-Reranker-4B (Top-20 Standart) | 2. Aşama (Hibrit → Reranker) | 0.9616 | [0.934 – 0.987] | 93.7 | 99.2 | 99.2 | 98.3 | 0.9654 | 0.9722 | 0.9484 | 0.9643 |
| Bilge-1B + BM25 → Qwen3-Reranker-4B (Top-30 Geniş) | 2. Aşama (Hibrit → Reranker) | 0.9616 | [0.934 – 0.987] | 93.7 | 99.2 | 99.2 | 98.3 | 0.9654 | 0.9722 | 0.9484 | 0.9643 |

## 4. İkili İstatistiksel Anlamlılık Analizi
| Karşılaştırma Türü | Karşılaştırma | MRR@10 Farkı (A − B) | MRR@10 Fark %95 GA | Hit@1 Farkı (puan) | Hit@1 Fark %95 GA | Sırası Yükselen / Düşen / Eşit | Ham p-Değeri | Düzeltilmiş p-Değeri | İstatistiksel Sonuç (p < 0,05) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reranker vs 1. Aşama Baz | Qwen3-Reranker-4B (Top-20) vs Bilge-1B + BM25 (Reranker'sız) | 0.0771 | [+0.036 – +0.121] | 10.3 | [+4.0 – +16.7] | 19 / 3 / 104 | 0.0003 | 0.0021 | Anlamlı Fark / İyileşme |
| Reranker vs Saf Bilge-1B | Qwen3-Reranker-4B (Top-20) vs Saf Bilge-1B (Reranker'sız) | 0.143 | [+0.088 – +0.200] | 19.8 | [+11.9 – +28.6] | 31 / 5 / 90 | 0.0001 | 0.0009 | Anlamlı Fark / İyileşme |
| Reranker vs 1. Aşama Baz | BGE-Reranker-v2-m3 (BAAI) (Top-20) vs Bilge-1B + BM25 (Reranker'sız) | 0.0613 | [+0.024 – +0.102] | 7.9 | [+2.4 – +13.5] | 15 / 3 / 108 | 0.0017 | 0.0085 | Anlamlı Fark / İyileşme |
| Reranker vs Saf Bilge-1B | BGE-Reranker-v2-m3 (BAAI) (Top-20) vs Saf Bilge-1B (Reranker'sız) | 0.1272 | [+0.074 – +0.181] | 17.5 | [+9.5 – +25.4] | 30 / 5 / 91 | 0.0001 | 0.0009 | Anlamlı Fark / İyileşme |
| Reranker vs 1. Aşama Baz | Qwen3-Reranker-0.6B (Top-20) vs Bilge-1B + BM25 (Reranker'sız) | 0.033 | [-0.007 – +0.076] | 4.0 | [-2.4 – +10.3] | 14 / 9 / 103 | 0.1334 | 0.2668 | Fark Yok (Eşdeğer) |
| Reranker vs Saf Bilge-1B | Qwen3-Reranker-0.6B (Top-20) vs Saf Bilge-1B (Reranker'sız) | 0.0989 | [+0.048 – +0.152] | 13.5 | [+6.3 – +21.4] | 27 / 7 / 92 | 0.0003 | 0.0021 | Anlamlı Fark / İyileşme |
| Reranker Modelleri Arası | Qwen3-Reranker-4B vs BGE-Reranker-v2-m3 (BAAI) (Hibrit Top-20) | 0.0158 | [-0.009 – +0.043] | 2.4 | [-2.4 – +7.1] | 7 / 4 / 115 | 0.2728 | 0.2728 | Fark Yok (Eşdeğer) |
| Reranker Modelleri Arası | Qwen3-Reranker-4B vs Qwen3-Reranker-0.6B (Hibrit Top-20) | 0.0441 | [+0.007 – +0.083] | 6.3 | [+0.0 – +12.7] | 13 / 4 / 109 | 0.0257 | 0.1028 | Fark Yok (Eşdeğer) |
| Reranker Modelleri Arası | BGE-Reranker-v2-m3 (BAAI) vs Qwen3-Reranker-0.6B (Hibrit Top-20) | 0.0283 | [-0.002 – +0.059] | 4.0 | [-1.6 – +9.5] | 13 / 5 / 108 | 0.0768 | 0.2304 | Fark Yok (Eşdeğer) |

## 5. Kapsam Dışı (Cevapsız) Soru Reddetme
| Sistem | Cevapsız Ayırma ROC-AUC (Test) | Cevapsız Ayırma ROC-AUC (Tüm 200) | Dev Karar Eşiği (τ) | Test Cevaplı Kapsama (%) | Test Yanlış Cevap Oranı (%) |
| --- | --- | --- | --- | --- | --- |
| BM25 Top-1 Skoru | 0.8339 | 0.8544 | 23.3616 | 80.2 | 35.7 |
| Bilge-Embedding-1B Top-1 Kosinüs | 0.9563 | 0.975 | 0.5195 | 93.7 | 35.7 |
| BGE-Reranker-v2-m3 (BAAI) (Top-20 Olasılık) | 0.9728 | 0.9814 | 0.0277 | 99.2 | 21.4 |
| Qwen3-Reranker-0.6B (Top-20 Olasılık) | 0.9518 | 0.9647 | 0.3512 | 94.4 | 28.6 |
| Qwen3-Reranker-4B (Top-20 Olasılık) | 0.996 | 0.9961 | 0.345 | 100.0 | 28.6 |

## 6. Aday Penceresi Derinliği (Top-K) ve Gecikme Analizi
| Reranker | Pencere (Top-K) | 1. Aşama Tavan Recall@K (%) | Test MRR@10 | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | Reranker Medyan (ms) | Uçtan Uca Medyan (ms) | Uçtan Uca P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BGE-Reranker-v2-m3 (BAAI) | 5 | 94.7 | 0.9266 | 90.5 | 94.4 | 95.2 | 55.6 | 68.9 | 84.4 |
| BGE-Reranker-v2-m3 (BAAI) | 10 | 97.2 | 0.9397 | 91.3 | 96.0 | 97.6 | 55.6 | 68.9 | 84.4 |
| BGE-Reranker-v2-m3 (BAAI) | 15 | 98.4 | 0.9474 | 91.3 | 97.6 | 98.4 | 89.2 | 102.5 | 116.6 |
| BGE-Reranker-v2-m3 (BAAI) | 20 | 98.4 | 0.9458 | 91.3 | 97.6 | 98.4 | 122.7 | 136.0 | 148.9 |
| BGE-Reranker-v2-m3 (BAAI) | 30 | 98.8 | 0.9456 | 91.3 | 97.6 | 98.4 | 184.9 | 198.2 | 221.5 |
| Qwen3-Reranker-0.6B | 5 | 94.7 | 0.9028 | 86.5 | 94.4 | 95.2 | 478.4 | 491.7 | 543.9 |
| Qwen3-Reranker-0.6B | 10 | 97.2 | 0.9144 | 87.3 | 96.0 | 96.8 | 478.4 | 491.7 | 543.9 |
| Qwen3-Reranker-0.6B | 15 | 98.4 | 0.9233 | 88.1 | 96.8 | 97.6 | 729.1 | 742.4 | 833.6 |
| Qwen3-Reranker-0.6B | 20 | 98.4 | 0.9175 | 87.3 | 96.0 | 97.6 | 979.8 | 993.1 | 1123.3 |
| Qwen3-Reranker-0.6B | 30 | 98.8 | 0.9131 | 87.3 | 95.2 | 96.8 | 1460.7 | 1474.0 | 1670.0 |
| Qwen3-Reranker-4B | 5 | 94.7 | 0.9365 | 92.1 | 95.2 | 95.2 | 1401.7 | 1415.0 | 1511.5 |
| Qwen3-Reranker-4B | 10 | 97.2 | 0.9524 | 92.9 | 97.6 | 97.6 | 1401.7 | 1415.0 | 1511.5 |
| Qwen3-Reranker-4B | 15 | 98.4 | 0.963 | 93.7 | 99.2 | 99.2 | 2044.8 | 2058.1 | 2193.0 |
| Qwen3-Reranker-4B | 20 | 98.4 | 0.9616 | 93.7 | 99.2 | 99.2 | 2687.8 | 2701.1 | 2874.5 |
| Qwen3-Reranker-4B | 30 | 98.8 | 0.9616 | 93.7 | 99.2 | 99.2 | 3963.1 | 3976.4 | 4159.4 |
