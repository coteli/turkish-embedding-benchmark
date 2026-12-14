# Türkçe Embedding Modelleri Benchmark v2 — Yönetici Özet Raporu

- **Tarih:** 2026-12-14 08:31
- **Ortam:** watsonx.ai (CUDA — NVIDIA H200 MIG 1g.18gb)
- **Doküman:** SGK Fatura İnceleme Usul ve Esasları (`fiue.pdf`, 16 sayfa, 32 bölüm, 5,855 kelime)
- **Kapsam:** 5 chunk/overlap profili taraması × 4 model + 36 SGK sorusu (3 kategori) + 10 STS çifti + 6 Türkçe tokenizer vitrin örneği

## 1. Yönetici Özeti ve Değerlendirme
- **Kurumsal Türkçe RAG Kalite Lideri:** `Bilge-Embedding-1B (TÜBİTAK)` — **95.6 / 100** (En iyi profil: `120w / 20w (Kısa)`, Hit@5: **%100.0**, MRR@5: **0.9106**)
- **Günlük Türkçe & Anlamsal Ayrım Lideri:** `Bilge-Embedding-1B (TÜBİTAK)` — Günlük TR MRR@5: **0.9333**, STS Ayrım Marjı: **0.2932**
- **En Verimli Türkçe Tokenizer & 8K Uzun Bağlam:** `Bilge-Embedding-1B (TÜBİTAK)` — `fiue.pdf` yalnızca **10,765 token** (1.84 tok/kelime, uzun bölüm kaybı **%0.0**)
- **En Hızlı İndeksleme & Düşük DB Maliyeti:** `Multilingual-E5-Large` — **328.1 chunk/sn**, 1M chunk için **3.81 GB (FP32)**

> **Genel Yorum:** Bilge-Embedding-1B (TÜBİTAK), Çok Kriterli Kurumsal Türkçe RAG Puan Kartında 95.6/100 puanla genel kalite lideri olmuştur. Özellikle vatandaş/uzman günlük Türkçe sorularında (MRR@5: 0.9333), RAG bağlam kapsamasında (Hit@5: %100.0), zıt/çeldirici ayıklamada (STS Ayrım Marjı: 0.2932 — en yakın rakibinin 4.8 katı), Türkçe token verimliliğinde (rakiplerin ortalamasından %22.3 daha az token) ve 8.192 token uzun bağlamda (%0 kesilme kaybı) belirgin üstünlük sağlamaktadır. Takas noktası 2048 boyutlu vektörlerin depolama maliyeti (1M chunk FP32: 7.63 GB, FP16: 3.81 GB) ve 1.3B decoder mimarisinin toplu indeksleme hızıdır; bu nedenle yüksek kaliteli Türkçe kurumsal RAG için Bilge-Embedding-1B (+ birebir SUT kodu eşleşmeleri için BM25 hibrit arama), yüksek hız/düşük bütçeli kısa-chunk indeksler için ise Nomic-Embed-v2-MoE önerilir.

## 2. Metrik Sözlüğü (Yöneticiler İçin)
| Metrik | Ne Ölçer? | Kurumsal RAG'da Önemi |
| --- | --- | --- |
| Hit@1 (%) | Doğru SGK kuralını içeren doküman parçasının 1. sırada (en tepede) gelme yüzdesi. | Tek cevaplı doğrudan aramalarda ilk isabet keskinliğini gösterir. |
| Hit@3 (%) | Doğru doküman parçasının en yakın ilk 3 sonuç içinde yer alma yüzdesi. | LLM'e dar bağlam (Top-3) verilen hızlı RAG hatlarında doğru cevabın yakalanma gücüdür. |
| Hit@5 (%) | Doğru doküman parçasının en yakın ilk 5 sonuç içinde yer alma yüzdesi. | Standart RAG (Top-5 bağlam) için en kritik kapsamadır; %97–%100 arası değerler LLM'in doğru mevzuatı neredeyse hiç kaçırmadığını gösterir. |
| MRR@5 | Mean Reciprocal Rank — doğru sonucun ilk 5 içindeki sırasının (1., 2., 3. ... -> 1.0, 0.5, 0.33) ortalamasıdır. | Doğru bilginin sadece bulunmasını değil, üst sıralarda gelmesini ödüllendirir (1,00 mükemmel). |
| STS Ayrım Marjı | Eş anlamlı Türkçe cümle çiftlerinin ortalama benzerliği ile zıt/çeldirici çiftlerin ortalaması arasındaki fark. | Yüksek marj, 'ilgisiz dokümanları eleme eşiği' (threshold) koymayı ve LLM halüsinasyonunu engellemeyi kolaylaştırır. |
| Token / Kelime & Kayıp (%) | Bir Türkçe kelimenin ortalama kaç alt-parçaya bölündüğü ve uzun bölümlerde 512-token sınırı nedeniyle kesilme oranı. | Daha düşük token/kelime oranı Türkçe'yi parçalamadan anlama ve aynı bağlam penceresine daha fazla mevzuat sığdırma demektir. |

## 3. Test Soru Kategorileri ve Gerçek SGK Örnekleri
| Kategori | Ölçülen Yetenek | Örnek Soru 1 | Örnek Soru 2 |
| --- | --- | --- | --- |
| Doğrudan Kural | Mevzuat terminolojisi veya SUT işlem kodu içeren doğrudan kural soruları. | (Q01) Usul ve Esaslar ile SUT hükümleri arasında farklılık oluşursa hangisi geçerli olur? | (Q06) 550050 Hasta kontrollü analjezi işlemi hangi ameliyatlarda veya vakalarda ödenebilir? |
| Günlük Türkçe / Paraphrase | SUT kodu veya tıbbi terim kullanmadan günlük Türkçe ile sorulan anlamsal eşleştirme soruları. | (Q14) Ağızdan normal beslenebilen bir hastaya damardan beslenme desteği verilirse Kurum bunun parasını öder mi? | (Q21) Kalp damarındaki darlık yüzde kaç aralığındaysa damar içi basınç ölçümü işlemi ödenir? |
| Çeldiricili / İnce Ayrım | Aynı konunun (ör. sünnet, kültür, fotoğraf) farklı branşlardaki ince istisnalarını ayırt etme soruları. | (Q26) Kan kültürü yapılan hastalarda boyasız direkt mikroskobik inceleme birlikte fatura edilirse nasıl ödenir? | (Q28) Sünnet ile birlikte üretra dilatasyonu fatura edildiğinde hangi istisna dışında ödeme yapılmaz? |

### Modellerin Ayrıştığı Somut SGK Soruları (Top-5 Sıralaması)
| ID | Kategori | Soru | Bilge-Embedding-1B (TÜBİTAK) | EmbeddingGemma-2 (Text) | Multilingual-E5-Large | Nomic-Embed-v2-MoE |
| --- | --- | --- | --- | --- | --- | --- |
| Q05 | Doğrudan Kural | Hizmet detay belgesinde hastanın telefon numarası veya adres bilgisinin bulunmaması kesinti nedeni midir? | #1 | #1 | #1 | #1 |
| Q13 | Günlük Türkçe / Paraphrase | Hastaya önerilen en yüksek miktarın üzerinde ilaç verilmişse fazla kısım için SGK ödeme yapar mı? | #1 | #1 | #2 | #1 |
| Q14 | Günlük Türkçe / Paraphrase | Ağızdan normal beslenebilen bir hastaya damardan beslenme desteği verilirse Kurum bunun parasını öder mi? | #1 | #1 | Top-5 Dışı | #2 |
| Q19 | Günlük Türkçe / Paraphrase | Nefes ölçüm testi değerleri düşük çıkan hastada solunum yolunu uyarma testi ödenir mi? | #1 | #1 | #1 | #1 |
| Q21 | Günlük Türkçe / Paraphrase | Kalp damarındaki darlık yüzde kaç aralığındaysa damar içi basınç ölçümü işlemi ödenir? | #1 | #1 | #1 | #2 |
| Q28 | Çeldiricili / İnce Ayrım | Sünnet ile birlikte üretra dilatasyonu fatura edildiğinde hangi istisna dışında ödeme yapılmaz? | #3 | #1 | #2 | Top-5 Dışı |

## 4. Türkçe Tokenizer Karşılaştırma Vitrini (Gerçek Parçalanma Örnekleri)
| Örnek | Model | Kelime | Token | Token/Kelime | Token Dökümü |
| --- | --- | --- | --- | --- | --- |
| Eklemeli Mevzuat Türkçesi | Multilingual-E5-Large | 9 | 35 | 3.89 | Fa \| tura \| landı \| rılma \| masına \| dikkat \| ed \| ilmelidir \| ; \| e \| pik \| riz \| lerinde \| lez \| yon \| un \| lokal \| iz \| asyonu \| belirt \| il \| me \| miş \| se \| öde \| n \| me \| me \| / \| kes \| inti \| gerek \| çe \| sidir \| . |
| SUT Kodlu Tıbbi Kural | Multilingual-E5-Large | 12 | 37 | 3.08 | 62 \| 15 \| 10 \| / \| P \| 62 \| 15 \| 10 \| Hidro \| s \| elek \| tomi \| işlemi \| ile \| birlikte \| aynı \| tarafta \| ki \| 6 \| 21 \| 680 \| / \| P \| 62 \| 16 \| 80 \| Test \| i \| kül \| er \| fiks \| asyon \| işlemi \| öde \| n \| mez \| ... |
| Uzun Çekimli Türkçe Kelimeler | Multilingual-E5-Large | 6 | 29 | 4.83 | Fa \| tura \| landı \| r \| ılabilir \| lik \| , \| değerlendiril \| ebilme \| si \| , \| yararlan \| dır \| dığı \| , \| uy \| uş \| maz \| lıkları \| n \| , \| gerçekleştir \| ilmiş \| , \| sürdür \| ül \| ebilir \| liği \| . |
| Eklemeli Mevzuat Türkçesi | EmbeddingGemma-2 (Text) | 9 | 36 | 4.0 | Fat \| ural \| andır \| ıl \| mam \| asına \| ·dikkat \| ·edil \| melidir \| ; \| ·ep \| ik \| riz \| lerinde \| ·le \| zy \| on \| un \| ·lokal \| iz \| asyonu \| ·belirt \| il \| memiş \| se \| ·ö \| den \| meme \| / \| kes \| inti \| ·gerek \| ç \| es \| idir \| . |
| SUT Kodlu Tıbbi Kural | EmbeddingGemma-2 (Text) | 12 | 51 | 4.25 | 6 \| 2 \| 1 \| 5 \| 1 \| 0 \| / \| P \| 6 \| 2 \| 1 \| 5 \| 1 \| 0 \| ·Hid \| rose \| lekt \| omi \| ·işlemi \| ·ile \| ·birlikte \| ·aynı \| ·tara \| ft \| aki \| · \| 6 \| 2 \| 1 \| 6 \| 8 \| 0 \| / \| P \| 6 \| 2 \| ... |
| Uzun Çekimli Türkçe Kelimeler | EmbeddingGemma-2 (Text) | 6 | 35 | 5.83 | Fat \| ural \| andır \| ıl \| abil \| irlik \| , \| ·değerlend \| ir \| ile \| bil \| mesi \| , \| ·yar \| ar \| landı \| rd \| ığı \| , \| ·u \| yu \| ş \| maz \| lık \| ların \| , \| ·gerçekleştir \| ilmiş \| , \| ·sür \| dürü \| le \| bilir \| liği \| . |
| Eklemeli Mevzuat Türkçesi | Nomic-Embed-v2-MoE | 9 | 35 | 3.89 | Fa \| tura \| landı \| rılma \| masına \| dikkat \| ed \| ilmelidir \| ; \| e \| pik \| riz \| lerinde \| lez \| yon \| un \| lokal \| iz \| asyonu \| belirt \| il \| me \| miş \| se \| öde \| n \| me \| me \| / \| kes \| inti \| gerek \| çe \| sidir \| . |
| SUT Kodlu Tıbbi Kural | Nomic-Embed-v2-MoE | 12 | 37 | 3.08 | 62 \| 15 \| 10 \| / \| P \| 62 \| 15 \| 10 \| Hidro \| s \| elek \| tomi \| işlemi \| ile \| birlikte \| aynı \| tarafta \| ki \| 6 \| 21 \| 680 \| / \| P \| 62 \| 16 \| 80 \| Test \| i \| kül \| er \| fiks \| asyon \| işlemi \| öde \| n \| mez \| ... |
| Uzun Çekimli Türkçe Kelimeler | Nomic-Embed-v2-MoE | 6 | 29 | 4.83 | Fa \| tura \| landı \| r \| ılabilir \| lik \| , \| değerlendiril \| ebilme \| si \| , \| yararlan \| dır \| dığı \| , \| uy \| uş \| maz \| lıkları \| n \| , \| gerçekleştir \| ilmiş \| , \| sürdür \| ül \| ebilir \| liği \| . |
| Eklemeli Mevzuat Türkçesi | Bilge-Embedding-1B (TÜBİTAK) | 9 | 25 | 2.78 | F \| atural \| andır \| ıl \| mamasına \| ·dikkat \| ·edilmelidir \| ; \| ·epik \| riz \| lerinde \| ·lezyon \| un \| ·lokal \| izasyonu \| ·belirtilmemiş \| se \| ·öden \| meme \| /k \| es \| inti \| ·gerekç \| esidir \| . |
| SUT Kodlu Tıbbi Kural | Bilge-Embedding-1B (TÜBİTAK) | 12 | 28 | 2.33 | 621 \| 510 \| /P \| 621 \| 510 \| ·Hidro \| sel \| ektomi \| ·işlemi \| ·ile \| ·birlikte \| ·aynı \| ·taraftaki \| · \| 621 \| 680 \| /P \| 621 \| 680 \| ·Test \| iküler \| ·fik \| s \| asyon \| ·işlemi \| ·öden \| mez \| . |
| Uzun Çekimli Türkçe Kelimeler | Bilge-Embedding-1B (TÜBİTAK) | 6 | 17 | 2.83 | F \| atural \| andır \| ılabilirlik \| , \| ·değerlendir \| ilebilmesi \| , \| ·yararlandır \| dığı \| , \| ·uyuşmazlıkların \| , \| ·gerçekleştirilmiş \| , \| ·sürdürülebilirliği \| . |

## 5. Model Bazlı Optimize Edilmiş Ana Karşılaştırma Tablosu
| Model | Seçilen Chunk/Overlap | Chunk Adedi | Kurumsal RAG Kalite Skoru (100) | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | MRR@5 | Günlük TR MRR@5 | STS Ayrım Marjı | fiue.pdf Toplam Token | Uzun Bölüm Kayıp (%) | Tek Sorgu (ms) | Hız (chunk/sn) | 1M Chunk DB (GB, FP32) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bilge-Embedding-1B (TÜBİTAK) | 120w / 20w (Kısa) | 74 | 95.6 | 86.1 | 94.4 | 100.0 | 0.9106 | 0.9333 | 0.2932 | 10765 | 0.0 | 9.4 | 132.0 | 7.63 |
| EmbeddingGemma-2 (Text) | 80w / 15w (İnce Madde) | 109 | 78.8 | 91.7 | 94.4 | 94.4 | 0.9306 | 0.9167 | 0.0228 | 16194 | 0.0 | 20.2 | 151.6 | 2.86 |
| Nomic-Embed-v2-MoE | 120w / 20w (Kısa) | 74 | 76.2 | 83.3 | 94.4 | 97.2 | 0.8958 | 0.8333 | 0.0611 | 12678 | 49.7 | 17.9 | 71.0 | 2.86 |
| Multilingual-E5-Large | 80w / 15w (İnce Madde) | 109 | 73.3 | 86.1 | 94.4 | 94.4 | 0.9028 | 0.7917 | 0.027 | 12678 | 49.7 | 8.3 | 328.1 | 3.81 |

### 5.1. Chunk & Overlap Optimizasyon Matrisi (MRR@5 — 5 Profil × 4 Model)
| Model | 80w / 15w (İnce Madde) | 120w / 20w (Kısa) | 160w / 30w (Standart v1) | 240w / 45w (Orta-Uzun) | 400w / 75w (Uzun Bağlam) |
| --- | --- | --- | --- | --- | --- |
| Bilge-Embedding-1B (TÜBİTAK) | 0.8935 | 0.9106 | 0.8449 | 0.7972 | 0.8023 |
| EmbeddingGemma-2 (Text) | 0.9306 | 0.8690 | 0.7685 | 0.8028 | 0.7718 |
| Nomic-Embed-v2-MoE | 0.8958 | 0.8958 | 0.8481 | 0.8412 (kırp:6) | 0.7963 (kırp:11) |
| Multilingual-E5-Large | 0.9028 | 0.8495 | 0.8088 | 0.8287 (kırp:6) | 0.7847 (kırp:11) |

### 5.2. Adil Sabit Korpus (`160w/30w`, 55 Chunk) Kıyaslaması
| Model | Kurumsal RAG Kalite Skoru (100) | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | MRR@5 | Günlük TR MRR@5 | STS Ayrım Marjı |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bilge-Embedding-1B (TÜBİTAK) | 92.0 | 75.0 | 94.4 | 97.2 | 0.8449 | 0.875 | 0.2932 |
| Nomic-Embed-v2-MoE | 73.4 | 77.8 | 91.7 | 94.4 | 0.8481 | 0.7917 | 0.0611 |
| EmbeddingGemma-2 (Text) | 69.2 | 63.9 | 94.4 | 94.4 | 0.7685 | 0.6806 | 0.0228 |
| Multilingual-E5-Large | 68.4 | 72.2 | 88.9 | 94.4 | 0.8088 | 0.6875 | 0.027 |

## 6. Grafikler
- ![Kurumsal RAG Skor Kartı](charts/01_kurumsal_rag_skorkarti.png)
- ![Retrieval Başarımı](charts/02_retrieval_basarimi.png)
- ![Kategori Kırılımı](charts/03_kategori_kirilimi.png)
- ![Chunk & Overlap Optimizasyonu](charts/04_chunk_overlap_optimizasyonu.png)
- ![Tokenizer Verimliliği](charts/05_tokenizer_verimliligi.png)
- ![Karar Haritası](charts/06_karar_haritasi.png)