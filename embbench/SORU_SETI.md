# Soru seti: yapı, kurallar, metrik okuma

## Katmanlar (tier)
| Tier | Kaynak | Ne ölçer | Not |
|---|---|---|---|
| 0 | şablon, otomatik | doğru ilaç + doğru bölüm | her koşuşta üretilir, ad varyantlı (marka / tam ad / ASCII küçük harf) |
| 1 | ALTIN, elle yazılmış (`results/queries_gold.jsonl`) | kanıt cümlesini içeren chunk geliyor mu | eşdeğer ilaçlı ve cevapsız sorular dahil. Modeller bu tier'a göre seçilir |
| 2 | çoklu ilaç, otomatik | "A ile B birlikte kullanılır mı?" için iki ilacın bölümü de geliyor mu | tıbbi doğruluk iddiası yok; yalnızca erişim kapsaması |
| 3 | gümüş: LLM üretir, insan onaylar | altını genişletir | `scripts/gen_llm_questions.py` |

Tier'lar özette AYRI raporlanır; birbirine karıştırılmaz.

## Tier 1 şeması (`queries_gold.jsonl`, satır başına bir soru)
- `qid`, `text` (soru), `drug_id` (cevapsızsa null)
- `evidence`: cevabın geçtiği cümle, prospektüsten BİREBİR. Doğru chunk'lar bundan bulunur (chunk ID'ye bağlı değiliz)
- `alt_evidence` (opsiyonel): aynı soruyu cevaplayan başka cümleler; herhangi biri chunk'ta geçerse doğru sayılır
- `answerable`: false ise bilgi prospektüste yoktur
- `equivalent_drug_ids`: aynı cümleyi içeren kardeş ilaçlar (aynı etken madde, farklı ürün/doz)
- `absent_terms`: korpusa bağlı cevapsızlar için. Terim korpusta bulunursa soru otomatik elenir
- `meta`: `tip` (orijinal etiket), `dil` (kolay | parafraz), `kardes_var`, `doz_ozgu`, `ocr_suspect`

## Yeni soru ekleme kuralları
1. Kanıt cümlesini prospektüsten kopyala; kısa kanıt (<25 karakter) birebir eşleşmeli, uzun kanıt OCR hatasına karşı bulanık eşleşir.
2. Soru ilaç adını içeriyorsa `drug_id`'yi ilacın kimliğiyle ver (ilaç adı alt dizisiyle değil; 15k veride adlar tekrar eder).
3. Aynı etken maddeli kardeşlerde aynı cümle varsa `equivalent_drug_ids`'e ekle. Cevap DOZA ÖZGÜ ise ekleme ve `doz_ozgu: true` yap.
4. Cevapsız soruda ilaç adı yoksa ya da ürün korpusta olmayabilirse `absent_terms` yaz (örn. "PAROL").
5. Fiyat, eczane, geri ödeme, hayvan kullanımı gibi hiçbir prospektüste olmayacak konular güvenli cevapsızlardır.

## Metrikleri okuma
- **hit@k, mrr@10, ndcg@10**: birincil. (Birden çok doğru chunk genelde aynı cümlenin alternatif yerleridir; recall@k ikincildir.)
- **_len sonekli**: eşdeğer kardeş ilaç chunk'ı da doğru sayılır. `hit@1` ile `hit@1_len` arasındaki fark, modelin "doğru bilgi, kardeş ürün" karışıklığıdır.
- **unrelated_drug_top1**: top-1 ne sorulan ne de eşdeğer ilaçtan. Sağlıkta asıl tehlikeli hata; sıfıra yakın olmalı.
- **wrong_drug_top1 − unrelated_drug_top1**: kardeş ilaç karışıklığı (daha az tehlikeli).
- **cover_all@5 (Tier 2)**: A ve B'nin ikisi de gelmiş. Düşükse basit arama yetmez; soruyu ilaçlara ayırıp her biri için ayrı aramak gerekir.
- **abst_auroc**: "bulamadım" demek için benzerlik skoru yetiyor mu (0.5 = rastgele). `abst_auroc_named` ilaç adı geçen cevapsızlar içindir
  (örn. "BLOKACE fiyatı"). Bu değer 0.5 civarındaysa eşik tek başına yetmez, cevap aşamasında LLM'in "metinde yok" demesi gerekir.

## Bilinen sınırlar
- Tier 1'de 58 cevaplanabilir soru var: %85 civarı bir hit@5'in güven aralığı yaklaşık ±9 puan. Modeller arası 3-5 puanlık fark gürültü olabilir; Tier 3 ile 150-250 soruya çıkılmalı.
- Tüm Tier 1 sorularında ilaç adı geçiyor. Eksik kategoriler: ilaç adsız semptom sorusu, etken madde ile soru, yazım hatalı ad, uzun hasta anlatımı, gerçek etkileşim soruları (iki ilacın kanıt cümleli altın etiketi).
- `ocr_suspect` işaretli 3 soru elle işaretlendi (q022, q028, q052). OCR düzeltmeleri geldikçe `scripts/import_gold_set.py` içindeki listeyi güncelle.
