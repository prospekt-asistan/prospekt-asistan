# Hibrit soru seti (LLM + manuel onay)

Embedding modellerini 1.005 ilaçlık veride ölçmek için soru ve cevap anahtarı üretir. LLM yalnızca burada, soru yazmak
için kullanılır; benchmark sırasında LLM çalışmaz.

## İki katman

| | Altın (golden) | Gümüş (silver) |
|---|---|---|
| Hedef | 50-100 zor soru | 300-500 genel soru |
| Onay | Her soru elle (`karar = 1`) | Temizse otomatik girer, uyarılıysa elle onay ister |
| Benchmark'taki yeri | Tier 1 (eski 65 soruyla birlikte) | Tier 3 (ayrı tabloda) |

Arama havuzu her zaman 1.005 ilacın tamamıdır; sorular bu ilaçların bir kısmından seçilir.
Gümüşten rastgele ~%10'una elle bakıp hata oranını not etmek iyi olur.

## Adımlar

```powershell
.venv\Scripts\python.exe scripts/build_eval_set.py ornekle --run pilot
.venv\Scripts\python.exe scripts/build_eval_set.py uret --run pilot
.venv\Scripts\python.exe scripts/build_eval_set.py kontrol --run pilot
.venv\Scripts\python.exe scripts/build_eval_set.py aktar --run pilot
```

1. **ornekle**: ilaç ve metin parçası seçer. Kategoriler ve bölümler sırayla dolaşılır, aynı etken maddeden en çok 2 ilaç alınır.
2. **uret**: soruları yazdırır.
   - `--saglayici dosya` (varsayılan): `istemler/paket_XXX.txt` dosyalarını bir sohbet LLM'ine yapıştır, dönen JSON satırlarını `yanitlar.jsonl`'a ekle.
   - `--saglayici claude`: Claude API ile kendisi üretir. `pip install anthropic` ve API kimliği ister, **ücretlidir**.
     Varsayılan model `claude-opus-5-6` (30 günlük veri saklama gerektirir); güvenlik reddinde sunucu yedek modele geçer.
     Bu yol henüz gerçek API ile denenmedi; önce `--limit 5` ile başla.
3. **kontrol**: otomatik kalite kontrol yapar, `inceleme.csv` ve `adaylar.jsonl` yazar.
4. **aktar**: düzeltmeleri yeniden denetler, geçenleri `evalset.jsonl` (tam şema) ve `queries_golden/silver.jsonl` (benchmark biçimi) olarak yazar.

## Elle onay (`inceleme.csv`, Excel'de açılır)

- `karar`: **1** onay, **0** ret, boş = bakılmadı
- Düzeltilebilir sütunlar: `question`, `reference_answer`, `difficulty`, `reviewer_notes`
- Diğer sütunlar bilgi amaçlıdır; değiştirmenin etkisi olmaz. `metin` sütununda sorunun çıktığı parça vardır.
- Kaydettikten sonra `kontrol` ya da `aktar` çalıştır. Kararların korunur.

Bakılacak üç şey: Soru doğal mı? Kanıt gerçekten cevaplıyor mu? Tuzaksa cevap gerçekten belgede yok mu?

`validation_status`: `auto_generated` → `human_reviewed` (0 verildi ya da not yazıldı) → `approved` (1 verildi).

## Kayıt şeması

| Alan | Açıklama |
|---|---|
| `query_id`, `question`, `category`, `difficulty`, `set` | kategori: factual, colloquial, constraint, disambiguation, negative |
| `drug_name`, `target_form`, `doc_id`, `section_key`, `section_title` | hangi ilaç, hangi bölüm |
| `reference_answer` | **asıl anahtar**: prospektüsten birebir alıntı |
| `ground_truth_chunk_id`, `all_ground_truth_chunk_ids` | alıntıdan hesaplanır; parça boyutu değişirse yeniden bulunur |
| `equivalent_doc_ids` | aynı etken maddeli ve aynı bilgiyi veren ilaçlar (esnek puan) |
| `is_unanswerable`, `absent_terms` | tuzak soru ve belgede geçmediği denetlenen kelimeler |
| `validation_status`, `reviewer_notes` | manuel onay |
| `generator`, `generator_note`, `qc` | kim üretti, otomatik kontrol sonucu |

`run_benchmark.py` puanı chunk ID'ye göre değil `doc_id` + `reference_answer` üzerinden verir.

## Otomatik kontrol

**Hata (dışarıda kalır):** ilaç adı yok; kanıt metinde birebir yok; soru kanıttan 6+ kelime kopyalıyor; metne atıf var;
tuzağın konusu belgede geçiyor; aynı soru tekrar ediyor; ayırt etme sorusunda ürün belli değil.

**Uyarı (elle onay ister):** aynı markanın hangi ürünü olduğu belirsiz; kanıt kısa ya da çok yerde geçiyor;
hasta dili sorusu metindeki kelimeleri kullanıyor; soru kalıbı çok tekrarlanmış.

Yakalayamadıkları: anlamı kaymış soru, soruyu tam cevaplamayan kanıt, tuzağın başka kelimelerle belgede bulunan cevabı.
Bunlar için elle bakmak gerekir.

## Benchmark'ta kullanma

`configs/bench_v2.yaml` içindeki iki satırı aç, sonra:

```powershell
.venv\Scripts\python.exe run_benchmark.py --config configs/bench_v2.yaml
```

Tuzaklarda arama her zaman bir sonuç getirir; ölçülen şey skorun düşük kalıp kalmadığıdır (`abst_auroc`, `abst_reject@ans90`).
Bu dosyalar VRAM, sorgu gecikmesi ve pgvector/halfvec ölçümünü kapsamaz.
