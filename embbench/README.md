# KT embedding benchmark

Aynı chunk'lar, aynı sorular, aynı metrikler; yalnızca embedding modeli değişir.

## Kurulum
embbench'in kendi sanal ortamı vardır. Ana projenin ortamını kullanma: oradaki torch ve numpy sürümleri farklıdır.
Komutları depodaki `embbench/` klasöründe çalıştır (Python 3.14 ile denendi):

    cd embbench
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu132   # yalnızca NVIDIA ekran kartı varsa
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe -m pytest tests

VS Code'da "Python: Select Interpreter" ile `embbench\.venv\Scripts\python.exe` seçilir.

**Veri GitHub'da yoktur** (büyük). `embbench/data/` klasörünü aç ve içine koy:
- `prospekt_clean_v2_bench.json`: `prospekt_clean_v2_bench.zip` içindeki JSON, bu adla (1.005 ilaç)
- `embbench_icin/`: yalnızca `configs/parity.yaml` için

## Çalıştırma
    .venv\Scripts\python.exe run_benchmark.py --config configs/bench_v2.yaml --models tfidf-char-baseline,bge-m3

`bench_v2.yaml` 1.005 ilaçlık yeni veridir. `bench.yaml` ve `chunk_experiment.yaml` eski 44 ilaçlık sürümdür;
kullanmak için içlerindeki veri yollarını kendi bilgisayarına göre düzelt.
Soru üretme ve onaylama adımları: `EVAL_SET.md`.

Çıktılar `results/<run_name>/`: `summary.md` (ana tablo), `slices.csv` (tier / bölüm / ad varyantı kırılımı),
`per_query.jsonl` (her sorgunun top-1'i ve tüm metrikleri; hata analizi için).
Embedding'ler `cache/` altında saklanır; modeli bir kez çalıştırmak yeter.

## Model karşılaştırması ve chunk analizi
    python run_benchmark.py --config configs/bench.yaml --models bge-m3,multilingual-e5-large,qwen3-embedding-0.6b
    python scripts/compare_report.py --run results/kt_v1 --tier 1 --ref "bge-m3/dense"
`compare_report.py` her model için %95 güven aralığı ve referansa göre eşleştirilmiş farkı verir ("anlamlı mı?").
Chunk uzunluğu: `results/<run>/chunk_stats.csv` (karakter dağılımı) ve summary.csv içindeki `tok_p50 / tok_p90 / tok_max /
trunc_pct` (modelin kendi tokenizer'ıyla; `trunc_pct` = max_seq_length'i aşıp KIRPILAN chunk yüzdesi). slices.csv içinde
`gold_len=` (doğru chunk'ın uzunluğuna göre) ve `gold_truncated=` dilimleri var.
Chunking deneyi (boyut, overlap, prefix): `configs/chunk_experiment.yaml`.

## '+filtre' modu (gerçek sistemin çalışma biçimi)
Her mod için `<mod>+filtre` satırı da üretilir: sorgudan ilaç adı tanınır (`embbench/drugid.py`, altın drug_id'ye bakmaz),
arama o ilacın chunk'larıyla sınırlanır; iki ilaç tanınırsa her ilaçtan sırayla sonuç alınır; ilaç tanınmazsa filtresiz aranır.
Marka birden çok dozda varsa sorgudaki rakamla daraltılır ("24 mg"); rakam yoksa tüm dozlar kalır.
Tanıma kalitesi `detect_ok` sütununda (sorulan ilaç tanınanlar arasında mı). Tanıma hatası filtreli sonuca yansır.
Filtresiz modlar saf embedding kalitesini, filtreli modlar sistemin gerçek davranışını ölçer; ikisi birlikte okunmalı.
Kapatmak için config'te `filtered_modes: false`.

## Yeni model eklemek
`configs/bench.yaml > models` altına blok ekle. e5 / Qwen3 gibi modellerde `query_prefix` / `passage_prefix`
ZORUNLU; yanlış prefix modeli haksız yere kötü gösterir. BGE-M3 prefix istemez; `kind: bgem3` dense, sparse ve
hybrid (dense + 0.3 sparse) sonuçlarını ayrı satırlarda verir.

## Soru setleri
Ayrıntı: `SORU_SETI.md`. Özet: Tier 0 şablon, **Tier 1 altın (arkadaşın elle yazdığı 66 soru, `results/queries_gold.jsonl`)**,
Tier 2 çoklu ilaç, Tier 3 LLM + onay. Altın seti yeniden üretmek için:
    python scripts/import_gold_set.py --src soru_seti.jsonl --out results/queries_gold.jsonl
İlgililik chunk ID'sine değil (ilaç, bölüm | kanıt cümlesi) bilgisine bağlıdır; chunking değişse de aynı sorular geçerlidir.
Arkadaşın üretim chunking'iyle ölçmek için `data:` altında `chunks_jsonl` + `drugs_jsonl` kullan (bench.yaml'da örnek var).

## Temizlik metrikleri
katı + esnek (`_len`) hit/MRR/nDCG, wrong_drug_top1, unrelated_drug_top1, cover_all@5 (çoklu ilaç), abst_auroc (cevapsızlar). Okuma rehberi: SORU_SETI.md.

## Ham vs temiz veri
`data:` altına ikinci bir versiyon ekle (aynı ilaçların ham OCR çıktısı). Tablo model x veri versiyonu olarak çıkar.

## Sınırlar
- BGE-M3 sparse/hybrid ve ST sarmalayıcıları bu kodda GPU'suz ortamda yazıldı; harness TF-IDF baseline ile test edildi,
  gerçek modellerle ilk çalıştırmada küçük bir uyarlama gerekebilir. ColBERT modu yok.
- Arama exact (numpy). Qdrant / pgvector karşılaştırması ayrı bir adımdır (ANN recall, gecikme, metadata filtresi, hybrid).

## Arkadaşın paketiyle eşleşme testi (parity)

`configs/parity.yaml`: onların `chunks.jsonl`/`drugs.jsonl`'ı olduğu gibi, Run A (`embed_field: text`) ve Run B (`embed_text`),
`evidence_match: raw` (degerlendir.py ile aynı kanıt eşleşmesi), belge vektörleri fp16'ya yuvarlanır (halfvec).
`detections_json` verilirse her modda ek olarak `<mod>+tani` çalışır (onların `ilac_tani_sonuclari.json` dosyasındaki ilaçlarla filtreli arama).
Her çalıştırma `results/<run>/soru_bazli_*.json` yazar (onların `bizim_sonuclar_*.json` biçimi);
`python scripts/diff_with_friend.py --ours ... --theirs ...` iki aracı soru soru karşılaştırır.
`evidence_match`: `raw` (onlarla birebir), `exact` (harf büyüklüğü/aksan farkı yok), `fuzzy` (varsayılan; OCR farklarını da tolere eder).
Yeni metrikler: `unrelated_ingredient_top1` (başka ETKEN maddeden 1. sonuç; onların "ilgisiz ilaç@1"), `dose_sibling_top1` (doza özgü soruda başka dozlu kardeş 1. sırada).
