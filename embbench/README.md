# KT embedding benchmark

Aynı chunk'lar, aynı sorular, aynı metrikler; yalnızca embedding modeli değişir.

## Çalıştırma
    pip install -r requirements.txt
    # configs/bench.yaml içindeki data yollarını kendi bilgisayarına göre düzelt
    python run_benchmark.py --config configs/bench.yaml --models tfidf-char-baseline,bge-m3
    python -m pytest tests

Çıktılar `results/<run_name>/`: `summary.md` (ana tablo), `slices.csv` (tier / bölüm / ad varyantı kırılımı),
`per_query.jsonl` (her sorgunun top-1'i ve tüm metrikleri; hata analizi için).
Embedding'ler `cache/` altında saklanır; modeli bir kez çalıştırmak yeter.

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
