import json
from embbench.chunking import Chunk, split_section
from embbench.data import Drug, load_friend_chunks, subset_by_element
from embbench.metrics import abstention_stats, per_query_metrics
from embbench.queries import Query, fold, generate_tier2_multi, is_relevant, relevant_sets, text_contains


def ch(cid, drug, sec, text="x", el="E1"):
    return Chunk(cid, drug, sec, 0, text, text, el, drug)


def test_split_respects_max_chars():
    parts = split_section("\n".join(["satır " * 30] * 20), 1200)
    assert all(len(p) <= 1800 for p in parts) and len(parts) > 1


def test_fold_turkish_case():
    assert fold("PİO-MET'i İLAÇ ıslak") == fold("pio-met'i ilac islak")


def test_evidence_exact_short_and_fuzzy_long():
    assert text_contains("Hıçkırık", "baş ağrısı, HIÇKIRIK ve bulantı")      # kısa: birebir (harf farkı tolere)
    assert not text_contains("Hıçkırık", "hıçkırk yok")                       # kısa + yazım hatası: eşleşmez
    assert text_contains("Yaşlılarda kullanımı dikkatli olmalıdır.", "Yaşlıarda kullanımı dikkatli olmalıdır. Başka.")  # uzun: OCR toleransı


def test_strict_vs_lenient_relevance():
    q = Query("q", "s", 1, "A", evidence="Gün boyu aynı dozla alınır.", equivalent_drug_ids=["B"])
    by = {"A": [ch("a1", "A", "s3", "Gün boyu aynı dozla alınır.")], "B": [ch("b1", "B", "s3", "Gün boyu aynı dozla alınır.")],
          "C": [ch("c1", "C", "s3", "Gün boyu aynı dozla alınır.")]}
    r = relevant_sets(q, by)
    assert r["strict"] == {"a1"} and r["lenient"] == {"a1", "b1"}


def test_unanswerable_has_no_relevant():
    q = Query("q", "s", 1, "A", answerable=False)
    assert not is_relevant(q, ch("a", "A", "s1"))


def test_metrics_values():
    q = Query("q", "s", 0, "A", section="s1")
    ranked = [ch("w", "B", "s1"), ch("r", "A", "s1"), ch("o", "A", "s2")] + [ch(f"z{i}", "C", "s1") for i in range(7)]
    m = per_query_metrics(q, ranked, {"strict": {"r"}, "lenient": {"r"}})
    assert m["hit@1"] == 0 and m["hit@3"] == 1 and m["mrr@10"] == 0.5
    assert m["wrong_drug_top1"] == 1.0 and m["unrelated_drug_top1"] == 1.0 and m["wrong_drug@5"] == 0.6
    assert m["wrong_section_top1"] == 0.0


def test_equivalent_drug_is_wrong_but_not_unrelated():
    q = Query("q", "s", 1, "A", evidence="x", equivalent_drug_ids=["B"])
    ranked = [ch("b1", "B", "s1")] + [ch(f"z{i}", "C", "s1") for i in range(9)]
    m = per_query_metrics(q, ranked, {"strict": {"a1"}, "lenient": {"a1", "b1"}})
    assert m["wrong_drug_top1"] == 1.0 and m["unrelated_drug_top1"] == 0.0
    assert m["hit@1"] == 0.0 and m["hit@1_len"] == 1.0


def test_multi_drug_coverage():
    q = Query("q", "A ile B", 2, "A", targets=[{"drug_id": "A", "section": "s2"}, {"drug_id": "B", "section": "s2"}])
    rel = {"targets": [{"a"}, {"b"}]}
    only_a = [ch("a", "A", "s2")] + [ch(f"z{i}", "C", "s2") for i in range(9)]
    both = [ch("a", "A", "s2"), ch("b", "B", "s2")] + [ch(f"z{i}", "C", "s2") for i in range(8)]
    assert per_query_metrics(q, only_a, rel)["cover_all@5"] == 0 and per_query_metrics(q, only_a, rel)["cover_any@5"] == 1
    assert per_query_metrics(q, both, rel)["cover_all@5"] == 1 and per_query_metrics(q, both, rel)["cover_all@1"] == 0


def test_abstention_auroc():
    assert abstention_stats([0.9, 0.8, 0.7, 0.6], [0.1, 0.2])["abst_auroc"] == 1.0
    assert abstention_stats([0.5, 0.5, 0.5], [0.5])["abst_auroc"] == 0.5


def test_subset_keeps_must_include_and_element_groups():
    ds = [Drug(f"d{i}", "", f"N{i}", "", {}, element=("X" if i < 3 else f"E{i}")) for i in range(20)]
    sub = subset_by_element(ds, 5, seed=1, must_include={"d15"})
    ids = {d.drug_id for d in sub}
    assert "d15" in ids
    xs = {"d0", "d1", "d2"}
    assert xs <= ids or not (xs & ids)  # etken grubu bölünmez


def test_friend_chunks_loader(tmp_path):
    (tmp_path / "drugs.jsonl").write_text(json.dumps({"drug_id": "D1", "drug_name": "X 5 MG", "active_ingredient": "XA"}) + "\n")
    (tmp_path / "chunks.jsonl").write_text(
        json.dumps({"chunk_id": "D1_KT_3_nasil_kullanilir_00", "drug_id": "D1", "text": "t", "section_title": "3. Nasıl kullanılır"}) + "\n")
    drugs, chunks = load_friend_chunks(tmp_path / "chunks.jsonl", tmp_path / "drugs.jsonl")
    assert chunks[0].section == "3_nasil_kullanilir" and chunks[0].element == "XA"


def test_tier2_pairs_differ():
    ds = [Drug(f"d{i}", "", f"NAME{i} 5 MG", f"NAME{i}", {"2_kullanmadan_once_dikkat": "x"}, element=f"E{i}") for i in range(6)]
    qs = generate_tier2_multi(ds, 5, seed=3)
    assert len(qs) == 5 and all(q.targets[0]["drug_id"] != q.targets[1]["drug_id"] for q in qs)


# ---------------------------------------------------------------- yeni özellikler
def test_alt_evidence_counts_as_relevant():
    q = Query("q", "s", 1, "A", evidence="Birinci cümle burada.", alt_evidence=["İkinci cümle başka yerde geçiyor."])
    assert is_relevant(q, ch("1", "A", "s2", "...İkinci cümle başka yerde geçiyor. ..."))
    assert not is_relevant(q, ch("2", "A", "s2", "Alakasız uzun bir metin parçası burada duruyor."))


def test_char_bucket_and_char_stats():
    from embbench.stats import char_bucket, char_stats
    assert char_bucket(300) == "a:<500" and char_bucket(1000) == "c:900-1300" and char_bucket(5000) == "d:>1300"
    s = char_stats([ch("1", "A", "s", "x" * 100), ch("2", "A", "s", "x" * 300)])
    assert s["n_chunks"] == 2 and s["chars_max"] == 300


def test_token_stats_truncation(monkeypatch):
    import sys, types
    from embbench.stats import token_stats

    class Tok:
        @staticmethod
        def from_pretrained(*a, **k):
            return lambda texts, **kw: {"input_ids": [list(range(len(t.split()))) for t in texts]}

    fake = types.SimpleNamespace(AutoTokenizer=Tok)
    monkeypatch.setitem(sys.modules, "transformers", fake)
    texts = ["a " * 10, "a " * 600]
    st, lens = token_stats({"kind": "st", "hf_id": "x", "max_seq_length": 512, "passage_prefix": ""}, texts)
    assert list(lens) == [10, 600] and st["trunc_pct"] == 50.0 and st["tok_max"] == 600
    assert token_stats({"kind": "tfidf"}, texts) == (None, None)


def test_bootstrap_paired_diff_detects_real_gap():
    import importlib.util, numpy as np
    spec = importlib.util.spec_from_file_location("cr", "scripts/compare_report.py")
    cr = importlib.util.module_from_spec(spec); spec.loader.exec_module(cr)
    rng = np.random.default_rng(0)
    base = (rng.random(200) < 0.5).astype(float)
    better = np.maximum(base, (rng.random(200) < 0.4).astype(float))  # her soruda en az base kadar iyi
    same = base.copy()
    M = np.vstack([base, better, same])
    mean, ci, dci = cr.boot(M, 0, 2000, 1)
    assert dci[1][0] > 0            # better: fark aralığı 0'ın üstünde
    assert dci[2][0] == 0 == dci[2][1]  # aynı vektör: fark tam 0


# ---------------------------------------------------------------- ilaç tanıma / filtreli arama
def _drugs_for_recog():
    mk = lambda i, name, brand="": Drug(i, "", name, brand, {}, element="E")
    return [mk("p1", "PIO-MET 15/500 MG FILM TABLET", "PIO-MET"), mk("p2", "PIO-MET 15/850 MG FILM TABLET", "PIO-MET"),
            mk("b8", "BE-STEDY 8 MG TABLET"), mk("b24", "BE-STEDY 24 MG TABLET"),
            mk("mk", "MİKONAFİN %1 KREM"), mk("td", "TD-VAC 0.5 ML IM ENJEKSIYON IÇIN SÜSPANSIYON IÇEREN AMPUL")]


def test_recognizer_variants_and_suffixes():
    from embbench.drugid import DrugRecognizer
    r = DrugRecognizer(_drugs_for_recog())
    for q in ["pio-met nasıl kullanılır", "Pio Met ne işe yarar", "PİO-MET'i aç karnına mı alayım", "piomet yan etkileri"]:
        assert {d for g in r.detect(q) for d in g} == {"p1", "p2"}, q
    assert r.detect("Hamileyim, MİKONAFİN krem kullanabilir miyim?") == [["mk"]]   # %1 ve form kelimeleri marka değil
    assert r.detect("TD-VAC aşısı nasıl saklanır?") == [["td"]]
    assert r.detect("mikonafinin yan etkisi var mı") == [["mk"]]                    # ekli hali


def test_recognizer_strength_narrowing_and_multi_drug():
    from embbench.drugid import DrugRecognizer
    r = DrugRecognizer(_drugs_for_recog())
    assert r.detect("BE-STEDY 24 mg günde kaç kez alınır?") == [["b24"]]
    assert r.detect("PIO-MET 15/850 mg 18 yaşından küçüklere verilebilir mi?") == [["p2"]]   # 18 ilgisiz, 15+850 baskın
    assert r.detect("BE-STEDY günde kaç kez?") == [["b8", "b24"]]                             # rakam yoksa tüm dozlar
    assert [sorted(g) for g in r.detect("pio-met ile mikonafin birlikte kullanılır mı")] == [["p1", "p2"], ["mk"]]
    assert r.detect("Parol çocuklara verilebilir mi?") == []                                   # korpusta yok -> filtre yok


def test_filtered_search_balances_groups():
    import numpy as np
    from embbench.models import EmbOut
    from embbench.retrieval import search
    # 6 chunk; A: 0,1,2  B: 3,4,5. Sorgu A'nın chunk'larına çok, B'ninkilere az benziyor.
    C = EmbOut(dense=np.array([[1, 0], [.9, .1], [.8, .2], [0, 1], [.1, .9], [.2, .8]], dtype=np.float32))
    Q = EmbOut(dense=np.array([[1, 0.05]], dtype=np.float32))
    free, _ = search(Q, C, "dense", k=4)
    assert set(free[0][:3]) == {0, 1, 2}                                  # filtresiz: B hiç gelmez
    flt, _ = search(Q, C, "dense", k=4, allowed=[[np.array([0, 1, 2]), np.array([3, 4, 5])]])
    assert {int(x) for x in flt[0][:2]} == {0, int(flt[0][1])} and any(int(x) >= 3 for x in flt[0][:2])  # ilk ikide A ve B var
    only_b, _ = search(Q, C, "dense", k=3, allowed=[[np.array([3, 4, 5])]])
    assert set(only_b[0]) == {3, 4, 5}


def test_friend_loader_embed_field(tmp_path):
    (tmp_path / "drugs.jsonl").write_text(json.dumps({"drug_id": "D1", "drug_name": "X", "active_ingredient": "XA"}) + "\n")
    (tmp_path / "chunks.jsonl").write_text(json.dumps({"chunk_id": "c", "drug_id": "D1", "text": "ham", "embed_text": "ÖNEK ham",
                                                       "section_title": "1. Nedir"}) + "\n")
    _, ch_ = load_friend_chunks(tmp_path / "chunks.jsonl", tmp_path / "drugs.jsonl", embed_field="embed_text")
    assert ch_[0].text == "ham" and ch_[0].embed_text == "ÖNEK ham"
    _, ch2 = load_friend_chunks(tmp_path / "chunks.jsonl", tmp_path / "drugs.jsonl")
    assert ch2[0].embed_text == "ham"


def test_evidence_match_modes():
    from embbench.queries import text_contains
    ev = "Size kan testleri yapılacaktır."
    assert text_contains(ev, "size kan testleri yapılacaktır.", match="exact")
    assert not text_contains(ev, "size kan testleri yapılacaktır.", match="raw")      # büyük/küçük harf duyarlı
    assert text_contains(ev, "Doktorunuz Size  kan testleri\nyapılacaktır.", match="raw")  # boşluk normalize


def test_friend_loader_uses_section_key(tmp_path):
    import json
    from embbench.data import load_friend_chunks
    d = tmp_path / "d.jsonl"; c = tmp_path / "c.jsonl"
    d.write_text(json.dumps({"drug_id": "x", "drug_name": "A 10 MG", "brand": "A", "active_ingredient": "ETKEN"}) + "\n", encoding="utf-8")
    c.write_text(json.dumps({"chunk_id": "x_1", "drug_id": "x", "section_key": "header", "section_title": "Başlık / Bileşim",
                             "chunk_index": 0, "text": "t", "embed_text": "p\nt"}) + "\n", encoding="utf-8")
    _, chunks = load_friend_chunks(str(c), str(d), embed_field="embed_text")
    assert chunks[0].section == "header" and chunks[0].embed_text == "p\nt"
