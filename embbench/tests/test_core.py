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
