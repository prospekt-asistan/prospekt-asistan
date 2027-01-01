import copy

import pytest

from embbench.chunking import chunk_drugs
from embbench.data import Drug
from embbench.evalset import Checker, allocate, make_record, nums, sample_tasks, to_query
from embbench.queries import is_relevant

S1, S3 = "1_nedir_ve_ne_icin_kullanilir", "3_nasil_kullanilir"
FILL = "Bu satır yalnızca parçanın yeterince uzun olmasını sağlayan sıradan bir açıklama cümlesidir. " * 4


def drug(i, name, brand, el, dose):
    return Drug(i, f"{i}.pdf", name, brand, {
        "header": f"KULLANMA TALİMATI\n{name}\nAğızdan alınır.",
        S1: f"{brand} ağrı tedavisinde kullanılır.\n{FILL}",
        S3: f"Yetişkinlerde önerilen doz günde {dose} tablet olup yemekten sonra alınmalıdır.\n{FILL}"}, element=el)


@pytest.fixture()
def ck():
    ds = [drug("a5", "ALFAMED 5 MG TABLET", "ALFAMED", "PARASETAMOL", 2),
          drug("a10", "ALFAMED 10 MG TABLET", "ALFAMED", "PARASETAMOL", 1),
          drug("b", "BETAKS 5 MG TABLET", "BETAKS", "PARASETAMOL", 2),
          drug("c", "GAMADOL 5 MG TABLET", "GAMADOL", "İBUPROFEN", 2)]
    return Checker(ds, chunk_drugs(ds, max_chars=1200))


def rec(ck, q, ev, cat="factual", doc="a5", absent=()):
    t = {"task_id": "S-1", "set": "silver", "category": cat, "drug_id": doc, "drug_name": ck.drugs[doc].drug_name,
         "target_form": "tablet", "section": S3}
    r = {"question": q, "reference_answer": ev, "difficulty": "medium", "absent_terms": list(absent)}
    return ck.check(make_record(t, r, "test"))


EV = "önerilen doz günde 2 tablet olup yemekten sonra alınmalıdır."


def test_clean_record_and_equivalents(ck):
    r = rec(ck, "ALFAMED'in 5 mg'lık olanından bir günde kaç tane içebilirim?", EV)
    assert r["qc"]["errors"] == [] and r["qc"]["warnings"] == []
    assert r["ground_truth_chunk_id"] in r["all_ground_truth_chunk_ids"]
    assert r["equivalent_doc_ids"] == ["b"]  # a10: rakam farklı, c: etken madde farklı


@pytest.mark.parametrize("q,ev,msg", [
    ("Günde kaç tane içebilirim?", EV, "ilaç adı"),
    ("ALFAMED 5 mg günde kaç tane?", "önerilen doz günde 3 tablet", "birebir yok"),
    ("ALFAMED 5 mg önerilen doz günde 2 tablet olup yemekten sonra mı?", EV, "kopyalıyor"),
    ("Yukarıdaki metne göre ALFAMED 5 mg kaç tane?", EV, "metne atıf")])
def test_bad_records_are_caught(ck, q, ev, msg):
    assert any(msg in e for e in rec(ck, q, ev)["qc"]["errors"])


def test_ambiguous_product(ck):
    q = "ALFAMED'den bir günde kaç tane içebilirim?"
    assert any("hangi ürün" in w for w in rec(ck, q, EV)["qc"]["warnings"])
    assert any("hangi ürün" in e for e in rec(ck, q, EV, "disambiguation")["qc"]["errors"])


def test_negative_term_must_be_absent(ck):
    q = "ALFAMED kullanırken greyfurt yiyebilir miyim?"
    assert rec(ck, q, "", "negative", absent=["greyfurt"])["qc"]["errors"] == []
    assert any("belgede geçiyor" in e for e in rec(ck, q, "", "negative", absent=["yemekten"])["qc"]["errors"])
    assert rec(ck, q, "", "negative")["qc"]["errors"]


def test_duplicates(ck):
    a = rec(ck, "ALFAMED 5 mg'dan bir günde kaç tane içebilirim?", EV)
    b = {**copy.deepcopy(a), "query_id": "S-2"}
    ck.check_duplicates([a, b])
    assert not a["qc"]["errors"] and b["qc"]["errors"]


def test_chunk_id_survives_new_chunking(ck):
    r = rec(ck, "ALFAMED 5 mg'dan bir günde kaç tane içebilirim?", EV)
    small = Checker(list(ck.drugs.values()), chunk_drugs(list(ck.drugs.values()), max_chars=200))
    q = to_query(small.check(r))
    assert any(c.chunk_id == r["ground_truth_chunk_id"] and is_relevant(q, c) for c in small.by_drug["a5"])


def test_sampling(ck):
    ds = list(ck.drugs.values())
    sets = {"golden": {"n": 1, "weights": {"disambiguation": 1}}, "silver": {"n": 2, "weights": {"factual": 1, "negative": 1}}}
    ts = sample_tasks(ds, chunk_drugs(ds, max_chars=1200), sets)
    assert len({t["drug_id"] for t in ts}) == len(ts) == 3
    assert ts[0]["sibling"]["drug_id"] in ("a5", "a10")  # yalnızca ALFAMED'in rakamı farklı kardeşi var
    assert ts == sample_tasks(ds, chunk_drugs(ds, max_chars=1200), sets)  # tekrarlanabilir


def test_allocate_and_nums():
    assert allocate(10, {"a": .25, "b": .75}) in ({"a": 3, "b": 7}, {"a": 2, "b": 8})
    assert nums("0,5 mg ve 20 mg") == nums("20 mg, 0.5 mg")
