"""Task 3F-3D-3 focused tests for US/UK spelling equivalence & Punjabi/Hindi PhD normalization."""

from __future__ import annotations

from backend.query_normalizer import normalize_query_for_retrieval


def test_programs_and_programmes_produce_equivalent_expansions() -> None:
    us = normalize_query_for_retrieval("ECE department vich kehde degree programs ne?")
    uk = normalize_query_for_retrieval("ECE department vich kehde degree programmes ne?")
    assert "programmes" in us["added_expansions"]
    assert "programs" in uk["added_expansions"]
    assert set(us["bm25_tokens"]) == set(uk["bm25_tokens"])
    # Raw tokens preserved in original order at the prefix
    assert us["bm25_tokens"][:7] == ["ece", "department", "vich", "kehde", "degree", "programs", "ne"]
    assert uk["bm25_tokens"][:7] == ["ece", "department", "vich", "kehde", "degree", "programmes", "ne"]


def test_punjabi_phd_normalizes_to_phd_and_doctoral() -> None:
    res = normalize_query_for_retrieval("ਕੀ ਈਸੀਈ ਵਿੱਚ ਬੀਟੈਕ, ਐਮਟੈਕ ਅਤੇ ਪੀਐਚਡੀ ਹਨ?")
    assert "phd" in res["bm25_tokens"]
    assert "doctoral" in res["bm25_tokens"]
    assert "peeaichadee" not in res["bm25_tokens"]
    assert "btech" in res["bm25_tokens"]
    assert "mtech" in res["bm25_tokens"]


def test_hindi_phd_normalizes_to_phd_and_doctoral() -> None:
    res = normalize_query_for_retrieval("क्या ईसीई में बीटेक, एमटेक और पीएचडी उपलब्ध हैं?")
    assert "phd" in res["bm25_tokens"]
    assert "doctoral" in res["bm25_tokens"]
    assert "peeechadee" not in res["bm25_tokens"]
    assert "btech" in res["bm25_tokens"]
    assert "mtech" in res["bm25_tokens"]


def test_raw_tokens_order_preserved_and_expansion_tail_deduplicated() -> None:
    res = normalize_query_for_retrieval("M.Tech or B.Tech programs programs")
    # Raw token multiplicity preserved (duplicate "programs" untouched in raw prefix)
    assert res["bm25_tokens"].count("programs") == 2
    assert res["bm25_tokens"].count("programmes") == 1


def test_admission_open_counselling_dates_still_expanded_once() -> None:
    res = normalize_query_for_retrieval("GNDEC ਵਿੱਚ ਦਾਖਲੇ ਕਦੋਂ ਸ਼ੁਰੂ ਹੋਣਗੇ?")
    assert res["bm25_tokens"].count("counselling") == 1
    assert res["bm25_tokens"].count("dates") == 1
