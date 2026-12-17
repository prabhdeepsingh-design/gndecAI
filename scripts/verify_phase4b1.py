"""
scripts/verify_phase4b1.py — Live Verification for Phase 4B.1 Corrections
=========================================================================
- Non-destructively migrates & refreshes metadata inside `data/gndec_assistant.db`
  WITHOUT re-embedding the 164 existing 768-dim Gemini vectors (`0` doc embed calls)
- Reloads temporary sample FAISS index (`data/sample_index/phase4b_sample.faiss`)
- Compares BEFORE (`use_query_expansion=False`) vs AFTER (`use_query_expansion=True`)
  for Gurmukhi, Roman Punjabi, and mixed Punjabi-English queries
- Verifies syllabus relevance & insufficient-information handling on the 50-doc sample
- Runs the 28-question evaluation dataset (`tests/fixtures/phase4b1_eval_dataset.json`)
  against live Gemini `RETRIEVAL_QUERY` embeddings (respecting Free Tier rate limits)
- Measures RSS RAM usage and checks zero prohibited local AI modules loaded
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from collections import Counter
from datetime import date

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config import get_settings  # noqa: E402
from backend.embeddings import get_embedding_provider  # noqa: E402
from backend.hybrid_retriever import HybridRetriever  # noqa: E402
from backend.sqlite_store import SQLiteDocumentStore  # noqa: E402
from scripts.verify_phase3 import _get_process_rss_mb  # noqa: E402

PROHIBITED_MODULES = ("torch", "sentence_transformers", "transformers", "ollama", "whisper", "vllm")


def main() -> int:
    rss_start_mb = _get_process_rss_mb()
    settings = get_settings(reload=True)
    store = SQLiteDocumentStore(settings=settings)

    # 1. Refresh metadata non-destructively in SQLite (0 Gemini calls!)
    ref_stats = store.refresh_metadata(reference_date=date(2026, 12, 1))
    print("=== 1. Non-Destructive SQLite Metadata Refresh (0 Gemini calls) ===")
    print(json.dumps(ref_stats))

    db_sum = store.status_summary()
    print("SQLite status summary:", json.dumps(db_sum))
    assert db_sum["documents"] == 50
    assert db_sum["embeddings"] == 164

    provider = get_embedding_provider(reload_settings=True)
    retriever = HybridRetriever.load_index_bundle(
        settings.data_dir / "sample_index",
        store,
        prefix="phase4b_sample",
        embedding_provider=provider,
    )

    # 2. Evaluate all 28 questions (caching query vectors per query so Before/After uses 1 API call/query)
    eval_path = ROOT / "tests" / "fixtures" / "phase4b1_eval_dataset.json"
    eval_cases = json.loads(eval_path.read_text(encoding="utf-8"))
    print(f"\n=== 2. Running {len(eval_cases)}-Question Live Retrieval Evaluation ===")

    results_log = []
    answer_hits_top3 = 0
    answer_total = 0
    insufficient_correct = 0
    insufficient_total = 0
    unverified_outranked_official = 0

    for idx, case in enumerate(eval_cases):
        q = case["query"]
        q_vec = provider.embed_query(q)
        # Polite pacing on Free Tier RPM
        if idx < len(eval_cases) - 1:
            time.sleep(0.35)

        after = retriever.hybrid_search_with_assessment(
            q,
            k=3,
            query_vector=q_vec,
            use_query_expansion=True,
        )
        before = retriever.hybrid_search_with_assessment(
            q,
            k=3,
            query_vector=q_vec,
            use_query_expansion=False,
        )

        hits = after["results"]
        top_sources = [h["source_file"] for h in hits]
        top_bm25_after = hits[0]["bm25_score"] if hits else None
        top_bm25_before = before["results"][0]["bm25_score"] if before["results"] else None
        status_after = after["coverage_assessment"]["status"]

        if case["expected_outcome"] == "answer":
            answer_total += 1
            expected = set(case["expected_sources"])
            hit_ok = bool(expected & set(top_sources))
            if hit_ok and status_after == "sufficient":
                answer_hits_top3 += 1
            # Verify dynamic_web / third_party didn't beat matching verified_official top hit
            if (
                hits
                and hits[0]["source_reliability"] != "verified_official"
                and any(h["source_reliability"] == "verified_official" and h["source_file"] in expected for h in hits)
            ):
                unverified_outranked_official += 1
            outcome_pass = hit_ok and status_after == "sufficient"
        else:
            insufficient_total += 1
            outcome_pass = status_after == "insufficient_information"
            if outcome_pass:
                insufficient_correct += 1

        row_summary = {
            "id": case["id"],
            "category": case["category"],
            "language": case["language"],
            "expected_outcome": case["expected_outcome"],
            "actual_status": status_after,
            "pass": outcome_pass,
            "top_1_before": before["results"][0]["source_file"] if before["results"] else None,
            "top_1_before_bm25": top_bm25_before,
            "top_1_after": hits[0]["source_file"] if hits else None,
            "top_1_after_reliability": hits[0]["source_reliability"] if hits else None,
            "top_1_after_policy": hits[0]["is_confirmed_policy"] if hits else None,
            "top_1_after_bm25": top_bm25_after,
            "top_3_sources": top_sources,
            "reason": after["coverage_assessment"]["reason"],
        }
        results_log.append(row_summary)
        mark = "PASS" if outcome_pass else "FAIL"
        print(
            f"[{mark}] {case['id']} ({case['language']:21s}) exp={case['expected_outcome']:24s} "
            f"got={status_after:24s} | top1={row_summary['top_1_after']} "
            f"(bm25: {top_bm25_before} -> {top_bm25_after}) policy={row_summary['top_1_after_policy']}"
        )

    # 3. Verify trust separation summary inside SQLite
    with store._connect() as conn:
        trust_matrix = conn.execute(
            """
            SELECT source_classification, source_reliability, is_confirmed_policy, recency_status, COUNT(*) AS cnt
            FROM documents
            GROUP BY source_classification, source_reliability, is_confirmed_policy, recency_status
            ORDER BY source_classification
            """
        ).fetchall()

    print("\n=== 3. Document Trust / Policy / Recency Matrix (50 Sample Docs) ===")
    for tm in trust_matrix:
        print(dict(tm))

    rss_end_mb = _get_process_rss_mb()
    loaded_prohibited = [m for m in PROHIBITED_MODULES if m in sys.modules]
    assert not loaded_prohibited, f"Prohibited modules loaded: {loaded_prohibited}"

    punjabi_cases = [r for r in results_log if r["language"] != "english" and r["expected_outcome"] == "answer"]
    punjabi_pass = sum(1 for r in punjabi_cases if r["pass"])

    summary = {
        "answerable_total": answer_total,
        "answerable_top3_and_sufficient_pass": answer_hits_top3,
        "insufficient_info_total": insufficient_total,
        "insufficient_info_pass": insufficient_correct,
        "punjabi_total": len(punjabi_cases),
        "punjabi_pass": punjabi_pass,
        "unverified_outranked_official": unverified_outranked_official,
        "gemini_usage": provider.usage_stats(),
        "rss_start_mb": rss_start_mb,
        "rss_end_mb": rss_end_mb,
        "prohibited_loaded": loaded_prohibited,
    }
    print("\n=== 4. Evaluation Summary ===")
    print(json.dumps(summary, indent=2))
    (settings.data_dir / "sample_index" / "phase4b1_eval_results.json").write_text(
        json.dumps({"summary": summary, "cases": results_log}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return 0 if (answer_hits_top3 == answer_total and insufficient_correct == insufficient_total and unverified_outranked_official == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
