"""Stage Qwen Migration: Build Experimental 1024-d Qwen Index, Benchmark, Promote, or Rollback."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.embeddings import CloudflareQwenEmbeddingProvider, get_embedding_provider
from backend.hybrid_retriever import HybridRetriever
from backend.indexer import index_pending_chunks
from backend.retriever_runtime import reset_runtime_retriever
from backend.sqlite_store import (
    SQLiteDocumentStore,
    restore_sqlite_database,
    verify_sqlite_database,
)

EXP_DIR = Path("data/experimental_qwen")
EXP_DB = EXP_DIR / "gndec_qwen_exp.db"
ACTIVE_DB = Path("data/gndec_assistant.db")
ACTIVE_INDEX_DIR = Path("data/sample_index")
INDEX_PREFIX = "phase4b_sample"


def build_experimental(backup_dir: Path) -> None:
    ck = json.loads((backup_dir / "PRE_QWEN_CHECKSUMS.json").read_text(encoding="utf-8"))
    sqlite_backup = Path(ck["sqlite_backup"])
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sqlite_backup, EXP_DB)

    # Purge 768-d Gemini embeddings in experimental DB so 768d and 1024d are NEVER mixed
    conn = sqlite3.connect(str(EXP_DB))
    conn.execute("DELETE FROM chunk_embeddings")
    conn.execute("UPDATE chunks SET index_status='pending', embedding_model=NULL, embedding_dim=NULL")
    conn.commit()
    conn.close()

    provider = get_embedding_provider(reload_settings=True)
    assert isinstance(provider, CloudflareQwenEmbeddingProvider), type(provider)
    assert provider.dimension == 1024

    store = SQLiteDocumentStore(EXP_DB)
    res = index_pending_chunks(
        store,
        provider=provider,
        scope="sample",
        batch_size=16,
        inter_batch_delay_sec=0.2,
        max_texts_per_min=160,
        max_tokens_per_min=80000,
    )
    print("EXP_INDEX_RESULT:", res)
    assert res["failed_chunks"] == 0 and res["remaining_pending"] == 0, res

    idem = index_pending_chunks(store, provider=provider, scope="sample", batch_size=16)
    assert idem["embedded_now"] == 0, idem

    ret = HybridRetriever.from_sqlite_store(
        store,
        embedding_model=provider.model,
        embedding_dim=provider.dimension,
        embedding_provider=provider,
    )
    ret.save_index_bundle(EXP_DIR, prefix=INDEX_PREFIX)

    reloaded = HybridRetriever.load_index_bundle(
        EXP_DIR,
        store,
        prefix=INDEX_PREFIX,
        embedding_provider=provider,
        expected_dimension=1024,
    )
    v = verify_sqlite_database(EXP_DB)
    assert v["ok"], v
    assert reloaded.faiss_index.ntotal == v["table_counts"]["chunks"] == v["table_counts"]["chunk_embeddings"]
    print("EXP_VERIFIED:", v["table_counts"], "faiss_ntotal=", reloaded.faiss_index.ntotal, "dim=", reloaded.dimension)


def promote_experimental() -> None:
    v_exp = verify_sqlite_database(EXP_DB)
    assert v_exp["ok"], v_exp
    restore_sqlite_database(EXP_DB, ACTIVE_DB, verify=True)
    for fname in (f"{INDEX_PREFIX}.faiss", f"{INDEX_PREFIX}_manifest.json"):
        tmp = ACTIVE_INDEX_DIR / f"{fname}.tmp"
        shutil.copy2(EXP_DIR / fname, tmp)
        os.replace(tmp, ACTIVE_INDEX_DIR / fname)
    reset_runtime_retriever()
    v_live = verify_sqlite_database(ACTIVE_DB)
    assert v_live["ok"], v_live
    print("PROMOTED_QWEN_1024_LIVE:", v_live["table_counts"])


def rollback(backup_dir: Path) -> None:
    ck = json.loads((backup_dir / "PRE_QWEN_CHECKSUMS.json").read_text(encoding="utf-8"))
    restore_sqlite_database(Path(ck["sqlite_backup"]), ACTIVE_DB, verify=True)
    for fname in (f"{INDEX_PREFIX}.faiss", f"{INDEX_PREFIX}_manifest.json"):
        shutil.copy2(backup_dir / fname, ACTIVE_INDEX_DIR / fname)
    shutil.copy2(backup_dir / ".env", Path(".env"))
    reset_runtime_retriever()
    print("ROLLED_BACK_TO_GEMINI_768 from", backup_dir)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--build-experimental", action="store_true")
    p.add_argument("--promote", action="store_true")
    p.add_argument("--rollback", type=Path)
    p.add_argument("--backup-dir", type=Path, default=Path("data/backups/pre_qwen_1024_20261208_152514Z"))
    args = p.parse_args()
    if args.build_experimental:
        build_experimental(args.backup_dir)
    elif args.promote:
        promote_experimental()
    elif args.rollback:
        rollback(args.rollback)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
