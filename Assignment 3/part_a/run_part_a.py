"""
Part A - the RAG pipeline, measured.

Runs the same questions against
  BASELINE  'documents'          one entry per file       (starter design)
  IMPROVED  'documents_chunked'  one entry per section    (chunking + metadata)
and prints, for every question: what was retrieved, whether it is relevant,
and how much text would be handed to the LLM.

It also shows one case where semantic search beats exact keyword matching.

Run (from the project root):
    PYTHONPATH=src python part_a/run_part_a.py
"""

import json
import os
import re
import sys
from pathlib import Path

os.environ["TQDM_DISABLE"] = "1"

import chromadb

from server.config import CONFIG
from server.embeddings import get_embedder

# ---------------------------------------------------------------------------
# Test set. 'file' / 'section' are the HUMAN-LABELLED correct answer, written
# by reading the documents, so retrieval can be scored objectively.
# ---------------------------------------------------------------------------
QUESTIONS = [
    {"q": "What time do you close on Friday?",
     "file": "hours_access.txt", "section": "WHEN WE ARE OPEN"},
    {"q": "Can I bring my dog to the cafe?",
     "file": "faq.txt", "section": "ANIMALS"},
    {"q": "Do you have oat milk?",
     "file": "allergens.txt", "section": "WITHOUT MILK"},
    {"q": "How much does a flat white cost?",
     "file": "menu_drinks.txt", "section": "ESPRESSO BAR"},
    {"q": "How do I get there from the station?",
     "file": "hours_access.txt", "section": "GETTING HERE"},
    {"q": "Is there wifi and where can I plug in my laptop?",
     "file": "faq.txt", "section": {"IS THERE WIRELESS INTERNET?", "POWER OUTLETS"}},
    {"q": "Are there any vegan options?",
     "file": "allergens.txt", "section": "WITHOUT ANIMAL PRODUCTS"},
    {"q": "Who owns the cafe and why is it called the Wandering Kettle?",
     "file": "story.txt", "section": {"THE OWNER", "THE NAME"}},
]

# Queries chosen BEFORE looking at results because their key words do not appear in the answer text.
# All of them are reported, whether or not semantic search wins.
SEMANTIC_CASES = [
    ("I want something warm to drink because it is freezing outside", "menu_drinks.txt", "TEA AND OTHER THINGS"),
    ("Is there somewhere to charge my phone?", "faq.txt", "POWER OUTLETS"),
    ("Can I bring my puppy?", "faq.txt", "ANIMALS"),
    ("Do you accept credit cards?", "faq.txt", "PAYMENT"),
]

STOP = {"the", "a", "an", "to", "i", "do", "you", "is", "it", "of", "and", "my", "can", "in", "on",
        "because", "there", "where", "how", "what", "are", "any", "me", "we", "for", "or", "at", "be"}


def tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z]+", text.lower()) if t not in STOP}


def keyword_rank(chunks: list[dict], query: str) -> list[tuple[int, dict]]:
    """Plain exact-word matching: score = number of query words found verbatim."""
    q = tokens(query)
    scored = [(len(q & tokens(c["text"])), c) for c in chunks]
    return sorted(scored, key=lambda x: -x[0])


def open_collections():
    emb = get_embedder()
    client = chromadb.PersistentClient(path=str(CONFIG["chroma_path"]))
    base = client.get_collection("documents", embedding_function=emb.function)
    imp = client.get_collection("documents_chunked", embedding_function=emb.function)
    return emb, base, imp


def query(coll, emb, text, k):
    r = coll.query(query_texts=[emb.query_prefix + text], n_results=k)
    return [
        {"id": i, "dist": d, "meta": m, "text": t.removeprefix(emb.doc_prefix) if emb.doc_prefix else t}
        for i, d, m, t in zip(r["ids"][0], r["distances"][0], r["metadatas"][0], r["documents"][0])
    ]


def is_hit(hit, gold_file, gold_section, chunk_level):
    """Right file (baseline) or right file AND an accepted section (improved)."""
    if hit["meta"]["source"] != gold_file:
        return False
    if not chunk_level:
        return True
    accepted = gold_section if isinstance(gold_section, set) else {gold_section}
    return hit["meta"]["section"] in accepted


def main():
    emb, base, imp = open_collections()
    print(f"Embedding model : {emb.name}")
    print(f"Baseline entries: {base.count()} (whole files)   Improved entries: {imp.count()} (sections)\n")

    summary = {"base": {"top1": 0, "top3": 0, "chars": 0}, "imp": {"top1": 0, "top3": 0, "chars": 0},
               "imp_file_top1": 0, "imp_file_top3": 0}
    rows = []

    for item in QUESTIONS:
        q, gf, gs = item["q"], item["file"], item["section"]
        print("=" * 78)
        print(f"Q: {q}")
        print(f"   expected: {gf}  /  {' or '.join(sorted(gs)) if isinstance(gs, set) else gs}")

        for label, coll, chunk_level, key in (("BASELINE", base, False, "base"), ("IMPROVED", imp, True, "imp")):
            hits = query(coll, emb, q, 3)
            flags = [is_hit(h, gf, gs, chunk_level) for h in hits]
            summary[key]["top1"] += flags[0]
            summary[key]["top3"] += any(flags)
            summary[key]["chars"] += len(hits[0]["text"])
            if key == "imp":
                summary["imp_file_top1"] += hits[0]["meta"]["source"] == gf
                summary["imp_file_top3"] += any(h["meta"]["source"] == gf for h in hits)
            print(f"  {label}:")
            for rank, (h, ok) in enumerate(zip(hits, flags), start=1):
                snippet = h["text"].replace("\n", " ")[:70]
                print(f"    #{rank} d={h['dist']:.3f} {h['meta']['source']:<17} {h['meta']['section']:<26} "
                      f"{'RELEVANT' if ok else 'not it':<8} | {snippet}...")
            rows.append({"q": q, "variant": label, "top1_ok": flags[0], "top1_chars": len(hits[0]["text"]),
                         "top1": f"{hits[0]['meta']['source']} / {hits[0]['meta']['section']}",
                         "dist": round(hits[0]["dist"], 3)})

    n = len(QUESTIONS)
    print("\n" + "=" * 78)
    print("SCORES over", n, "questions")
    print("  metric                                   BASELINE   IMPROVED")
    print(f"  right FILE at rank 1                    {summary['base']['top1']:>6}/{n}   {summary['imp_file_top1']:>6}/{n}")
    print(f"  right FILE within top 3                 {summary['base']['top3']:>6}/{n}   {summary['imp_file_top3']:>6}/{n}")
    print(f"  right SECTION at rank 1 (strict)             n/a   {summary['imp']['top1']:>6}/{n}")
    print(f"  right SECTION within top 3                   n/a   {summary['imp']['top3']:>6}/{n}")
    print(f"  avg chars in the rank-1 passage         {summary['base']['chars'] / n:>9.0f}   {summary['imp']['chars'] / n:>8.0f}"
          "   (text the LLM must read)")

    # ---- top_k effect on the improved collection -------------------------
    print("\n" + "=" * 78)
    print("TOP-K EFFECT (improved collection): chance the right section is among the k results")
    topk = {}
    for k in (1, 2, 3, 5):
        ok = sum(any(is_hit(h, it["file"], it["section"], True) for h in query(imp, emb, it["q"], k))
                 for it in QUESTIONS)
        topk[k] = ok
        print(f"  k={k}: {ok}/{n}   context handed to LLM ~ {k} passages")

    # ---- semantic vs keyword ---------------------------------------------
    print("\n" + "=" * 78)
    print("SEMANTIC vs EXACT-KEYWORD: rank of the correct section among all", imp.count(), "sections")
    print("  (keyword = number of query words that appear verbatim; tied sections shown as a rank range)")
    all_chunks = [{"text": t.removeprefix(emb.doc_prefix) if emb.doc_prefix else t, "meta": m}
                  for t, m in zip(*[imp.get()[k] for k in ("documents", "metadatas")])]
    semantic_rows = []
    for text, gf, gs in SEMANTIC_CASES:
        scored = keyword_rank(all_chunks, text)
        gold_score = next(sc for sc, c in scored if c["meta"]["source"] == gf and c["meta"]["section"] == gs)
        best_kw = 1 + sum(1 for sc, _ in scored if sc > gold_score)       # best case: wins every tie
        worst_kw = sum(1 for sc, _ in scored if sc >= gold_score)         # worst case: loses every tie
        sem = query(imp, emb, text, imp.count())
        sem_rank = next(i for i, h in enumerate(sem, 1) if h["meta"]["source"] == gf and h["meta"]["section"] == gs)
        gold_text = next(c["text"] for c in all_chunks if c["meta"]["source"] == gf and c["meta"]["section"] == gs).lower()
        shared = sorted(tokens(text) & tokens(gold_text))
        print(f"  Q: {text}")
        print(f"     answer section: {gf} / {gs};  query words appearing in it: {shared or 'NONE'}")
        kw = f"{best_kw}" if best_kw == worst_kw else f"{best_kw}-{worst_kw} (tied, score {gold_score})"
        print(f"     keyword rank = {kw:<22} semantic rank = {sem_rank}")
        semantic_rows.append({"q": text, "shared": shared, "keyword": kw, "semantic": sem_rank})

    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/part_a_rows.json").write_text(json.dumps(
        {"embedding": emb.name, "n": n, "rows": rows, "summary": summary, "topk": topk,
         "semantic": semantic_rows, "entries": {"baseline": base.count(), "improved": imp.count()}}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
