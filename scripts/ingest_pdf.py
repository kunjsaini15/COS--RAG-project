# scripts/ingest_pdf.py
import argparse
from server.rag.chunkers import chunk_pdf
from server.rag.table_extractor import extract_semester_table_rows  # if you added earlier (ok if missing)
from server.rag.semester_extractor import extract_semester_headings_rows  # <-- NEW
from server.deps import collection

def main():
    p = argparse.ArgumentParser()
    p.add_argument("pdf")
    p.add_argument("--title", required=True)
    p.add_argument("--doc-id", required=True)
    p.add_argument("--replace", action="store_true")
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args()

    if args.replace:
        try:
            collection.delete(where={"doc_id": args.doc_id})
            print(f"Deleted old chunks for doc_id={args.doc_id}")
        except Exception as e:
            print("Delete skipped:", e)

    ids, docs, metas, total = [], [], [], 0
    def flush():
        nonlocal ids, docs, metas, total
        if ids:
            collection.add(ids=ids, documents=docs, metadatas=metas)
            total += len(ids)
            ids.clear(); docs.clear(); metas.clear()
            print(f"…ingested so far: {total}")

    # 2a) normal text chunks
    for item in chunk_pdf(args.pdf, args.title, args.doc_id):
        ids.append(item["id"]); docs.append(item["document"]); metas.append(item["metadata"])
        if len(ids) >= args.batch: flush()

    # 2b) table rows (optional if you created it)
    try:
        for item in extract_semester_table_rows(args.pdf, args.title, args.doc_id):
            ids.append(item["id"]); docs.append(item["document"]); metas.append(item["metadata"])
            if len(ids) >= args.batch: flush()
    except Exception:
        pass

    # 2c) NEW: headings-based semester rows
    for item in extract_semester_headings_rows(args.pdf, args.title, args.doc_id):
        ids.append(item["id"]); docs.append(item["document"]); metas.append(item["metadata"])
        if len(ids) >= args.batch: flush()

    flush()
    print(f"Ingested {total} chunks from {args.pdf}")

if __name__ == "__main__":
    main()
