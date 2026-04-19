#!/usr/bin/env python3
"""
Generate synthetic patients/encounters/claims, load Postgres (Supabase-compatible),
push Solr docs, and emit lightweight qrels + corpus for offline evaluation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import uuid
from datetime import date
from pathlib import Path

import httpx
import psycopg
from dotenv import load_dotenv
from faker import Faker

from claims_rag.config import Settings
from claims_rag.retrieval.solr_client import ensure_solr_fields, solr_index_docs

load_dotenv()

fake = Faker()

PAYERS = ["Medicare", "Medicaid", "Aetna", "UnitedHealthcare", "Cigna", "Anthem", "Humana"]
STATUSES = ["paid", "denied", "pending"]
CPTS = [
    ("29881", "knee arthroscopy"),
    ("27447", "total knee arthroplasty"),
    ("45378", "colonoscopy"),
    ("99213", "office visit established"),
    ("73721", "MRI joint lower extremity"),
]
ICDS = [
    ("M17.11", "unilateral primary osteoarthritis right knee"),
    ("K63.5", "polyp of colon"),
    ("I10", "essential hypertension"),
    ("E11.9", "type 2 diabetes mellitus without complications"),
]


def _build_document_text(
    *,
    chief: str,
    proc: str,
    dx: str,
    payer: str,
    status: str,
    denial: str | None,
    notes: str,
) -> str:
    denial_part = f" Denial reason: {denial}." if denial else ""
    return (
        f"Chief complaint context: {chief}. Focus procedure: {proc}. Diagnosis narrative: {dx}. "
        f"Payer: {payer}. Claim status: {status}.{denial_part} Payer notes: {notes}"
    )


def _synthetic_queries_for_claim(document_text: str, payer: str, status: str, denial: str | None) -> list[str]:
    words = [w for w in re.findall(r"[A-Za-z0-9]+", document_text.lower()) if len(w) > 3][:8]
    q1 = " ".join(words[:5]) if words else document_text[:40]
    tail = (denial or "").split()[:4]
    q2 = f"{payer.lower()} {' '.join(tail)}".strip() or f"{payer.lower()} {status}"
    return list(dict.fromkeys([q1, q2]))


async def _push_solr(settings: Settings, docs: list[dict], batch: int) -> None:
    async with httpx.AsyncClient(timeout=120.0) as client:
        await ensure_solr_fields(client, settings)
        for i in range(0, len(docs), batch):
            chunk = docs[i : i + batch]
            await solr_index_docs(client, settings, chunk)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patients", type=int, default=120)
    parser.add_argument("--claims", type=int, default=800)
    parser.add_argument("--clear", action="store_true", help="Truncate existing synthetic tables")
    parser.add_argument("--solr-batch", type=int, default=200)
    args = parser.parse_args()

    settings = Settings()
    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=30.0) as ping:
        ping.get(settings.solr_base_url.rstrip("/") + "/admin/ping").raise_for_status()

    solr_docs: list[dict] = []
    qrels: list[dict] = []
    corpus: list[dict] = []

    with psycopg.connect(settings.database_url) as conn:
        if args.clear:
            conn.execute("TRUNCATE TABLE claims, encounters, patients CASCADE")

        patient_ids: list[uuid.UUID] = []
        for _ in range(args.patients):
            pid = uuid.uuid4()
            patient_ids.append(pid)
            conn.execute(
                """
                INSERT INTO patients (id, member_id, full_name, birth_date)
                VALUES (%s, %s, %s, %s)
                """,
                (pid, f"M-{uuid.uuid4().hex[:12]}", fake.name(), fake.date_of_birth(minimum_age=25, maximum_age=90)),
            )

        encounter_by_patient: dict[uuid.UUID, list[uuid.UUID]] = {p: [] for p in patient_ids}
        for pid in patient_ids:
            for _ in range(random.randint(1, 3)):
                eid = uuid.uuid4()
                encounter_by_patient[pid].append(eid)
                conn.execute(
                    """
                    INSERT INTO encounters (id, patient_id, started_at, chief_complaint, facility)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        eid,
                        pid,
                        fake.date_time_between(start_date="-3y", end_date="now"),
                        fake.sentence(nb_words=8).strip("."),
                        fake.company(),
                    ),
                )

        for _ in range(args.claims):
            pid = random.choice(patient_ids)
            enc_list = encounter_by_patient[pid]
            eid = random.choice(enc_list) if enc_list else None
            payer = random.choice(PAYERS)
            status = random.choices(STATUSES, weights=[0.55, 0.3, 0.15], k=1)[0]
            cpt_code, cpt_desc = random.choice(CPTS)
            icd_code, icd_desc = random.choice(ICDS)
            denial = None
            if status == "denied":
                denial = random.choice(
                    [
                        "Not medically necessary per policy",
                        "Prior authorization missing",
                        "Experimental investigational exclusion",
                        "Duplicate claim submission",
                    ]
                )
            chief = fake.sentence(nb_words=10).strip(".")
            notes = fake.sentence(nb_words=12).strip(".")
            doc = _build_document_text(
                chief=chief,
                proc=cpt_desc,
                dx=icd_desc,
                payer=payer,
                status=status,
                denial=denial,
                notes=notes,
            )
            cid = uuid.uuid4()
            service_date: date = fake.date_between(start_date="-2y", end_date="today")
            amount_cents = random.randint(5_000, 250_000)
            conn.execute(
                """
                INSERT INTO claims (
                  id, patient_id, encounter_id, payer, status, service_date,
                  amount_cents, cpt_codes, icd_codes, denial_reason, payer_notes, document_text
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                (
                    cid,
                    pid,
                    eid,
                    payer,
                    status,
                    service_date,
                    amount_cents,
                    [cpt_code],
                    [icd_code],
                    denial,
                    notes,
                    doc,
                ),
            )
            corpus.append({"id": str(cid), "text": doc})
            for q in _synthetic_queries_for_claim(doc, payer, status, denial):
                qrels.append({"query": q, "claim_id": str(cid), "grade": 1})
            solr_docs.append(
                {
                    "id": str(cid),
                    "document_txt": doc,
                    "payer_s": payer,
                    "status_s": status,
                    "denial_reason_txt": denial or "",
                    "cpt_txt": f"{cpt_code} {cpt_desc}",
                    "icd_txt": f"{icd_code} {icd_desc}",
                    "service_date_s": service_date.isoformat(),
                }
            )
        conn.commit()

    (data_dir / "corpus.jsonl").write_text("\n".join(json.dumps(x) for x in corpus), encoding="utf-8")
    (data_dir / "qrels.jsonl").write_text("\n".join(json.dumps(x) for x in qrels), encoding="utf-8")

    asyncio.run(_push_solr(settings, solr_docs, args.solr_batch))
    print(f"Inserted {args.claims} claims for {args.patients} patients.")
    print(f"Wrote {data_dir/'corpus.jsonl'} and {data_dir/'qrels.jsonl'}")
    print("Next: run scripts/index_embeddings.py, then start the API.")


if __name__ == "__main__":
    main()
