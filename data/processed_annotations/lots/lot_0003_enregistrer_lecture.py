"""Transcrire les decisions lues dans les TSV, sans classer les cas non lus."""

import csv
import json
from collections import Counter
from pathlib import Path

from src.feature_engineering.annoter_triage import AnnoterTriageCli
from src.feature_engineering.base.annotations.annotation_identity import AnnotationIdentity
from src.feature_engineering.base.annotations.annotation_record import AnnotationRecord
from src.feature_engineering.base.annotations.annotation_repository import AnnotationRepository


ROOT = Path(__file__).resolve().parent
GROUPES_REPRISE_LUS = 798


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


def write_json(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_decisions(name, field):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    indexed = {r[field]: r for r in rows}
    assert len(indexed) == len(rows), f"Decisions dupliquees : {name}"
    assert all(set(r) == {field, "code", "observation"} for r in rows)
    return indexed


def main():
    packet = read_json("lot_0003.json")
    groups = read_json("lot_0003_lecture.json")
    queue = read_json("lot_0003_reprise_lecture.json")
    read_groups = {g["groupe"] for g in queue[:GROUPES_REPRISE_LUS]}
    codes = read_json("lot_0003_codes.json")
    by_group = read_decisions("lot_0003_decisions_nouvelles.tsv", "g")
    by_question = read_decisions("lot_0003_decisions_questions.tsv", "id")
    assert all(r["code"] in codes for r in [*by_group.values(), *by_question.values()])
    assert read_groups <= {int(k) for k in by_group}
    links = {}
    for group in groups:
        for question in group["lignes"]:
            key = question["chemin"], str(question["id"])
            assert key not in links
            links[key] = group, question
    assert len(links) == packet["nombre"] == 5000

    repository = AnnotationRepository(ROOT.parent / "annotations.jsonl")
    before = dict(repository.records)
    responses, decisions, additions = [], {}, []
    for job in packet["enregistrements"]:
        identity, row = job["identite"], job["enregistrement"]
        assert identity == AnnotationIdentity.from_record(identity["dataset"], identity["arborescence"], row,
                                                          occurrence=identity["occurrence"])
        group, question = links[identity["arborescence"], identity["source_id"]]
        assert group["cas"] == (row.get("clinical_case") or "")
        assert question["question"] == row["question"]
        record = repository.lookup(identity)
        if record is not None:
            assert repository.state(identity) != "obsolete"
        else:
            # Seuls les groupes effectivement lus pendant cette reprise sont nouveaux.
            if group["groupe"] not in read_groups:
                continue
            choice = by_question.get(identity["source_id"]) or by_group[str(group["groupe"])]
            level, reference, prefix = codes[choice["code"]]
            record = AnnotationRecord.proposed(identity, niveau_french=level,
                justification=prefix + choice["observation"],
                reference_grille=("FRENCH, grille fournie, " + reference) if reference else "")
            additions.append(record)
        if record["statut"] == "ia":
            responses.append(record)
        decisions[f'{identity["arborescence"]}#{identity["source_id"]}#{identity["occurrence"]}'] = [
            record["niveau_french"], record["justification"], record["reference_grille"]]

    response_path = ROOT / "lot_0003_reponses.jsonl"
    response_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in responses), encoding="utf-8")
    write_json("lot_0003_decisions.json", decisions)
    imported = AnnoterTriageCli.main(["import-ai", "--batch", str(ROOT / "lot_0003.json"),
                                    "--responses", str(response_path)])
    repository.reload()
    assert all(repository.records[k] == value for k, value in before.items())
    assert imported["ajoutees"] == len(additions)
    assert len(repository.records) == len(before) + len(additions)
    examined, pending = [], []
    for position, job in enumerate(packet["enregistrements"], 1):
        identity = job["identite"]
        record = repository.lookup(identity)
        if record is None:
            group, _ = links[identity["arborescence"], identity["source_id"]]
            pending.append({"position_lot": position, "groupe_lecture": group["groupe"], "identite": identity})
        else:
            assert repository.state(identity) in {"ia", "ok"}
            examined.append(record)
    assert len(examined) + len(pending) == 5000
    assert all(repository.lookup(j["identite"]) is not None for j in packet["enregistrements"]
               if links[j["identite"]["arborescence"], j["identite"]["source_id"]][0]["groupe"] in read_groups)
    report = {
        "lot": "lot_0003.json", "taille_lot": 5000,
        "analyses_enregistrees": len(examined), "restant_a_analyser": len(pending),
        "lot_termine": not pending,
        "avec_niveau": sum(r["niveau_french"] is not None for r in examined),
        "niveau_null": sum(r["niveau_french"] is None for r in examined),
        "distribution": dict(Counter(str(r["niveau_french"]) for r in examined)),
        "total_referentiel": len(repository.records), "annotations_precedentes_inchangees": True,
        "statuts": dict(Counter(r["statut"] for r in examined)),
        "questions_sans_cas_lues": 3066,
        "cas_nouveaux_lus_jusqua_groupe": max(read_groups),
        "cas_identiques_deja_lus_questions_reverifiees": 249,
        "points_a_revoir_sans_ecrasement": len(read_json("lot_0003_points_a_revoir.json")),
        "reprise_groupes_lus": GROUPES_REPRISE_LUS,
        "reprise_groupes_total": len(queue),
        "ajouts_derniere_execution": len(additions),
        "ajouts_avec_niveau_derniere_execution": sum(r["niveau_french"] is not None for r in additions),
        "ajouts_null_derniere_execution": sum(r["niveau_french"] is None for r in additions),
    }
    write_json("lot_0003_bilan.json", report)
    write_json("lot_0003_restant.json", {"lot_original": "lot_0003.json", "nombre": len(pending),
                                        "enregistrements_non_analyses": pending})
    write_json("lot_0003_progression_lecture.json", {
        "lot": "lot_0003.json", "taille": 5000, "groupes_connus_questions_relues": 249,
        "groupes_nouveaux_lus_jusqua": max(read_groups), "questions_sans_cas_lues_jusqua": 3066,
        "reprise_fichier": "lot_0003_reprise_lecture.json", "reprise_groupes_lus": GROUPES_REPRISE_LUS,
        "prochain_offset_reprise": GROUPES_REPRISE_LUS,
        "precision": "Aucune annotation generee pour les cas non encore lus ; null signifie analyse, jamais non lu."})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
