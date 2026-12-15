"""Export the cognitive-bias taxonomy as an open resource with a technical definition at every level.

Inputs (this folder): taxonomy_cognitive_biases_cyberrelevant.json (hierarchy), leaf_definitions.json
(label and definition of every bias), upper_level_definitions.json (label and definition of every
family and cluster). Outputs in resource/: taxonomy.json (nested), taxonomy.csv (one row per bias) and
README.md (readable index). Usage: python src/ontologies/taxonomy/export_taxonomy_resource.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "resource"


def main() -> None:
    tree = json.loads((HERE / "taxonomy_cognitive_biases_cyberrelevant.json").read_text())
    tree = next(iter(tree.values()))
    leaves = json.loads((HERE / "leaf_definitions.json").read_text())
    upper = json.loads((HERE / "upper_level_definitions.json").read_text())
    OUT.mkdir(exist_ok=True)
    nested, rows, missing = [], [], []
    for fam, clusters in tree.items():
        fd = upper["families"].get(fam) or missing.append(fam) or {}
        fam_obj = {"id": fam, "label": fd.get("label", ""), "definition": fd.get("definition", ""), "clusters": []}
        for cl in clusters:
            cd = upper["clusters"].get(cl) or missing.append(cl) or {}
            members = sorted((k for k, v in leaves.items() if v["cluster"] == cl), key=lambda k: leaves[k]["label"].lower())
            cl_obj = {"id": cl, "label": cd.get("label", ""), "definition": cd.get("definition", ""),
                      "biases": [{"id": k, "label": leaves[k]["label"], "definition": leaves[k]["definition"]} for k in members]}
            fam_obj["clusters"].append(cl_obj)
            for b in cl_obj["biases"]:
                rows.append({"bias_id": b["id"], "bias": b["label"], "bias_definition": b["definition"],
                             "cluster_id": cl, "cluster": cl_obj["label"], "cluster_definition": cl_obj["definition"],
                             "family_id": fam, "family": fam_obj["label"], "family_definition": fam_obj["definition"]})
        nested.append(fam_obj)
    if missing:
        raise SystemExit(f"no definition for: {missing}")
    n_b, n_c = len(rows), sum(len(f["clusters"]) for f in nested)
    (OUT / "taxonomy.json").write_text(json.dumps({"name": "Taxonomy of cyber-relevant cognitive biases", "families": nested}, indent=2, ensure_ascii=False) + "\n")
    with (OUT / "taxonomy.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    md = [f"# Taxonomy of cyber-relevant cognitive biases\n",
          f"{n_b} cognitive biases in {n_c} clusters and {len(nested)} families, organised by mechanism: a cluster groups biases that distort the same cognitive process, and a family groups clusters that act on the same domain of processing. Every level carries a technical definition. Machine-readable versions: [`taxonomy.json`](taxonomy.json) (nested) and [`taxonomy.csv`](taxonomy.csv) (one row per bias).\n"]
    for f in nested:
        md.append(f"\n## {f['label']}\n\n{f['definition']}\n")
        for c in f["clusters"]:
            md.append(f"\n### {c['label']}\n\n{c['definition']}\n\n| Bias | Definition |\n| --- | --- |")
            md += [f"| {b['label']} | {b['definition']} |" for b in c["biases"]]
    (OUT / "README.md").write_text("\n".join(md) + "\n")
    print(f"{n_b} biases, {n_c} clusters, {len(nested)} families -> {OUT}")


if __name__ == "__main__":
    main()
