"""Original value-containment diagnostic, kept distinct from the published percentages."""
from __future__ import annotations
import re
from typing import Any

def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())

def _lower_words(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (text or "").lower())).strip()

def _safe_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]

def build_vocab(driver, database=None) -> dict:
    """Build entity vocabulary from the live graph.

    The graph itself is the source of truth. Model aliases come from both
    ModelRun.modelType and ModelRun.modelFamily, so natural-language surface
    forms resolve to the canonical modelType stored in the graph.
    """

    def run(query: str, params: dict | None = None):
        with driver.session(database=database) as session:
            return [r.data() for r in session.run(query, params or {})]

    biomarkers = run(
        "MATCH (b:biomarker) "
        "RETURN DISTINCT b.name AS name, b.aliases AS aliases, b.key AS key"
    )
    model_runs = run(
        "MATCH (mr:model_run) "
        "RETURN DISTINCT mr.modelType AS modelType, mr.modelFamily AS modelFamily, "
        "mr.classRatio AS classRatio"
    )
    conditions = run("MATCH (c:condition) RETURN DISTINCT c.name AS name")

    biomarker_alias_to_name: dict[str, str] = {}
    biomarker_alias_surface: dict[str, str] = {}
    for row in biomarkers:
        name = row.get("name")
        if not name:
            continue
        aliases = [name, row.get("key")] + _safe_list(row.get("aliases"))
        for alias in aliases:
            if not alias:
                continue
            key = _norm(str(alias))
            if key:
                biomarker_alias_to_name[key] = name
                biomarker_alias_surface[key] = str(alias)

    model_alias_to_type: dict[str, str] = {}
    model_type_to_family: dict[str, str] = {}
    ratios = set()
    for row in model_runs:
        model_type = row.get("modelType")
        family = row.get("modelFamily")
        ratio = row.get("classRatio")
        if ratio:
            ratios.add(str(ratio))
        if not model_type:
            continue
        model_type = str(model_type)
        if family:
            model_type_to_family[model_type] = str(family)
        for alias in [model_type, family]:
            if alias:
                model_alias_to_type[_norm(str(alias))] = model_type

    # These are generic orthographic variants of the canonical modelType
    # tokens, not graph facts.  Add them only if the corresponding modelType
    # actually exists in the graph.
    common_surfaces = {
        "naivebayes": ["naive bayes", "naivebayes"],
        "decisiontree": ["decision tree", "decisiontree"],
        "logisticregression": ["logistic regression", "logisticregression"],
        "randomforest": ["random forest", "randomforest"],
    }
    existing_types = set(model_type_to_family) | set(model_alias_to_type.values())
    for model_type, surfaces in common_surfaces.items():
        if model_type in existing_types:
            for surface in surfaces:
                model_alias_to_type[_norm(surface)] = model_type

    condition_alias_to_name = {}
    for row in conditions:
        name = row.get("name")
        if name:
            condition_alias_to_name[_norm(str(name))] = str(name)

    return {
        "biomarker_alias_to_name": biomarker_alias_to_name,
        "biomarker_alias_surface": biomarker_alias_surface,
        "model_alias_to_type": model_alias_to_type,
        "model_type_to_family": model_type_to_family,
        "ratios": sorted(ratios),
        "condition_alias_to_name": condition_alias_to_name,
    }

def infer_query_type(question: str) -> str:
    """Infer the atomic query family for one decomposition sub-question."""
    q = _lower_words(question)

    if any(x in q for x in ["clinical meaning", "clinical concept", "definition of", "what does"]):
        # Keep this narrow enough that "what does random forest predict" does
        # not become a biomarker-description query.
        if any(x in q for x in ["clinical meaning", "clinical concept", "definition of", "represent clinically"]):
            return "biomarker_description"

    if "accuracy" in q:
        return "model_accuracy"

    if "largest positive local shap" in q or "largest positive" in q and "shap" in q:
        return "local_top_positive"

    if ("largest absolute local shap" in q or "largest absolute" in q and "shap" in q or
            "most strongly" in q and "push" in q):
        return "local_max_abs"

    # "those top k biomarkers" / "that biomarker" is a dependent second
    # searching step: ranking was already done upstream, so this step only
    # needs the global tendency path.
    if re.search(r"\b(those(?: top)? \d+ biomarkers|that biomarker)\b", q):
        if "tendency" in q or "increases" in q:
            return "global_tendency"

    if "global shap" in q and any(x in q for x in ["as each biomarker", "tendency", "increases"]):
        if any(x in q for x in ["top ", "ranked", "importance"]):
            return "global_rank_plus_tendency"

    if any(x in q for x in ["global shap importance rank", "ranked by global shap", "global shap importance"]):
        return "global_rank"

    if any(x in q for x in ["global shap tendency", "as the biomarker value increases", "as each biomarker value increases"]):
        return "global_tendency"

    if "local shap" in q or ("contribution" in q and "positive or negative" in q):
        return "local_shap"

    if "correct" in q or "prediction label" in q or "depression probability" in q or "what prediction" in q or "predict for patient" in q:
        return "prediction"

    if "patient" in q and any(x in q for x in [" value", "measurement", "recorded for patient"]):
        return "patient_biomarker_value"

    return "unknown"

def _extract_top_k(question: str) -> int | None:
    patterns = [
        r"\btop\s+(\d+)\b",
        r"\bwhich\s+(\d+)\s+(?:biomarkers?|features?)\b",
        r"\b(\d+)\s+(?:biomarkers?|features?)\s+have the largest",
    ]
    for pattern in patterns:
        m = re.search(pattern, question, re.I)
        if m:
            return int(m.group(1))
    if re.search(r"\bwhich biomarker has the largest\b", question, re.I):
        return 1
    return None

def extract_entities(question: str, vocab: dict, upstream_rows: list[dict] | None = None) -> dict:
    """Extract entities from one atomic sub-question using live vocabulary."""
    q_norm = _norm(question)

    patient_ids = sorted({
        int(x) for x in re.findall(r"\bpatient\s+(\d+)\b", question, re.I)
    })

    # Longest aliases first prevents a shorter alias from winning when aliases
    # overlap.  Deduplicate by canonical Biomarker.name.
    biomarkers = []
    seen_biomarkers = set()
    aliases = sorted(
        vocab.get("biomarker_alias_to_name", {}).items(),
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
    for alias_norm, canonical in aliases:
        if alias_norm and alias_norm in q_norm and canonical not in seen_biomarkers:
            biomarkers.append(canonical)
            seen_biomarkers.add(canonical)

    # Resolve decomposition coreference from previous searching-step results.
    # Typical decomposition coreference forms are "those 3 biomarkers",
    # "those top 5 biomarkers", and "that biomarker". Without this binding, the current
    # sub-question is under-specified and no generator can know the intended
    # Biomarker.name values.
    has_biomarker_coref = bool(re.search(
        r"\b(those(?: top)? \d+ biomarkers|those biomarkers|that biomarker)\b",
        question,
        re.I,
    ))
    if has_biomarker_coref and upstream_rows:
        for row in upstream_rows:
            candidate = row.get("biomarker") or row.get("b.name") or row.get("name")
            if candidate and candidate not in seen_biomarkers:
                biomarkers.append(str(candidate))
                seen_biomarkers.add(str(candidate))

    model_types = []
    seen_models = set()
    model_aliases = sorted(
        vocab.get("model_alias_to_type", {}).items(),
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
    for alias_norm, model_type in model_aliases:
        if alias_norm and alias_norm in q_norm and model_type not in seen_models:
            model_types.append(model_type)
            seen_models.add(model_type)

    ratios = []
    seen_ratios = set()
    for m in re.finditer(r"\b1\s*(?::|-|to)\s*(\d+)\b", question, re.I):
        ratio = f"1:{m.group(1)}"
        if ratio not in seen_ratios:
            ratios.append(ratio)
            seen_ratios.add(ratio)

    conditions = []
    for alias_norm, canonical in vocab.get("condition_alias_to_name", {}).items():
        if alias_norm and alias_norm in q_norm:
            conditions.append(canonical)
    conditions = list(dict.fromkeys(conditions))

    q_low = question.lower()
    return {
        "query_type": infer_query_type(question),
        "patient_ids": patient_ids,
        "biomarkers": biomarkers,
        "model_types": model_types,
        "ratios": ratios,
        "conditions": conditions,
        "top_k": _extract_top_k(question),
        "all_biomarkers": bool(re.search(r"\b(each|all) available (biomarkers?|features?)\b", q_low)),
        "direction_only": "positive or negative" in q_low and "shap value" not in q_low,
        "has_biomarker_coreference": has_biomarker_coref,
    }

def _norm_val(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, str):
        return v.strip().lower()
    return v

def _flatten_leaves(v):
    """Yield hashable leaf values from a (possibly nested) Neo4j result
    value — a Cypher query can legally RETURN a whole node/map (dict) or a
    list, not just scalar properties, e.g. `RETURN p` or `RETURN p{.*}`."""
    if isinstance(v, dict):
        for vv in v.values():
            yield from _flatten_leaves(vv)
    elif isinstance(v, (list, tuple)):
        for vv in v:
            yield from _flatten_leaves(vv)
    elif v is not None:
        yield v

def _row_vals(row: dict) -> set:
    return {_norm_val(leaf) for v in row.values() for leaf in _flatten_leaves(v)}
FAMILY_DISPLAY = {
    "naivebayes": "naive bayes", "decisiontree": "decision tree",
    "logisticregression": "logistic regression", "randomforest": "random forest",
}

def build_echo_values(question: str, vocab: dict) -> set:
    """Values already given in the question itself (model family, ratio,
    biomarker name) are not "retrieved" facts — a correct Cypher answer is
    not obligated to redundantly echo them back as extra output columns.
    Gold rows often include them anyway (for readability), so they must be
    excluded before scoring or a perfectly correct answer that only returns
    the actually-asked-for value gets penalized for "missing" fields it was
    never asked to return."""
    entities = extract_entities(question, vocab)
    echoes = set()
    for fam in entities["model_types"]:
        echoes.add(_norm_val(FAMILY_DISPLAY.get(fam, fam)))
        echoes.add(_norm_val(fam))
    for r in entities["ratios"]:
        # entity_retrieval.extract_entities already returns "1:N"-formatted ratios.
        echoes.add(_norm_val(r))
    for display in entities["biomarkers"]:
        echoes.add(_norm_val(display))
    if entities["patient_ids"]:
        for pid in entities["patient_ids"]:
            echoes.add(_norm_val(float(pid)))
    return echoes

def score_against_gold(actual_rows: list, gold_rows: list, echo_values: set = None) -> dict:
    """Greedy row-containment match, robust to different column names/order
    and to extra columns in actual_rows. Filter-echo values (see
    build_echo_values) are excluded from both sides before comparing, so
    only the actually-retrieved facts are scored. Returns per-row coverage
    plus a strict (100% field overlap) and lenient (>=50%) match tally."""
    echo_values = echo_values or set()
    if not gold_rows:
        return {"coverage": None, "full_matches": None, "partial_matches": None, "n_gold_rows": 0}

    remaining = [(_row_vals(r) - echo_values, r) for r in actual_rows]
    coverages = []
    for gold_row in gold_rows:
        gvals = _row_vals(gold_row) - echo_values
        if not gvals:
            continue  # every field in this gold row was just a filter echo
        best_idx, best_score = None, -1.0
        for i, (avals, _raw) in enumerate(remaining):
            if not avals:
                continue
            score = len(gvals & avals) / len(gvals)
            if score > best_score:
                best_score, best_idx = score, i
        coverages.append(best_score if best_idx is not None else 0.0)
        if best_idx is not None and best_score > 0:
            del remaining[best_idx]

    full = sum(1 for c in coverages if c >= 0.999)
    partial = sum(1 for c in coverages if c >= 0.5)
    return {
        "coverage": round(sum(coverages) / len(coverages), 4) if coverages else None,
        "full_matches": full,
        "partial_matches": partial,
        "n_gold_rows": len(coverages),
    }

def gold_rows_for(sample):
    rows = []
    for g in sample.get("gold_results", []):
        r = g.get("result")
        if isinstance(r, list):
            rows.extend(x for x in r if isinstance(x, dict))
        elif isinstance(r, dict):
            rows.append(r)
    return rows
