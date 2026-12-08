"""Label-independent evidence rendering and explicitly partitioned GRPO records."""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from graft.common.structures import canonical_smiles


def _peaks(value):
    peaks = []
    for pair in value:
        if len(pair) != 2:
            raise ValueError("Each peak must contain m/z and intensity")
        mz, intensity = map(float, pair)
        if not math.isfinite(mz) or not math.isfinite(intensity) or mz <= 0 or intensity < 0:
            raise ValueError("Invalid peak")
        peaks.append([mz, intensity])
    return sorted(peaks)


def build_prompt(record):
    """Render only observable fields; preserve retrieval order and all supplied peaks.

    Candidate descriptors are recomputed uniformly. Extra input fields are never
    interpolated, including identifiers, supervision and retrieval scores.
    """
    candidates = []
    for index, candidate in enumerate(record["candidates"], 1):
        canonical = canonical_smiles(candidate["smiles"])
        mol = Chem.MolFromSmiles(canonical)
        candidates.append({
            "candidate_index": index,
            "smiles": canonical,
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "exact_mass": Descriptors.ExactMolWt(mol),
            "logp": Descriptors.MolLogP(mol), "tpsa": Descriptors.TPSA(mol),
            "h_bond_donors": Descriptors.NumHDonors(mol),
            "h_bond_acceptors": Descriptors.NumHAcceptors(mol),
            "predicted_peaks": (None if candidate.get("predicted_peaks") is None
                                else _peaks(candidate["predicted_peaks"])),
        })
    if not candidates:
        raise ValueError("At least one candidate is required")
    precursor = float(record["precursor_mz"])
    if not math.isfinite(precursor) or precursor <= 0:
        raise ValueError("Invalid precursor m/z")
    payload = {"observed_peaks": _peaks(record["observed_peaks"]),
               "precursor_mz": precursor, "adduct": str(record["adduct"]),
               "candidates": candidates}
    return [
        {"role": "system", "content": (
            "Compare the candidate molecules with the observed tandem mass spectrum and "
            "candidate-specific simulated spectra. Simulated evidence may be incomplete or "
            "inaccurate. Select the best-supported candidate. Return one JSON object with "
            "candidate_index (one-based integer), confidence (high, medium, or low), "
            "runner_up (one-based integer or null), and interpretation (brief evidence-based explanation).")},
        {"role": "user", "content": json.dumps(payload, allow_nan=False, sort_keys=True)},
    ]


def prepare_records(records):
    """Build train/validation Parquet rows and label-free test rows.

    Molecule identifiers must be stable connectivity identifiers supplied by the
    dataset, not row numbers. No automatic repartitioning is performed.
    """
    result = {"train": [], "validation": [], "test": []}
    seen = set()
    molecule_splits = defaultdict(set)
    for record in records:
        split = record["split"]
        if split not in result:
            raise ValueError("Unknown split")
        if any(not isinstance(record.get(key), str) or not record[key].strip()
               for key in ("sample_id", "molecule_id")):
            raise ValueError("Nonempty string identifiers are required")
        sample_id, molecule = record["sample_id"].strip(), record["molecule_id"].strip()
        if re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", molecule):
            molecule = molecule.split("-")[0]
        if not sample_id or not molecule or sample_id in seen:
            raise ValueError("Empty or duplicate sample identifier")
        seen.add(sample_id)
        molecule_splits[molecule].add(split)
        if len(molecule_splits[molecule]) > 1:
            raise ValueError("Molecule occurs across splits")
        row = {"sample_id": sample_id, "prompt": build_prompt(record),
               "candidate_count": len(record["candidates"])}
        if split != "test":
            target = record["target_index"]
            if type(target) is not int or not 1 <= target <= row["candidate_count"]:
                raise ValueError("Training and validation require a reachable target_index")
            row.update(data_source="graft", ability="molecular_identification",
                       reward_model={"style": "rule", "ground_truth": {
                           "target_index": target, "candidate_count": row["candidate_count"]}},
                       extra_info={"sample_id": sample_id, "molecule_id": molecule})
        result[split].append(row)
    return result
