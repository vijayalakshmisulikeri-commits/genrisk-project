"""
Genetic file parser — supports CSV and VCF formats.
Maps known SNPs (single nucleotide polymorphisms) to disease risk modifiers.
"""

import csv
import io
from typing import Dict

SNP_RISK_MAP: Dict[str, Dict[str, float]] = {
    # --- Diabetes ---
    "rs7903146": {"Diabetes": +0.12},
    "rs1111875": {"Diabetes": +0.08},
    "rs5219":    {"Diabetes": +0.07},
    "rs13266634":{"Diabetes": +0.06},
    "rs10811661":{"Diabetes": +0.06},
    # --- Heart Disease ---
    "rs1333049": {"Heart_Disease": +0.11},
    "rs10757274":{"Heart_Disease": +0.09},
    "rs4977574": {"Heart_Disease": +0.10},
    "rs1122608": {"Heart_Disease": +0.07},
    "rs2681472": {"Heart_Disease": +0.06},
    # --- Hypertension ---
    "rs17367504":{"Hypertension": +0.08},
    "rs1378942": {"Hypertension": +0.07},
    "rs16998073":{"Hypertension": +0.06},
    # --- Stroke ---
    "rs12425791": {"Stroke": +0.10},
    "rs2200733":  {"Stroke": +0.09},
    "rs10033464": {"Stroke": +0.08},
    # --- Kidney Disease ---
    "rs1800629": {"Kidney_Disease": +0.07},
    "rs4293393": {"Kidney_Disease": +0.09},
    "rs77924615":{"Kidney_Disease": +0.12},
    # --- Liver Disease ---
    "rs738409":  {"Liver_Disease": +0.14},
    "rs58542926":{"Liver_Disease": +0.10},
    "rs1260326": {"Liver_Disease": +0.07},
    # --- Cancer ---
    "rs1801270": {"Cancer": +0.08},
    "rs13281615":{"Cancer": +0.07},
    "rs4430796": {"Cancer": +0.09},
    "rs1447295": {"Cancer": +0.08},
    # --- Obesity ---
    "rs9939609": {"Obesity": +0.13},
    "rs1121980": {"Obesity": +0.09},
    "rs6567160": {"Obesity": +0.07},
    "rs17782313":{"Obesity": +0.08},
    # Protective
    "rs4994":    {"Obesity": -0.06},
    "rs1801282": {"Diabetes": -0.05},
}

DISEASES = [
    "Diabetes", "Heart_Disease", "Obesity", "Hypertension",
    "Kidney_Disease", "Liver_Disease", "Stroke", "Cancer"
]


def _init_modifiers() -> Dict[str, float]:
    return {d: 0.0 for d in DISEASES}


def parse_csv(content: str) -> Dict[str, float]:
    modifiers = _init_modifiers()
    reader = csv.DictReader(io.StringIO(content))
    headers = reader.fieldnames or []
    rsid_col = next(
        (h for h in headers if h.lower() in ("rsid", "rs_id", "snp_id", "snp")),
        None
    )
    if not rsid_col:
        return modifiers
    for row in reader:
        rsid = row.get(rsid_col, "").strip().lower()
        if rsid in SNP_RISK_MAP:
            for disease, delta in SNP_RISK_MAP[rsid].items():
                modifiers[disease] = round(modifiers[disease] + delta, 4)
    return modifiers


def parse_vcf(content: str) -> Dict[str, float]:
    modifiers = _init_modifiers()
    for line in content.splitlines():
        if line.startswith("#"):
            continue
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        rsid = parts[2].strip().lower()
        if rsid in SNP_RISK_MAP:
            for disease, delta in SNP_RISK_MAP[rsid].items():
                modifiers[disease] = round(modifiers[disease] + delta, 4)
    return modifiers


def parse_genetic_file(filename: str, content: str) -> Dict[str, float]:
    """Main entry point — auto-detects file type."""
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext == "vcf":
        return parse_vcf(content)
    elif ext == "csv":
        return parse_csv(content)
    else:
        return _init_modifiers()


def summarise(modifiers: Dict[str, float]) -> Dict[str, str]:
    """Human-readable summary of genetic findings."""
    summary = {}
    for disease, delta in modifiers.items():
        if delta > 0.08:
            summary[disease] = f"+{delta*100:.0f}% elevated risk from genetic variants"
        elif delta > 0:
            summary[disease] = f"+{delta*100:.0f}% slight genetic elevation"
        elif delta < 0:
            summary[disease] = f"{delta*100:.0f}% genetic protective factor"
        else:
            summary[disease] = "No significant variants detected"
    return summary