"""Reference schema definitions for ORACLE training and annotation."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


JOINT_REFERENCE = os.environ.get("ORALFORMER_JOINT_REFERENCE", "")
HEALTHY_REFERENCE = os.environ.get("ORALFORMER_HEALTHY_REFERENCE", "")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

JOINT_DEFAULT_ARTIFACT = str(
    PROJECT_ROOT
    / "artifacts/oracle/"
    "joint_oral_supervised_l4_c4cap5000_mlp_20260506"
)

HEALTHY_DEFAULT_ARTIFACT = str(
    PROJECT_ROOT
    / "artifacts/oracle/"
    "healthy_filtered_c1_c4_expression1000_logistic_20260503"
)


@dataclass(frozen=True)
class ModeSchema:
    mode: str
    label_columns: dict[str, str]
    reference_version: str
    default_reference: str
    default_artifact: str
    exclude_disease_level5: tuple[str, ...] = ()


SCHEMAS: dict[str, ModeSchema] = {
    "joint": ModeSchema(
        mode="joint",
        label_columns={
            "level1": "celltype_level1",
            "level2": "celltype_level2",
            "level3": "celltype_level3",
            "level4": "celltype_level4",
        },
        reference_version="Disease_scANVI_healthy_20260430_joint_full",
        default_reference=JOINT_REFERENCE,
        default_artifact=JOINT_DEFAULT_ARTIFACT,
    ),
    "healthy": ModeSchema(
        mode="healthy",
        label_columns={
            "level1": "C1",
            "level2": "C2",
            "level3": "C3",
            "level4": "C4",
        },
        reference_version="healthy_ORCF_7k5hvg_300426",
        default_reference=HEALTHY_REFERENCE,
        default_artifact=HEALTHY_DEFAULT_ARTIFACT,
        exclude_disease_level5=("Sleep Apnea", "cancer adjacent tonsil"),
    ),
}

PROVENANCE_COLUMNS = (
    "donor_id",
    "sample_id_raw",
    "sample_name",
    "library_id",
    "study",
    "dataset_name",
    "sample_batch_clean",
)

CONTEXT_COLUMNS = (
    "Disease_level1",
    "Disease_level2",
    "Disease_level3",
    "Disease_level4",
    "Disease_level5",
    "tissue",
    "tier_1",
    "tier_2",
    "tier_3",
    "tier_4",
    "tier_5",
    "tier_6",
)


def get_schema(mode: str) -> ModeSchema:
    try:
        return SCHEMAS[mode]
    except KeyError as exc:
        allowed = ", ".join(sorted(SCHEMAS))
        raise ValueError(f"Unknown mode {mode!r}; expected one of: {allowed}") from exc
