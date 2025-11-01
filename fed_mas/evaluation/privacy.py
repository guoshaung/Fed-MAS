"""Privacy assessment utilities relying on the simulated dataset structures."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from ..data.simulated_privacy_dataset import LearnerSplit


@dataclass
class PrivacyAssessment:
    student_id: str
    high_privacy_ratio: float
    medium_privacy_ratio: float
    low_privacy_ratio: float
    composite_score: float


def compute_composite_score(high: float, medium: float, high_weight: float = 0.6, medium_weight: float = 0.3) -> float:
    score = high * high_weight + medium * medium_weight
    return max(0.0, min(1.0, score))


def assess_privacy(splits: Dict[str, LearnerSplit]) -> Dict[str, PrivacyAssessment]:
    assessments: Dict[str, PrivacyAssessment] = {}
    for student_id, split in splits.items():
        counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
        for record in split.metadata:
            counts[record.privacy_level.name] += 1
        total = len(split.metadata) or 1
        high_ratio = counts["HIGH"] / total
        medium_ratio = counts["MEDIUM"] / total
        low_ratio = counts["LOW"] / total
        assessments[student_id] = PrivacyAssessment(
            student_id=student_id,
            high_privacy_ratio=high_ratio,
            medium_privacy_ratio=medium_ratio,
            low_privacy_ratio=low_ratio,
            composite_score=compute_composite_score(high_ratio, medium_ratio),
        )
    return assessments


def summarize_assessments(assessments: Dict[str, PrivacyAssessment]) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for assessment in assessments.values():
        rows.append(
            {
                "student_id": assessment.student_id,
                "high_privacy_ratio": assessment.high_privacy_ratio,
                "medium_privacy_ratio": assessment.medium_privacy_ratio,
                "low_privacy_ratio": assessment.low_privacy_ratio,
                "composite_score": assessment.composite_score,
            }
        )
    return rows
