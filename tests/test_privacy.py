import pytest

from fed_mas.data.simulated_privacy_dataset import SimulatedLearningDataset
from fed_mas.evaluation.privacy import assess_privacy


def test_privacy_scores_within_bounds() -> None:
    dataset = SimulatedLearningDataset(seed=42)
    splits = dataset.generate_splits([("student_a", 50), ("student_b", 60)])
    assessments = assess_privacy(splits)
    for assessment in assessments.values():
        assert 0.0 <= assessment.high_privacy_ratio <= 1.0
        assert 0.0 <= assessment.medium_privacy_ratio <= 1.0
        assert 0.0 <= assessment.low_privacy_ratio <= 1.0
        assert 0.0 <= assessment.composite_score <= 1.0
        total = (
            assessment.high_privacy_ratio + assessment.medium_privacy_ratio + assessment.low_privacy_ratio
        )
        assert total == pytest.approx(1.0, rel=1e-6)
