"""Synthetic learning dataset with privacy annotations without external dependencies."""
from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, Iterable, List, Tuple


class PrivacyLevel(Enum):
    LOW = auto()
    MEDIUM = auto()
    HIGH = auto()


@dataclass
class LearningRecord:
    student_id: str
    topic: str
    difficulty: float
    accuracy: float
    emotion_valence: float
    time_on_task: float
    privacy_level: PrivacyLevel


@dataclass
class LearnerSplit:
    student_id: str
    features: List[List[float]]
    labels: List[int]
    metadata: List[LearningRecord]

    def to_dicts(self) -> List[Dict[str, object]]:
        return [
            {
                "student_id": record.student_id,
                "topic": record.topic,
                "difficulty": record.difficulty,
                "accuracy": record.accuracy,
                "emotion_valence": record.emotion_valence,
                "time_on_task": record.time_on_task,
                "privacy_level": record.privacy_level.name,
            }
            for record in self.metadata
        ]


class SimulatedLearningDataset:
    def __init__(self, num_topics: int = 5, seed: int | None = 2025, noise_scale: float = 0.1) -> None:
        self.num_topics = num_topics
        self.seed = seed
        self.noise_scale = noise_scale
        self._rng = random.Random(seed)

    def _sample_privacy_level(self, emotion_valence: float, accuracy: float) -> PrivacyLevel:
        if abs(emotion_valence) > 0.6 or accuracy < 0.4:
            return PrivacyLevel.HIGH
        if abs(emotion_valence) > 0.3 or accuracy < 0.6:
            return PrivacyLevel.MEDIUM
        return PrivacyLevel.LOW

    def _generate_topic_embedding(self) -> List[List[float]]:
        embeddings: List[List[float]] = []
        for _ in range(self.num_topics):
            embeddings.append([self._rng.gauss(0, 1) for _ in range(4)])
        return embeddings

    def _generate_for_student(self, student_id: str, num_records: int) -> LearnerSplit:
        topics = list(range(self.num_topics))
        topic_embedding = self._generate_topic_embedding()

        metadata: List[LearningRecord] = []
        features: List[List[float]] = []
        labels: List[int] = []

        base_mastery = self._rng.uniform(0.4, 0.8)
        for _ in range(num_records):
            topic = self._rng.choice(topics)
            difficulty = self._rng.uniform(0.2, 0.9)
            accuracy = max(0.0, min(1.0, base_mastery + self._rng.gauss(0, self.noise_scale) - 0.3 * difficulty))
            emotion_valence = max(-1.0, min(1.0, self._rng.gauss(0.2 - 0.5 * (1 - accuracy), 0.4)))
            time_on_task = max(5.0, min(60.0, self._rng.gauss(20 + 30 * difficulty, 5)))
            topic_vector = topic_embedding[topic]
            feature_vector = [difficulty, accuracy, emotion_valence, time_on_task / 60.0] + topic_vector
            features.append(feature_vector)
            labels.append(1 if accuracy > 0.6 else 0)
            metadata.append(
                LearningRecord(
                    student_id=student_id,
                    topic=f"Topic-{topic}",
                    difficulty=difficulty,
                    accuracy=accuracy,
                    emotion_valence=emotion_valence,
                    time_on_task=time_on_task,
                    privacy_level=self._sample_privacy_level(emotion_valence, accuracy),
                )
            )

        return LearnerSplit(student_id=student_id, features=features, labels=labels, metadata=metadata)

    def generate_splits(self, learners: Iterable[Tuple[str, int]]) -> Dict[str, LearnerSplit]:
        splits: Dict[str, LearnerSplit] = {}
        for student_id, num_records in learners:
            splits[student_id] = self._generate_for_student(student_id, num_records)
        return splits

    def summarize_privacy(self, splits: Dict[str, LearnerSplit]) -> List[Dict[str, float]]:
        summary: List[Dict[str, float]] = []
        for student_id, split in splits.items():
            counts = {level.name: 0 for level in PrivacyLevel}
            for record in split.metadata:
                counts[record.privacy_level.name] += 1
            total = len(split.metadata) or 1
            summary.append(
                {
                    "student_id": student_id,
                    "high_privacy_ratio": counts["HIGH"] / total,
                    "medium_privacy_ratio": counts["MEDIUM"] / total,
                    "low_privacy_ratio": counts["LOW"] / total,
                }
            )
        return summary
