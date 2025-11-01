"""High-level orchestration for the Fed-MAS demo."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from ..agents.local_student import StudentAgent
from ..agents.teacher import TeacherAgent
from ..config import SimulationConfig, StudentProfile
from ..data.simulated_privacy_dataset import SimulatedLearningDataset
from ..evaluation.performance import evaluate_models
from ..evaluation.privacy import assess_privacy, summarize_assessments
from ..federated.model import LogisticModel
from ..federated.server import FederatedServer
from ..llm.deepseek_client import DeepSeekChat
from ..llm.ollama_client import OllamaChat
from ..utils import concat_vectors, stack_rows


@dataclass
class RoundResult:
    round_index: int
    global_accuracy: float
    global_loss: float


@dataclass
class TrainingSummary:
    rounds: List[RoundResult]
    privacy: Dict[str, float]
    final_model: LogisticModel


class FedMASPipeline:
    """Coordinates dataset generation, federated training, and reporting."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.dataset = SimulatedLearningDataset(seed=config.federated.seed)
        self.local_model = OllamaChat(
            model=config.local_llm.model,
            base_url=config.local_llm.base_url or "http://localhost:11434",
        )
        self.teacher_model = DeepSeekChat(
            model=config.teacher_llm.model,
            base_url=config.teacher_llm.base_url or "https://api.deepseek.com/v1",
        )

    def build_students(self, splits) -> List[StudentAgent]:
        students: List[StudentAgent] = []
        for profile in self.config.students:
            split = splits[profile.identifier]
            feature_dim = len(split.features[0]) if split.features else 0
            model = LogisticModel.initialize(dimension=feature_dim, seed=self.config.federated.seed)
            student = StudentAgent(
                profile=profile,
                chat_model=self.local_model,
                model=model,
                features=split.features,
                labels=split.labels,
                learning_rate=self.config.federated.learning_rate,
                local_epochs=self.config.federated.local_epochs,
                clipping_norm=self.config.federated.clipping_norm,
            )
            students.append(student)
        return students

    def run(self, records_per_student: int = 120) -> TrainingSummary:
        splits = self.dataset.generate_splits([(profile.identifier, records_per_student) for profile in self.config.students])
        students = self.build_students(splits)
        first_split = next(iter(splits.values()))
        feature_dim = len(first_split.features[0]) if first_split.features else 0
        server_model = LogisticModel.initialize(dimension=feature_dim, seed=self.config.federated.seed)
        server = FederatedServer(server_model)

        rounds: List[RoundResult] = []
        latest_model = server.broadcast()
        for round_index in range(1, self.config.federated.rounds + 1):
            updates = []
            for student in students:
                student.apply_global_model(latest_model)
                result = student.train()
                updates.append(result["update"])
            server.aggregate(updates)
            latest_model = server.broadcast()
            stacked_features = stack_rows([split.features for split in splits.values()])
            stacked_labels = concat_vectors([split.labels for split in splits.values()])
            report = evaluate_models({"global": latest_model}, stacked_features, stacked_labels)["global"]
            rounds.append(
                RoundResult(
                    round_index=round_index,
                    global_accuracy=report.accuracy,
                    global_loss=report.loss,
                )
            )

        privacy_assessments = assess_privacy(splits)
        privacy_summary = summarize_assessments(privacy_assessments)
        privacy_scores = {row["student_id"]: row["composite_score"] for row in privacy_summary}

        return TrainingSummary(rounds=rounds, privacy=privacy_scores, final_model=latest_model)

    def request_teacher_feedback(self, summary: TrainingSummary) -> Dict[str, str]:
        teacher = TeacherAgent(model=self.teacher_model)
        feedback: Dict[str, str] = {}
        for profile in self.config.students:
            learner_summary = f"隐私风险得分: {summary.privacy.get(profile.identifier, 0):.2f}"
            feedback[profile.identifier] = teacher.plan_feedback(profile, learner_summary)
        return feedback
