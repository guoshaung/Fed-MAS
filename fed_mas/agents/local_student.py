"""Local student agent combining conversational and learning capabilities."""
from __future__ import annotations

from typing import Dict

from ..config import StudentProfile
from ..federated.client import FederatedClient
from ..federated.model import LogisticModel
from ..llm.base import ChatModel
from .base import ConversationalAgent


class StudentAgent(ConversationalAgent):
    """Represents a learner node that trains locally and converses via LLM."""

    def __init__(
        self,
        profile: StudentProfile,
        chat_model: ChatModel,
        model: LogisticModel,
        features,
        labels,
        learning_rate: float,
        local_epochs: int,
        clipping_norm: float | None = None,
    ) -> None:
        super().__init__(profile=profile, model=chat_model)
        self.client = FederatedClient(
            student_id=profile.identifier,
            model=model,
            features=features,
            labels=labels,
            learning_rate=learning_rate,
            local_epochs=local_epochs,
            clipping_norm=clipping_norm,
        )

    def train(self) -> Dict[str, object]:
        update = self.client.compute_update()
        return {
            "student_id": self.profile.identifier,
            "update": update,
            "num_samples": update.num_samples,
        }

    def apply_global_model(self, model: LogisticModel) -> None:
        self.client.model.load_parameters(*model.parameters())
