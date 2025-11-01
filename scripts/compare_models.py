"""Compare federated and centralized baselines on the simulated dataset."""
from __future__ import annotations

import math

from fed_mas.config import FederatedConfig, LLMConfig, SimulationConfig, StudentProfile
from fed_mas.data.simulated_privacy_dataset import SimulatedLearningDataset
from fed_mas.evaluation.performance import evaluate_models
from fed_mas.federated.model import LogisticModel
from fed_mas.workflows.training_pipeline import FedMASPipeline
from fed_mas.utils import concat_vectors, stack_rows


def centralized_training(features, labels, epochs: int, lr: float) -> LogisticModel:
    model = LogisticModel.initialize(len(features[0]))
    weights, bias = model.parameters()
    for _ in range(epochs):
        grad_w = [0.0 for _ in weights]
        grad_b = 0.0
        for row, label in zip(features, labels):
            logits = sum(w * x for w, x in zip(weights, row)) + bias
            prob = 1 / (1 + math.exp(-logits))
            error = prob - label
            for idx, value in enumerate(row):
                grad_w[idx] += value * error
            grad_b += error
        grad_w = [g / len(features) for g in grad_w]
        grad_b /= len(features)
        weights = [w - lr * g for w, g in zip(weights, grad_w)]
        bias -= lr * grad_b
    model.load_parameters(weights, bias)
    return model


def main() -> None:
    dataset = SimulatedLearningDataset()
    learners = [("student_a", 120), ("student_b", 120), ("student_c", 120)]
    splits = dataset.generate_splits(learners)

    config = SimulationConfig(
        students=[
            StudentProfile(identifier="student_a", conversation_style="苏格拉底式提问"),
            StudentProfile(identifier="student_b", conversation_style="文化辩论"),
            StudentProfile(identifier="student_c", conversation_style="编程调试"),
        ],
        federated=FederatedConfig(rounds=5, local_epochs=2, learning_rate=0.2),
        local_llm=LLMConfig(provider="ollama", model="deepseek-r1:8b"),
        teacher_llm=LLMConfig(provider="deepseek", model="deepseek-chat"),
    )

    pipeline = FedMASPipeline(config)
    pipeline.dataset = dataset
    summary = pipeline.run(records_per_student=120)
    federated_model = summary.final_model

    stacked_features = stack_rows([split.features for split in splits.values()])
    stacked_labels = concat_vectors([split.labels for split in splits.values()])
    centralized_model = centralized_training(stacked_features, stacked_labels, epochs=10, lr=0.1)

    reports = evaluate_models(
        {"federated": federated_model, "centralized": centralized_model},
        stacked_features,
        stacked_labels,
    )

    print("=== 模型性能对比 ===")
    for name, report in reports.items():
        print(f"{name}: accuracy={report.accuracy:.3f}, loss={report.loss:.3f}")


if __name__ == "__main__":
    main()
