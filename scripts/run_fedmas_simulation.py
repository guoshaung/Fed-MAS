"""Run the Fed-MAS training pipeline with default settings."""
from __future__ import annotations

from fed_mas.config import FederatedConfig, LLMConfig, SimulationConfig, StudentProfile
from fed_mas.workflows.training_pipeline import FedMASPipeline


def main() -> None:
    config = SimulationConfig(
        students=[
            StudentProfile(identifier="student_a", conversation_style="苏格拉底式提问"),
            StudentProfile(identifier="student_b", conversation_style="文化辩论"),
            StudentProfile(identifier="student_c", conversation_style="编程调试"),
        ],
        federated=FederatedConfig(rounds=5, local_epochs=2, learning_rate=0.2, clipping_norm=5.0),
        local_llm=LLMConfig(provider="ollama", model="deepseek-r1:8b", base_url="http://localhost:11434"),
        teacher_llm=LLMConfig(provider="deepseek", model="deepseek-chat", base_url="https://api.deepseek.com/v1"),
    )

    pipeline = FedMASPipeline(config)
    summary = pipeline.run()
    try:
        feedback = pipeline.request_teacher_feedback(summary)
    except RuntimeError as exc:
        feedback = {profile.identifier: f"教师代理不可用: {exc}" for profile in config.students}

    print("=== 联邦训练轮次指标 ===")
    for record in summary.rounds:
        print(f"Round {record.round_index}: accuracy={record.global_accuracy:.3f}, loss={record.global_loss:.3f}")

    print("\n=== 学生隐私风险得分 ===")
    for student_id, score in summary.privacy.items():
        print(f"{student_id}: {score:.3f}")

    print("\n=== 教师代理反馈（需要有效的DeepSeek密钥） ===")
    for student_id, text in feedback.items():
        print(f"{student_id}: {text}")


if __name__ == "__main__":
    main()
