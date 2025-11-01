# Fed-MAS

基于联邦学习的多智能体自适应学习隐私保护机制研究（Fed-MAS）演示项目。

本仓库提供一个可运行的模拟环境，用于探索如何在教育场景下将多智能体系统（MAS）与联邦学习（FL）结合，平衡个性化与数据隐私需求。项目围绕以下目标构建：

- **多智能体协作**：为学生节点准备本地对话代理（默认使用本地 Ollama DeepSeek-R1:8B），并提供远程教师代理（DeepSeek API）。
- **联邦优化**：模拟三个学生节点仅上传梯度（△参数），由联邦服务器聚合并更新全局模型。
- **隐私评估**：使用模拟学习数据集衡量不同学生数据的隐私敏感度，并对比联邦与中心化训练性能。

> ⚠️ 由于本项目仅用于研究与演示，所有隐私数据均为随机生成的模拟数据。请勿在未经审查的真实数据上直接运行。

## 快速开始

1. 安装依赖：

```bash
pip install -e .[dev]
```

2. 启动本地 Ollama 并拉取 DeepSeek-R1:8B：

```bash
ollama pull deepseek-r1:8b
ollama serve
```

3. 配置远程 DeepSeek API 密钥：

```bash
export DEEPSEEK_API_KEY="<your-api-key>"
```

4. 运行联邦训练模拟：

```bash
python scripts/run_fedmas_simulation.py
```

5. 对比联邦与中心化训练：

```bash
python scripts/compare_models.py
```

运行完成后，可查看：

- 每轮联邦训练的准确率与损失。
- 每名学生的隐私风险得分（0~1）。
- 在提供有效 DeepSeek API Key 的情况下，教师代理给出的下一阶段教学建议。

## 代码结构

```
fed_mas/
├── agents/                # 学生代理与教师代理封装
├── config.py              # 联邦与 LLM 配置结构体
├── data/                  # 隐私标签模拟数据集
├── evaluation/            # 隐私与性能评估工具
├── federated/             # 轻量级联邦学习实现
├── llm/                   # 本地 Ollama 与远程 DeepSeek 客户端
└── workflows/             # 训练编排与结果汇总
scripts/                   # 命令行脚本入口
```

## 隐私评估

`fed_mas/data/simulated_privacy_dataset.py` 会为每个学生生成包含情绪、难度、正确率等字段的数据记录，并根据情绪波动与答题表现打标隐私等级：

- **HIGH**：强烈情绪波动或低正确率，敏感度高。
- **MEDIUM**：轻微情绪波动或中等正确率。
- **LOW**：稳定表现，隐私风险低。

`fed_mas/evaluation/privacy.py` 会输出隐私比例与合成得分，帮助评估联邦聚合策略对敏感数据的保护程度。

## 模型对比

`scripts/compare_models.py` 展示了联邦模型与中心化模型在相同模拟数据上的表现。可用于衡量在隐私约束下的性能折衷。

## 测试

运行单元测试验证隐私得分合法性：

```bash
pytest
```

## 安全与合规

- **密钥管理**：DeepSeek API Key 通过 `DEEPSEEK_API_KEY` 环境变量读取，避免硬编码密钥。
- **本地优先**：学生节点仅与本地 Ollama 模型交互，训练时只上传模型参数差值。
- **法规对齐**：流程设计参考《个人信息保护法》与 GDPR 对最小化、目的限制等要求。

## 后续扩展

- 引入知识图谱（KG）增强路径规划器。
- 接入真实学习管理系统（LMS）的匿名化数据。
- 结合差分隐私或安全多方计算进一步强化安全性。
