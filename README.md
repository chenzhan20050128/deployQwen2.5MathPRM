cd /root/autodl-tmp/.autodl/deployQwenMathPRM && uvicorn api:app

cd /root/autodl-tmp/.autodl/deployQwenMathPRM && python test_api.py

# api
{
  "question": "计算积分 ∫_0^∞ e^{-x^2} dx",
  "steps": [
    "先设 I = ∫_0^∞ e^{-x^2} dx",
    "则 I^2 = ∫_0^∞ e^{-x^2} dx ∫_0^∞ e^{-y^2} dy = ∫_0^∞ ∫_0^∞ e^{-(x^2+y^2)} dx dy",
    "转换为极坐标：令 x = r cos θ, y = r sin θ, 则 dx dy = r dr dθ",
    "积分区域: x ≥ 0, y ≥ 0 对应 θ 从 0 到 π/2, r 从 0 到 ∞",
    "所以 I^2 = ∫_{θ=0}^{π/2} ∫_{r=0}^{∞} e^{-r^2} r dr dθ",
    "计算内层积分: ∫_0^∞ e^{-r^2} r dr, 令 u = r^2, du = 2r dr, 则 ∫_0^∞ e^{-u} du/2 = [-1/2 e^{-u}]_0^∞ = 1/2",
    "计算外层积分: ∫_0^{π/2} dθ = π/2",
    "所以 I^2 = (1/2) * (π/2) = π/4",
    "因此 I = √(π)/2"
  ]
},
def main(base_url: str = DEFAULT_BASE_URL) -> int:
    health_url = base_url.rstrip("/") + HEALTH_ENDPOINT
    score_url = base_url.rstrip("/") + SCORE_ENDPOINT

    print(f"→ GET {health_url}")
    health_response = _call("GET", health_url)
    print(json.dumps(health_response.json(), indent=2, ensure_ascii=False))

    for idx, payload in enumerate(SCORE_CASES, start=1):
        print(f"\n→ POST {score_url} (case {idx}/{len(SCORE_CASES)})")
        score_response = _call("POST", score_url, json=payload)
        score_json = score_response.json()
        print(json.dumps(score_json, indent=2, ensure_ascii=False))

        scores = score_json.get("scores", [])
        if not isinstance(scores, list) or not scores:
            raise SystemExit(f"Score response for case {idx} did not contain any scores.")

        latency = float(score_json.get("latency_seconds", 0.0))
        average = float(score_json.get("average", 0.0))
        geometric = float(score_json.get("geometric_mean", 0.0))
        minimum = float(score_json.get("minimum", 0.0))
        maximum = float(score_json.get("maximum", 0.0))
        last = float(score_json.get("last", 0.0))
        print(
            f"Summary → latency={latency:.4f}s, mean={average:.4f}, geo={geometric:.4f},"
            f" min={minimum:.4f}, max={maximum:.4f}, last={last:.4f}"
        )

    return 0
   
→ POST http://127.0.0.1:8000/score (case 13/13)
{
  "scores": [
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    0.99609375,
    0.97265625,
    0.99609375,
    0.99609375
  ],
  "average": 0.9956597222222222,
  "geometric_mean": 0.9956244622389834,
  "minimum": 0.97265625,
  "maximum": 1.0,
  "last": 0.99609375,
  "latency_seconds": 0.06267445348203182,
  "model": {
    "model_name": "/root/autodl-tmp/.autodl/deployQwenMathPRM/model",
    "dtype": "bfloat16",
    "device_map": "auto",
    "load_in_4bit": false,
    "max_seq_length": 4096,
    "backend": "Qwen2ForProcessRewardModel",
    "loaded": true
  }
}
Summary → latency=0.0627s, mean=0.9957, geo=0.9956, min=0.9727, max=1.0000, last=0.9961

# Qwen2.5-Math-PRM with Unsloth

使用 [Unsloth](https://github.com/unslothai/unsloth) 加速部署 Qwen2.5-Math-PRM-7B，提供一个极简的 Python 脚本，从命令行对数学推理的每一步打分。

## 🧱 项目结构

```
.
├── README.md
├── api.py
├── requirements.txt
├── src
│   ├── __init__.py
│   └── prm_cli.py
└── examples
    └── sample_steps.txt
```

- `src/prm_cli.py`：主脚本，使用 Unsloth 的 `FastRewardModel` 加载 PRM 并输出每一步得分。
- `api.py`：使用 FastAPI 提供健康检查与推理评分的 HTTP 接口。
- `examples/sample_steps.txt`：示例推理步骤，方便快速体验。

## 🚀 环境准备

1. **创建虚拟环境（推荐）**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **安装依赖**

   ```powershell
   pip install -U pip
   pip install -r requirements.txt
   ```

   > ⚠️ 如果使用 GPU，请根据自身 CUDA 版本从 [PyTorch 官网](https://pytorch.org/) 选择对应的安装命令，然后再安装其它依赖。

## 📝 准备推理步骤

- **文本文件**：将每一步之间用一个空行分隔，参见 `examples/sample_steps.txt`。
- **JSON 文件**：保存为字符串数组，例如 `["step 1", "step 2"]`。
- **命令行参数**：通过 `--steps` 直接传入，每个参数代表一个步骤。

## 🕹️ 使用 CLI

以下命令会加载 `Qwen/Qwen2.5-Math-PRM-7B`，读取示例步骤并输出每一步的奖励分数：
这是再linux中的
```bash
cd /root/autodl-tmp/.autodl/deployQwenMathPRM && python -m src.prm_cli --question "Sue 的火烈鸟问题" --steps-file examples/sample_steps.txt --show-prompts
```

常用参数说明：

- `--model-name`：默认使用官方 `Qwen/Qwen2.5-Math-PRM-7B`。
- `--device-map`：默认 `auto`，也可显式指定 `cuda`、`cpu`。
- `--dtype`：`bfloat16`（默认）、`float16`、`float32`。
- `--load-in-4bit`：启用 4-bit 量化以节省显存。
- `--json-output`：把结果保存为 JSON 文件。
- `--extra-token`：步骤之间使用的分隔符，可保持默认 `<extra_0>`。

示例输出：

```
Question:
Sue 的火烈鸟问题

Step Rewards:
[01] Score=1.0000
第一步描述……
[02] Score=0.1875
第二步描述……
...
Average score: 0.7500
```

## 🌐 启动 FastAPI 服务

项目同时提供一个快速的 HTTP 服务，适合整合到外部系统：

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

- **/health**：返回硬件（CPU/GPU、内存、磁盘）、软件版本（Python、PyTorch、Transformers、FastAPI）以及模型加载状态。
- **/score**：POST JSON `{ "question": "...", "steps": ["...", "..."] }`，返回各步骤得分与平均值。

可选环境变量：

- `PRM_MODEL_PATH`：模型目录或 Hugging Face ID，默认 `model/`。
- `PRM_DTYPE` (`float16`/`bfloat16`/`float32`)，默认 `bfloat16`。
- `PRM_DEVICE_MAP`：传递给 Transformers 的 `device_map` 参数，默认 `auto`。
- `PRM_LOAD_IN_4BIT`：设为 `true` 启用 4-bit 加载。
- `PRM_MAX_SEQ_LENGTH`：chat 模板的最大序列长度，默认 `4096`。

### 调用示例

```bash
# 健康检查
curl http://localhost:8000/health

# 评分请求
curl -X POST http://localhost:8000/score \
   -H "Content-Type: application/json" \
   -d '{
            "question": "Sue 的火烈鸟问题",
            "steps": [
               "Neighbors started with 18 pink flamingos on Friday.",
               "They took back 6 flamingos on Saturday and repainted them white.",
               "On Sunday they added 18 more pink flamingos, giving 30 more pink than white."
            ]
         }'
```

## 💡 开发提示

- 若需要批量调用，可在脚本中导入 `score_steps` 等函数进行二次封装。
- `--show-prompts` 能打印实际送入模型的 chat template，方便调试。
- Qwen PRM 会对 `<extra_0>` 后的 token 进行奖励预测，请确保推理步骤之间使用该分隔符。

## 🛠️ 常见问题

| 问题 | 解决办法 |
| ---- | -------- |
| 没有 GPU 如何运行？ | 设置 `--device-map cpu`，或让 PyTorch 安装 CPU 版本。 |
| 报错 "Unsloth is not installed" | 确认已执行 `pip install -r requirements.txt`。 |
| RuntimeError: No rewards produced | 检查步骤文本，确保至少有一个 `<extra_0>` 分隔符（脚本会自动插入）。 |
| CUDA out of memory | 使用 `--load-in-4bit` 或切换到更小的 PRM 模型。 |

## 📚 参考资料

- [deployQwen3.md](deployQwen3.md)：Unsloth 部署 Qwen3 参考文档。
- [Qwen2.5-Math-PRM Hugging Face 说明](qweMathPRMdoc.md)：模型 API 与示例。
