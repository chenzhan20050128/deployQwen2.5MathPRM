"""CLI for scoring reasoning steps with Qwen2.5-Math-PRM via Unsloth."""

from __future__ import annotations

import argparse
import json
import logging
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, cast
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    import unsloth  # type: ignore[import]

    HAS_UNSLOTH = True
except ImportError:  # pragma: no cover - optional acceleration
    unsloth = None  # type: ignore[assignment]
    HAS_UNSLOTH = False

import torch
import torch.nn.functional as F

try:
    from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerBase
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise SystemExit(
        "transformers is not installed. Install dependencies from " "requirements.txt."
    ) from exc

try:
    from huggingface_hub import snapshot_download
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise SystemExit(
        "huggingface_hub is required. Install dependencies from " "requirements.txt."
    ) from exc

try:  # pragma: no cover - import resolution
    from huggingface_hub import HfHubHTTPError  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - import resolution
    try:
        from huggingface_hub.errors import (
            HfHubHTTPError,  # type: ignore[attr-defined]
        )
    except ImportError:  # pragma: no cover - fallback

        class HfHubHTTPError(Exception):  # type: ignore[override]
            """Fallback Hugging Face hub HTTP error."""


try:  # pragma: no cover - import resolution
    from huggingface_hub import (
        RepositoryNotFoundError,  # type: ignore[attr-defined]
    )
except ImportError:  # pragma: no cover - import resolution
    try:
        from huggingface_hub.errors import (
            RepositoryNotFoundError,  # type: ignore[attr-defined]
        )
    except ImportError:  # pragma: no cover - import resolution
        try:
            from huggingface_hub.utils import (
                RepositoryNotFoundError,  # type: ignore[attr-defined]
            )
        except ImportError:  # pragma: no cover - fallback
            # type: ignore[override]
            class RepositoryNotFoundError(HfHubHTTPError):
                """Fallback RepositoryNotFoundError."""


FastRewardModel = getattr(unsloth, "FastRewardModel", None) if HAS_UNSLOTH else None

DEFAULT_SYSTEM_PROMPT = (
    "Please reason step by step, and put your final answer within "
    "\\boxed{} if applicable."
)

HF_ENDPOINT_CANDIDATES = [
    ("ModelScope", "https://www.modelscope.cn/api/v1/models"),
    ("HF-Mirror", "https://hf-mirror.com"),
]
HF_HUB_MAIN_ENDPOINT = "https://huggingface.co"
HF_TOKEN_DEFAULT = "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"
CANONICAL_MODEL_ID = "Qwen/Qwen2.5-Math-PRM-7B"
MODEL_ALIASES: Dict[str, str] = {
    CANONICAL_MODEL_ID.lower(): CANONICAL_MODEL_ID,
    "qwen2.5-math-prm-7b": CANONICAL_MODEL_ID,
}


logger = logging.getLogger(__name__)
logging.basicConfig(level=os.environ.get("PRM_LOG_LEVEL", "WARNING"))

if HAS_UNSLOTH and FastRewardModel is None:
    warnings.warn(
        "Installed Unsloth version does not expose FastRewardModel; "
        "falling back to transformers."
    )


def _endpoint_reachable(url: str, timeout: float = 3.0) -> bool:
    request = Request(url, method="HEAD")
    try:
        with urlopen(request, timeout=timeout):
            return True
    except HTTPError as err:
        # 401/403/404/405 依然说明站点可访问，只是缺少权限或资源不存在
        if err.code in (401, 403, 404, 405):
            return True
        logger.debug("Endpoint %s returned HTTP %s", url, err.code)
        return False
    except URLError as err:
        logger.debug("Endpoint %s unreachable: %s", url, err.reason)
        return False
    except Exception as err:  # pragma: no cover - 网络异常
        logger.warning("Unexpected error probing %s: %s", url, err)
        return False


def _ensure_hf_endpoint() -> None:
    if os.environ.get("HF_ENDPOINT"):
        return
    for label, endpoint in HF_ENDPOINT_CANDIDATES:
        if _endpoint_reachable(endpoint):
            os.environ.setdefault("HF_ENDPOINT", endpoint)
            logger.info("Using %s (%s) as HF_ENDPOINT", label, endpoint)
            return
        logger.debug("Mirror %s (%s) not reachable", label, endpoint)
    # 警告：所有镜像均不可用，只能回退到 Hugging Face 主站，可能导致下载缓慢。
    warnings.warn("Mirror endpoints unavailable; falling back to huggingface.co.")
    os.environ.setdefault("HF_ENDPOINT", HF_HUB_MAIN_ENDPOINT)


def _ensure_hf_token(token: str = HF_TOKEN_DEFAULT) -> None:
    if not token:
        return
    os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", token)
    os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", token)


def bootstrap_hf_environment() -> None:
    _ensure_hf_token()
    _ensure_hf_endpoint()


def _candidate_models(model_name: str) -> List[str]:
    normalized = model_name.strip()
    key = normalized.lower()
    candidates: List[str] = []

    canonical = MODEL_ALIASES.get(key)
    if canonical and canonical not in candidates:
        candidates.append(canonical)
    if normalized not in candidates:
        candidates.append(normalized)
    return candidates


def ensure_model_available(model_name: str) -> str:
    path_candidate = Path(model_name)
    if path_candidate.exists():
        return str(path_candidate)

    token = os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get(
        "HUGGING_FACE_HUB_TOKEN"
    )
    candidates = _candidate_models(model_name)
    last_error: Exception | None = None

    for candidate in candidates:
        try:
            logger.info("Ensuring model %s is cached", candidate)
            resolved = snapshot_download(repo_id=candidate, token=token)
            return resolved
        except (HfHubHTTPError, RepositoryNotFoundError) as err:
            last_error = err
            logger.warning("Model %s not available: %s", candidate, err)
        except Exception as err:  # pragma: no cover - 网络异常
            last_error = err
            logger.warning(
                "Failed to download %%s due to unexpected error: %%s",
                candidate,
                err,
            )

    if last_error is None:
        message = f"Model '{model_name}' could not be located."
    else:
        message = (
            f"Model '{model_name}' could not be downloaded. "
            f"Last error: {last_error}"
        )
    raise SystemExit(message)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Score reasoning steps with Qwen2.5-Math-PRM using Unsloth."),
    )
    parser.add_argument(
        "--question",
        required=True,
        help="Mathematics problem statement posed to the student model.",
    )
    parser.add_argument(
        "--steps-file",
        type=Path,
        help=(
            "Path to a text file with reasoning steps separated by a blank "
            "line (double line break)."
        ),
    )
    parser.add_argument(
        "--steps-json",
        type=Path,
        help="JSON file containing an array of reasoning steps.",
    )
    parser.add_argument(
        "--steps",
        nargs="*",
        help=(
            "Provide reasoning steps directly on the command line "
            "(one argument per step)."
        ),
    )
    parser.add_argument(
        "--model-name",
        default="/root/autodl-tmp/.autodl/deployQwenMathPRM/model",
        help="Hugging Face model identifier or local path.",
    )
    parser.add_argument(
        "--system-prompt",
        default=DEFAULT_SYSTEM_PROMPT,
        help="System prompt to steer the conversation the PRM evaluates.",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help=("Device map passed to FastRewardModel (e.g. 'auto', 'cuda')."),
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Torch dtype to load the model with.",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        default=True,
        help=("Load the model in 4-bit to save VRAM (QLoRA-style " "quantization)."),
    )
    parser.add_argument(
        "--load-in-8bit",
        action="store_true",
        help=(
            "Load the model in 8-bit (bitsandbytes) to reduce VRAM. "
            "Mutually exclusive with --load-in-4bit."
        ),
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=4096,
        help="Maximum sequence length for tokenization (FastRewardModel).",
    )
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=4096,
        help=(
            "Hard cap on input tokens for this CLI (tokenizer truncation). "
            "Helps avoid OOM."
        ),
    )
    parser.add_argument(
        "--offload-folder",
        type=Path,
        help=(
            "Directory to offload model weights/activations to CPU/NVMe "
            "(transformers fallback)."
        ),
    )
    parser.add_argument(
        "--max-gpu-mem",
        type=str,
        help=(
            "Maximum GPU memory to use, e.g. '10GiB' (transformers fallback). "
            "Excess will be offloaded."
        ),
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Optional path to write step scores as JSON.",
    )
    parser.add_argument(
        "--show-prompts",
        action="store_true",
        help="Print the rendered chat template for debugging.",
    )
    parser.add_argument(
        "--extra-token",
        default="<extra_0>",
        help="Separator token inserted between steps to request PRM scores.",
    )
    return parser.parse_args(argv)


def _resolve_steps(args: argparse.Namespace) -> List[str]:
    sources = [
        ("--steps", args.steps),
        (
            "--steps-file",
            _read_steps_file(args.steps_file) if args.steps_file else None,
        ),
        (
            "--steps-json",
            _read_steps_json(args.steps_json) if args.steps_json else None,
        ),
    ]

    collected: List[str] = []
    for label, value in sources:
        if value:
            if collected:
                message = (
                    "Multiple step sources provided (already set, then "
                    f"{label}). Choose exactly one of --steps, --steps-file, "
                    "or --steps-json."
                )
                raise ValueError(message)
            collected = value

    if not collected:
        raise ValueError(
            "Missing reasoning steps. Use one of " "--steps/--steps-file/--steps-json."
        )
    return collected


def _read_steps_file(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8")
    raw_steps = [block.strip() for block in text.split("\n\n")]
    return [step for step in raw_steps if step]


def _read_steps_json(path: Path) -> List[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(
        isinstance(item, str) for item in payload
    ):
        raise ValueError("JSON file must contain a list of strings (reasoning steps).")
    return [step.strip() for step in payload if step.strip()]


def load_prm_model(args: argparse.Namespace):
    dtype = getattr(torch, args.dtype)
    resolved_model = ensure_model_available(args.model_name)
    if FastRewardModel is not None:
        model, tokenizer = FastRewardModel.from_pretrained(
            model_name=resolved_model,
            dtype=dtype,
            device_map=args.device_map,
            load_in_4bit=args.load_in_4bit,
            max_seq_length=args.max_seq_length,
            trust_remote_code=True,
        )
    else:
        warnings.warn(
            "FastRewardModel unavailable; using transformers AutoModel " "fallback."
        )
        tokenizer = AutoTokenizer.from_pretrained(
            resolved_model,
            trust_remote_code=True,
        )

        model_kwargs = {
            "device_map": args.device_map,
            "trust_remote_code": True,
        }

        if args.load_in_4bit or args.load_in_8bit:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:  # pragma: no cover - runtime dependency
                raise SystemExit(
                    "bitsandbytes is required for 4/8-bit quantization when "
                    "FastRewardModel is unavailable."
                ) from exc
            if args.load_in_4bit and args.load_in_8bit:
                raise SystemExit(
                    "--load-in-4bit and --load-in-8bit are mutually exclusive."
                )

            if args.load_in_4bit:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
            else:  # 8-bit
                quantization_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                )
            model_kwargs["quantization_config"] = quantization_config
        else:
            model_kwargs["dtype"] = dtype

        # Optional offloading controls (transformers fallback only)
        if args.offload_folder:
            offload_path = (
                Path(args.offload_folder)
                if not isinstance(args.offload_folder, Path)
                else args.offload_folder
            )
            offload_path.mkdir(parents=True, exist_ok=True)
            model_kwargs["offload_folder"] = str(offload_path)
        if args.max_gpu_mem:
            # For single-GPU setups; extend if multi-GPU is needed
            model_kwargs["max_memory"] = {0: args.max_gpu_mem, "cpu": "99GiB"}

        config = AutoConfig.from_pretrained(
            resolved_model,
            trust_remote_code=True,
        )
        architecture_names = [
            name.lower() for name in getattr(config, "architectures", [])
        ]
        reward_architectures = {
            "qwen2forprocessrewardmodel",
            "qwen2forrewardmodel",
        }
        is_reward_model = config.__class__.__name__.lower().endswith("rmconfig") or any(
            name in reward_architectures for name in architecture_names
        )

        if is_reward_model:
            from transformers import AutoModel

            loader = AutoModel
        else:
            from transformers import AutoModelForSequenceClassification

            loader = AutoModelForSequenceClassification

        try:
            model = loader.from_pretrained(
                resolved_model,
                config=config,
                **model_kwargs,
            )
        except TypeError:
            if "dtype" in model_kwargs:
                legacy_kwargs = dict(model_kwargs)
                legacy_dtype = legacy_kwargs.pop("dtype")
                legacy_kwargs["torch_dtype"] = legacy_dtype
                model = loader.from_pretrained(
                    resolved_model,
                    config=config,
                    **legacy_kwargs,
                )
            else:
                raise
    model.eval()
    return model, tokenizer


def render_chat_template(
    tokenizer: PreTrainedTokenizerBase,
    system_prompt: str,
    question: str,
    steps: List[str],
    extra_token: str,
) -> str:
    assistant_response = extra_token.join(steps) + extra_token
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
        {"role": "assistant", "content": assistant_response},
    ]
    conversation = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    return cast(str, conversation)


def build_inputs(
    tokenizer: PreTrainedTokenizerBase,
    conversation: str,
    model,
    max_input_tokens: int,
) -> torch.Tensor:
    encoded = tokenizer(
        conversation,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    )
    input_ids = encoded["input_ids"]
    if not isinstance(input_ids, torch.Tensor):
        input_ids = torch.tensor(input_ids)
    # Place indices on the embedding device to avoid index_select mismatch
    # (embedding weights on CUDA while indices on CPU).
    try:
        emb_device = model.get_input_embeddings().weight.device
    except Exception:
        emb_device = next(model.parameters()).device
    return input_ids.to(emb_device)


def make_step_rewards(
    logits: torch.Tensor, token_masks: torch.Tensor
) -> List[List[float]]:
    probabilities = F.softmax(logits, dim=-1)
    probabilities = probabilities * token_masks.unsqueeze(-1)

    all_scores_res: List[List[float]] = []
    for sample in probabilities:
        valid_logits = sample[sample.sum(dim=-1) != 0]
        if valid_logits.numel() == 0:
            all_scores_res.append([])
            continue
        positive_probs = valid_logits.view(-1, 2)[:, 1]
        all_scores_res.append(positive_probs.cpu().tolist())
    return all_scores_res


def score_steps(
    model,
    tokenizer,
    conversation: str,
    extra_token: str,
    max_input_tokens: int,
) -> List[float]:
    # Build (possibly truncated) inputs; avoid GPU copy when using device_map
    # offload
    input_ids = build_inputs(
        tokenizer,
        conversation,
        model,
        max_input_tokens,
    )
    step_sep_id = tokenizer.encode(extra_token)[0]
    token_masks = input_ids == step_sep_id

    with torch.inference_mode():
        outputs = model(input_ids=input_ids, use_cache=False)

    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
    # Ensure mask is on the same device as logits to avoid device mismatch
    if token_masks.device != logits.device:
        token_masks = token_masks.to(logits.device)
    rewards = make_step_rewards(logits, token_masks)
    if not rewards or not rewards[0]:
        raise RuntimeError(
            "No rewards produced. Confirm steps include the separator token."
        )
    # Proactively free CUDA cache when possible
    try:
        del outputs, logits
        if input_ids.is_cuda:
            del input_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return rewards[0]


def display_scores(
    question: str,
    steps: List[str],
    scores: List[float],
) -> None:
    print("Question:\n" + question + "\n")
    print("Step Rewards:")
    for idx, (step, score) in enumerate(zip(steps, scores), start=1):
        print(f"[{idx:02d}] Score={score:.4f}\n{step}\n")
    print("Average score: {:.4f}".format(sum(scores) / len(scores)))


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    bootstrap_hf_environment()
    try:
        steps = _resolve_steps(args)
    except ValueError as err:
        raise SystemExit(str(err)) from err

    model, tokenizer = load_prm_model(args)
    conversation = render_chat_template(
        tokenizer=tokenizer,
        system_prompt=args.system_prompt,
        question=args.question,
        steps=steps,
        extra_token=args.extra_token,
    )

    if args.show_prompts:
        print("--- Rendered Conversation ---")
        print(conversation)
        print("--- End Conversation ---\n")

    scores = score_steps(
        model,
        tokenizer,
        conversation,
        args.extra_token,
        args.max_input_tokens,
    )
    display_scores(args.question, steps, scores)

    if args.json_output:
        payload = {
            "question": args.question,
            "steps": steps,
            "scores": scores,
            "average": sum(scores) / len(scores),
            "model": args.model_name,
        }
        args.json_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"Saved scores to {args.json_output}")


if __name__ == "__main__":  # pragma: no cover
    main()
