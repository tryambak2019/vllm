# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run image inference or score production PPL with vLLM and Transformers."""

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

from vllm import LLM, SamplingParams

MODEL = "CohereLabs/command-a-vision-07-2025"
REVISION = "e1016a8105950a626e7dd91b0a3030f7ae522411"
DATASET_REVISION = "2c88d835d509b1372066db42ab7799255dbe9da2"
RESULTS = Path(os.environ.get("VLLM_RUN_DIR", "/results"))
IGNORE = {255033, 255034, 255035}


def save(name, value):
    path = RESULTS / name
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def load_state(name, samples):
    path = RESULTS / name
    state = json.loads(path.read_text()) if path.exists() else []
    if any(
        row["index"] != index or not math.isfinite(row["nll"])
        for index, row in enumerate(state)
    ):
        raise RuntimeError(f"invalid resume state: {name}")
    return state


def inputs(processor, limit, include_answer=True):
    rows = load_dataset(
        "lmms-lab-encoder/llava-bench-in-the-wild",
        revision=DATASET_REVISION,
        split="train",
    )
    for row in rows.select(range(limit)):
        image = row["image"].convert("RGB")
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": row["question"]},
                ],
            },
        ]
        if include_answer:
            conversation.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": row["gpt_answer"]}],
                }
            )
        prompt = processor.apply_chat_template(
            conversation,
            add_generation_prompt=not include_answer,
            tokenize=False,
        )
        yield prompt, image


def make_vllm(normalized):
    return LLM(
        model=MODEL,
        revision=REVISION,
        tensor_parallel_size=int(os.environ.get("VLLM_TENSOR_PARALLEL_SIZE", "1")),
        max_model_len=int(os.environ["VLLM_MAX_MODEL_LEN"]),
        max_num_seqs=1,
        gpu_memory_utilization=0.9,
        dtype="float16",
        mm_device_do_normalize=normalized,
    )


def set_prompt_logprobs_mode(worker, mode):
    scorer = worker.model_runner.prompt_logprobs_worker
    previous = scorer.logprobs_mode
    scorer.logprobs_mode = mode
    return previous


def capture_prompt_row(logits, token_ids):
    from vllm.v1.worker.gpu.sample import logprob as scorer

    result = scorer._cohere_original_compute_token_logprobs(logits, token_ids)
    target = scorer._cohere_capture_token_id
    if target is None or token_ids[0, 0].item() != target:
        return result
    scorer._cohere_capture_token_id = None
    row = logits[0].float()
    finite = torch.isfinite(row)
    nan_count = torch.isnan(row).sum().item()
    positive_inf = torch.isposinf(row).sum().item()
    negative_inf = torch.isneginf(row).sum().item()
    finite_count = row.numel() - nan_count - positive_inf - negative_inf

    def number(value):
        return value if math.isfinite(value) else str(value)

    torch_score = row.log_softmax(dim=-1)[target].item()
    vllm_score = result[0, 0].item()
    diagnostic = {
        "token_id": target,
        "logits_dtype": str(logits.dtype),
        "logits_shape": list(logits.shape),
        "logits_stride": list(logits.stride()),
        "finite_count": finite_count,
        "nan_count": nan_count,
        "positive_inf_count": positive_inf,
        "negative_inf_count": negative_inf,
        "finite_min": number(torch.where(finite, row, float("inf")).min().item()),
        "finite_max": number(torch.where(finite, row, float("-inf")).max().item()),
        "target_logit": number(row[target].item()),
        "torch_fp32_logprob": number(torch_score),
        "vllm_logprob": number(vllm_score),
        "absolute_score_difference": (
            abs(torch_score - vllm_score)
            if math.isfinite(torch_score) and math.isfinite(vllm_score)
            else None
        ),
        "classification": (
            "nonfinite_logits"
            if nan_count or positive_inf
            else "nonfinite_kernel_score"
            if math.isfinite(torch_score) and not math.isfinite(vllm_score)
            else "finite_row_scores"
            if math.isfinite(torch_score) and math.isfinite(vllm_score)
            else "nonfinite_reference_score"
        ),
        "first_nonfinite_ids": torch.where(~finite)[0][:8].tolist(),
    }
    path = Path(scorer._cohere_capture_path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(diagnostic, indent=2, allow_nan=False))
    temporary.replace(path)
    return result


def set_prompt_row_capture(worker, path, token_id):
    from vllm.v1.worker.gpu.sample import logprob as scorer

    if path is None:
        scorer.compute_token_logprobs = scorer._cohere_original_compute_token_logprobs
        del scorer._cohere_original_compute_token_logprobs
        del scorer._cohere_capture_path
        del scorer._cohere_capture_token_id
    else:
        scorer._cohere_original_compute_token_logprobs = scorer.compute_token_logprobs
        scorer._cohere_capture_path = path
        scorer._cohere_capture_token_id = token_id
        scorer.compute_token_logprobs = capture_prompt_row


def infer_vllm(processor, normalized, model=None, load_seconds=None):
    name = f"inference-{normalized}.json"
    path = RESULTS / name
    if path.exists():
        return json.loads(path.read_text())
    prompt, image = next(inputs(processor, 1, include_answer=False))
    input_identity = {
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "image_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
    }
    if model is None:
        load_started = time.monotonic()
        model = make_vllm(normalized)
        load_seconds = time.monotonic() - load_started
    assert load_seconds is not None
    inference_started = time.monotonic()
    output = model.generate(
        {"prompt": prompt, "multi_modal_data": {"image": image}},
        SamplingParams(temperature=0, max_tokens=32),
        use_tqdm=False,
    )[0]
    generated = output.outputs[0]
    if not generated.token_ids:
        raise RuntimeError("image inference generated no tokens")
    result = {
        **input_identity,
        "mm_device_do_normalize": normalized,
        "load_seconds": load_seconds,
        "elapsed_seconds": load_seconds + time.monotonic() - inference_started,
        "prompt_tokens": len(output.prompt_token_ids),
        "generated_token_ids": generated.token_ids,
        "generated_text": generated.text,
    }
    save(name, result)
    print(json.dumps(result), flush=True)
    return result


def score_vllm(processor, samples, normalized, model=None):
    name = f"vllm-{normalized}.json"
    state = load_state(name, samples)
    if len(state) >= len(samples):
        return state
    owns_model = model is None
    if owns_model:
        model = make_vllm(normalized)
    params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0)
    for index, (prompt, image) in enumerate(samples):
        if index < len(state):
            continue
        capture = index == 0
        if capture:
            model.collective_rpc(
                set_prompt_row_capture,
                args=(str(RESULTS / f"logits-row-vllm-{normalized}.json"), 255000),
            )
        try:
            output = model.generate(
                {"prompt": prompt, "multi_modal_data": {"image": image}},
                params,
                use_tqdm=False,
            )[0]
        finally:
            if capture:
                model.collective_rpc(set_prompt_row_capture, args=(None, None))
        token_ids = output.prompt_token_ids
        logprobs = output.prompt_logprobs
        if logprobs is None or len(logprobs) != len(token_ids):
            raise RuntimeError(f"incomplete prompt logprobs at sample {index}")
        scores = []
        for position, (token_id, item) in enumerate(
            zip(token_ids[1:], logprobs[1:]), start=1
        ):
            if token_id == processor.image_token_id or token_id in IGNORE:
                continue
            if item is None or token_id not in item:
                raise RuntimeError(f"missing prompt logprob at sample {index}")
            logprob = item[token_id].logprob
            if not math.isfinite(logprob):
                if position == 1:
                    diagnostic = {
                        "token_ids": token_ids[:2],
                        "image_prompt_logprob": str(logprob),
                        "image_prompt_rank": getattr(item[token_id], "rank", None),
                        "full_row_capture": (
                            RESULTS / f"logits-row-vllm-{normalized}.json"
                        ).exists(),
                    }
                    try:
                        prefix = model.generate(
                            {"prompt_token_ids": token_ids[:2]},
                            params,
                            use_tqdm=False,
                        )[0]
                        prefix_item = prefix.prompt_logprobs[1]
                        prefix_score = prefix_item[token_id].logprob
                        diagnostic.update(
                            prefix_ids_match=prefix.prompt_token_ids == token_ids[:2],
                            prefix_logprob=(
                                prefix_score
                                if math.isfinite(prefix_score)
                                else str(prefix_score)
                            ),
                            prefix_rank=getattr(prefix_item[token_id], "rank", None),
                        )
                    except Exception as exc:
                        diagnostic["prefix_error_type"] = type(exc).__name__
                    try:
                        previous = model.collective_rpc(
                            set_prompt_logprobs_mode, args=("raw_logits",)
                        )
                        try:
                            raw = model.generate(
                                {
                                    "prompt": prompt,
                                    "multi_modal_data": {"image": image},
                                },
                                SamplingParams(
                                    temperature=0, max_tokens=1, prompt_logprobs=1
                                ),
                                use_tqdm=False,
                            )[0]
                            diagnostic["raw_ids_match"] = (
                                raw.prompt_token_ids == token_ids
                            )
                            diagnostic["raw_logits"] = {
                                str(key): value.logprob
                                if math.isfinite(value.logprob)
                                else str(value.logprob)
                                for key, value in raw.prompt_logprobs[1].items()
                            }
                        finally:
                            model.collective_rpc(
                                set_prompt_logprobs_mode, args=(previous[0],)
                            )
                    except Exception as exc:
                        diagnostic["raw_error_type"] = type(exc).__name__
                    try:
                        save(f"diagnostic-vllm-{normalized}.json", diagnostic)
                    except Exception as exc:
                        print(
                            f"prefix diagnostic save failed: {type(exc).__name__}",
                            file=sys.stderr,
                        )
                raise RuntimeError(
                    f"non-finite prompt logprob at sample {index}, "
                    f"position {position}, token {token_id}: {logprob}"
                )
            scores.append(logprob)
        state.append(
            {
                "index": index,
                "tokens": len(scores),
                "nll": -sum(scores),
                "prompt_tokens": len(token_ids),
            }
        )
        save(name, state)
        print(f"{name} {index + 1}/{len(samples)}", flush=True)
    if owns_model:
        del model
        torch.accelerator.empty_cache()
    return state


def infer_and_score_smoke(processor, normalized):
    samples = list(inputs(processor, 1))
    inference_exists = (RESULTS / f"inference-{normalized}.json").exists()
    scores_exist = len(load_state(f"vllm-{normalized}.json", samples)) >= 1
    if inference_exists and scores_exist:
        return
    load_started = time.monotonic()
    model = make_vllm(normalized)
    load_seconds = time.monotonic() - load_started
    infer_vllm(processor, normalized, model, load_seconds)
    score_vllm(processor, samples, normalized, model)
    del model
    torch.accelerator.empty_cache()


def score_hf(processor, config, samples):
    name = "transformers.json"
    state = load_state(name, samples)
    if len(state) >= len(samples):
        return state
    config.image_token_id = processor.image_token_id
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL,
        revision=REVISION,
        config=config,
        dtype=torch.float16,
        local_files_only=True,
        low_cpu_mem_usage=True,
        use_kernels=False,
        device_map=(
            "auto"
            if int(os.environ.get("VLLM_TENSOR_PARALLEL_SIZE", "1")) > 1
            else "cuda"
        ),
    ).eval()
    if any(
        str(device) in ("cpu", "disk")
        for device in getattr(model, "hf_device_map", {}).values()
    ):
        raise RuntimeError("Transformers checkpoint was offloaded from GPUs")
    for index, (prompt, image) in enumerate(samples):
        if index < len(state):
            continue
        batch = processor(
            text=[prompt], images=[image], padding=True, return_tensors="pt"
        ).to(next(model.parameters()).device)
        ids = batch["input_ids"]
        device = ids.device
        labels = ids.masked_fill(
            torch.isin(
                ids, torch.tensor([processor.image_token_id, *IGNORE], device=device)
            ),
            -100,
        )
        with torch.inference_mode():
            loss = model(**batch, labels=labels).loss
        count = int((labels[:, 1:] != -100).sum())
        state.append(
            {
                "index": index,
                "tokens": count,
                "nll": float(loss.float() * count),
                "prompt_tokens": ids.shape[1],
            }
        )
        save(name, state)
        print(f"{name} {index + 1}/{len(samples)}", flush=True)
    return state


def ppl(values):
    return float(
        torch.exp(
            torch.tensor(
                sum(x["nll"] for x in values) / sum(x["tokens"] for x in values)
            )
        )
    )


def checked_scores(samples, mode):
    states = [
        load_state(name, samples)
        for name in ("vllm-True.json", "vllm-False.json", "transformers.json")
    ]
    if any(
        len(rows) < len(samples) or (mode == "ppl-full" and len(rows) != len(samples))
        for rows in states
    ):
        raise RuntimeError("incomplete PPL scores")
    on, off, reference = (rows[: len(samples)] for rows in states)
    if any(
        on[i]["tokens"] <= 0
        or len({on[i]["tokens"], off[i]["tokens"], reference[i]["tokens"]}) != 1
        for i in range(len(samples))
    ):
        raise RuntimeError("PPL scored token counts differ")
    return on, off, reference


def main(mode, phase):
    assert mode in ("inference", "inference-smoke", "ppl-smoke", "ppl-full")
    processor = AutoProcessor.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True
    )
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    processor.patch_size = config.vision_config.image_size // (
        config.vision_config.patch_size * config.downsample_factor
    )
    if mode == "inference-smoke" and phase in ("combined-off", "combined-on"):
        infer_and_score_smoke(processor, phase == "combined-on")
        return
    if mode in ("inference", "inference-smoke") and phase == "inference-summary":
        on = json.loads((RESULTS / "inference-True.json").read_text())
        off = json.loads((RESULTS / "inference-False.json").read_text())
        for key in ("prompt_sha256", "image_sha256"):
            if on[key] != off[key]:
                raise RuntimeError(f"inference inputs differ: {key}")
        save("inference-result.json", {"on": on, "off": off})
        return
    if mode == "inference":
        if phase == "inference-on":
            infer_vllm(processor, True)
            return
        if phase == "inference-off":
            infer_vllm(processor, False)
            return
        raise ValueError(f"unexpected inference phase: {phase}")
    samples = list(inputs(processor, 60 if mode == "ppl-full" else 1))
    if phase == "vllm-on":
        score_vllm(processor, samples, True)
        return
    if phase == "vllm-off":
        score_vllm(processor, samples, False)
        return
    if phase == "transformers":
        score_hf(processor, config, samples)
        return
    assert phase == "summary"
    on, off, reference = checked_scores(samples, mode)
    result = {
        "mode": mode,
        "samples": len(samples),
        "normalized_ppl": ppl(on),
        "original_ppl": ppl(off),
        "reference_ppl": ppl(reference),
    }
    result["normalized_difference"] = (
        result["normalized_ppl"] / result["reference_ppl"] - 1
    )
    result["original_difference"] = result["original_ppl"] / result["reference_ppl"] - 1
    save(f"{mode}-ppl.json", result)
    print(json.dumps(result), flush=True)
    assert abs(result["normalized_difference"]) < 0.01
    assert abs(result["original_difference"]) < 0.01


if __name__ == "__main__":
    main(*sys.argv[1:])
