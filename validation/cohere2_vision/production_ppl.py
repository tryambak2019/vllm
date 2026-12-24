# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Score the same production image inputs with vLLM and Transformers."""

import json
import os
import sys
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
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def load_state(name, samples):
    path = RESULTS / name
    state = json.loads(path.read_text()) if path.exists() else []
    if any(row["index"] != index for index, row in enumerate(state)):
        raise RuntimeError(f"invalid resume state: {name}")
    return state


def inputs(processor, limit):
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
            {
                "role": "assistant",
                "content": [{"type": "text", "text": row["gpt_answer"]}],
            },
        ]
        prompt = processor.apply_chat_template(
            conversation, add_generation_prompt=False, tokenize=False
        )
        yield prompt, image


def score_vllm(processor, samples, normalized):
    name = f"vllm-{normalized}.json"
    state = load_state(name, samples)
    if len(state) >= len(samples):
        return state
    model = LLM(
        model=MODEL,
        revision=REVISION,
        tensor_parallel_size=1,
        max_model_len=int(os.environ["VLLM_MAX_MODEL_LEN"]),
        max_num_seqs=1,
        gpu_memory_utilization=0.9,
        dtype="float16",
        mm_device_do_normalize=normalized,
    )
    params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0)
    for index, (prompt, image) in enumerate(samples):
        if index < len(state):
            continue
        output = model.generate(
            {"prompt": prompt, "multi_modal_data": {"image": image}},
            params,
            use_tqdm=False,
        )[0]
        token_ids = output.prompt_token_ids
        logprobs = output.prompt_logprobs
        assert logprobs and len(logprobs) == len(token_ids)
        scores = [
            item[token_id].logprob
            for token_id, item in zip(token_ids[1:], logprobs[1:])
            if item and token_id != processor.image_token_id and token_id not in IGNORE
        ]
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
    del model
    torch.accelerator.empty_cache()
    return state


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
        device_map="cuda",
    ).eval()
    for index, (prompt, image) in enumerate(samples):
        if index < len(state):
            continue
        batch = processor(
            text=[prompt], images=[image], padding=True, return_tensors="pt"
        ).to("cuda")
        ids = batch["input_ids"]
        labels = ids.masked_fill(
            torch.isin(
                ids, torch.tensor([processor.image_token_id, *IGNORE], device="cuda")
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


def main(mode, phase):
    assert mode in ("smoke", "full")
    processor = AutoProcessor.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True
    )
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    processor.patch_size = config.vision_config.image_size // (
        config.vision_config.patch_size * config.downsample_factor
    )
    samples = list(inputs(processor, 1 if mode == "smoke" else 60))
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
    on = json.loads((RESULTS / "vllm-True.json").read_text())[: len(samples)]
    off = json.loads((RESULTS / "vllm-False.json").read_text())[: len(samples)]
    reference = json.loads((RESULTS / "transformers.json").read_text())[: len(samples)]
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
