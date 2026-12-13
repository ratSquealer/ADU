"""Minimal multiple-choice evaluation."""
from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data_utils import format_mcq, read_jsonl, write_json
from .lowrank import attach_lora, load_lora_state_dict


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--eval-jsonl", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(args.device)
    if args.adapter:
        checkpoint = torch.load(args.adapter, map_location="cpu", weights_only=False)
        attach_lora(model, checkpoint["layers"], checkpoint["modules"], checkpoint["rank"], checkpoint["lora_alpha"], checkpoint.get("dropout", 0.0))
        load_lora_state_dict(model, checkpoint["adapter_state"])
    model.eval()

    examples = read_jsonl(args.eval_jsonl)
    option_ids = [tokenizer.encode(" " + x, add_special_tokens=False)[-1] for x in ["A", "B", "C", "D"]]
    correct = 0
    rows = []
    for example in examples:
        prompt = format_mcq(example)
        encoded = tokenizer([prompt], padding=True, truncation=True, max_length=args.max_length, return_tensors="pt").to(args.device)
        logits = model(**encoded).logits[0, -1, option_ids].float()
        pred = int(torch.argmax(logits).item())
        ans = int(example["answer"])
        correct += int(pred == ans)
        rows.append({"prediction": pred, "answer": ans, "correct": int(pred == ans)})
    write_json(args.output, {"accuracy": correct / max(1, len(examples)), "n": len(examples), "predictions": rows})


if __name__ == "__main__":
    main()
