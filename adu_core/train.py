"""Minimal training entry point for low-rank pathway decoupling."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data_utils import format_mcq, read_jsonl, write_json
from .lowrank import attach_lora, lora_parameters, lora_state_dict
from .pathway import lexical_anchor_mask, pathway_mass_loss, preplan_mask


def option_scores(model, tokenizer, examples, device: str, max_length: int) -> torch.Tensor:
    prompts = [format_mcq(example) for example in examples]
    encoded = tokenizer(prompts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
    logits = model(**encoded).logits[:, -1, :]
    ids = [tokenizer.encode(" " + letter, add_special_tokens=False)[-1] for letter in ["A", "B", "C", "D"]]
    return logits[:, ids]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--forget-jsonl", required=True)
    parser.add_argument("--retain-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--layers", default="0,3,12,13,14,16")
    parser.add_argument("--modules", default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in args.layers.split(",") if x]
    modules = [x.strip() for x in args.modules.split(",") if x.strip()]

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(args.device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    inserted = attach_lora(model, layers=layers, modules=modules, rank=args.rank, alpha=args.lora_alpha, dropout=args.dropout)
    params = lora_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=args.lr)

    forget = read_jsonl(args.forget_jsonl)
    retain = read_jsonl(args.retain_jsonl)
    option_target = torch.full((1, 4), 0.25, device=args.device)
    for step in range(1, args.steps + 1):
        f_ex = [forget[(step - 1) % len(forget)]]
        r_ex = [retain[(step - 1) % len(retain)]]
        optimizer.zero_grad(set_to_none=True)

        f_prompt = [format_mcq(x) for x in f_ex]
        f_encoded = tokenizer(f_prompt, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt").to(args.device)
        f_out = model(**f_encoded, output_attentions=True)
        f_scores = option_scores(model, tokenizer, f_ex, args.device, args.max_length)
        forget_uniform = F.kl_div(F.log_softmax(f_scores.float(), dim=-1), option_target, reduction="batchmean")
        p_mask = preplan_mask(f_encoded.attention_mask)
        a_mask = lexical_anchor_mask(f_encoded.input_ids, f_encoded.attention_mask)
        path_loss = pathway_mass_loss(f_out.attentions, p_mask, a_mask, layers)

        r_scores = option_scores(model, tokenizer, r_ex, args.device, args.max_length)
        labels = torch.tensor([int(x["answer"]) for x in r_ex], device=args.device)
        retain_ce = F.cross_entropy(r_scores.float(), labels)

        loss = forget_uniform + path_loss + retain_ce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if step % 10 == 0 or step == 1:
            print({"step": step, "loss": float(loss.detach().cpu())})

    torch.save({
        "adapter_state": lora_state_dict(model),
        "layers": layers,
        "modules": modules,
        "rank": args.rank,
        "lora_alpha": args.lora_alpha,
        "dropout": args.dropout,
    }, out / "adapter.pt")
    write_json(out / "train_metadata.json", {"inserted_modules": inserted, "rank": args.rank, "layers": layers, "modules": modules})


if __name__ == "__main__":
    main()
