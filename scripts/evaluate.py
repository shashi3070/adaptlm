from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from adaptlm.data.ingestion import load_examples
from adaptlm.utils.common import RunPaths, load_yaml
from adaptlm.utils.config import ExperimentConfig
from adaptlm.validation.domain_evaluator import evaluate_predictions
from adaptlm.validation.error_analyzer import ErrorAnalyzer
from adaptlm.validation.real_world import evaluate_real_world


def make_predictor(model_name: str, max_new_tokens: int = 32, base_model_name: str = ""):
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    adapter_config = Path(model_name) / "adapter_config.json"
    if adapter_config.exists():
        config = json.loads(adapter_config.read_text(encoding="utf-8"))
        base = config.get("base_model_name_or_path") or base_model_name
        if not base:
            raise ValueError(f"Adapter checkpoint {model_name} does not declare a base model")
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, model_name)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    def predict(examples):
        out = {}
        for ex in examples:
            ids = tok(ex.input, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            text = tok.decode(
                gen[0][ids["input_ids"].shape[-1] :], skip_special_tokens=True
            ).strip()
            out[ex.example_id] = text
        return out

    return predict


def main() -> None:
    p = argparse.ArgumentParser(description="AdaptLM final evaluation")
    p.add_argument("--config", required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--test-file", required=True)
    p.add_argument("--general-file", default="")
    p.add_argument("--real-file", default="")
    p.add_argument("--output-dir", default="")
    p.add_argument("--max-new-tokens", type=int, default=32)
    args = p.parse_args()
    cfg = ExperimentConfig.from_dict(load_yaml(args.config))
    cfg.output_dir = args.output_dir or cfg.output_dir
    paths = RunPaths.from_output_dir(cfg.output_dir)
    predictor = make_predictor(args.model_name, args.max_new_tokens, cfg.model_name)
    test_examples = load_examples(args.test_file, domain=cfg.domain)
    result = evaluate_predictions(predictor(test_examples), test_examples, semantic=True)
    report: dict[str, object] = {
        "domain": result.metrics,
        "per_category": result.per_category,
        "errors": result.errors[:500],
    }
    report["error_analysis"] = ErrorAnalyzer().analyze(result)
    if args.general_file:
        general = load_examples(args.general_file)
        report["general"] = evaluate_predictions(predictor(general), general).metrics
    if args.real_file:
        real = load_examples(args.real_file, domain=cfg.domain)
        rw = evaluate_real_world(predictor(real), real, semantic=True)
        report["real_world"] = {
            "overall": rw.overall.metrics,
            "unseen_abbreviation": rw.unseen_abbreviation.metrics
            if rw.unseen_abbreviation
            else None,
            "unseen_combination": rw.unseen_combination.metrics if rw.unseen_combination else None,
            "ood": rw.ood.metrics if rw.ood else None,
            "real_schema": rw.real_schema.metrics if rw.real_schema else None,
        }
    p_out = paths.reports / "final_evaluation.json"
    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["domain"], indent=2))


if __name__ == "__main__":
    main()
