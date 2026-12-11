"""Merge the selected adapter into an FP16 model, using CPU memory."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="outputs/qwen-lora/adapter",
                        help="Adapter directory, or 'baseline' to export the base model.")
    parser.add_argument("--output", default="outputs/final-model")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"{output} already exists and is not an empty directory.")
    if args.adapter != "baseline" and not Path(args.adapter, "adapter_config.json").is_file():
        parser.error(f"No adapter_config.json in {args.adapter}.")

    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    if args.adapter != "baseline":
        model_id = PeftConfig.from_pretrained(args.adapter).base_model_name_or_path
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16)
    tokenizer_source = model_id
    if args.adapter != "baseline":
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        tokenizer_source = args.adapter
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    print(f"Saved FP16 model to {output}. Recheck answer quality before deployment.")


if __name__ == "__main__":
    main()
