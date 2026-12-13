"""Time ten validation requests using Transformers or the running vLLM API."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter


class FirstTokenTimer:
    def __init__(self):
        self.is_prompt = True
        self.first = None

    def put(self, value):
        if self.is_prompt:
            self.is_prompt = False
        elif self.first is None:
            self.first = perf_counter()

    def end(self):
        pass


def transformers_reply(model, tokenizer, conversation):
    import torch

    timer = FirstTokenTimer()
    torch.cuda.synchronize()
    started = perf_counter()
    inputs = tokenizer.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to("cuda")
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=128, do_sample=False, num_beams=1,
            use_cache=True, streamer=timer, repetition_penalty=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    if timer.first is None:
        raise RuntimeError("Transformers did not generate a token.")
    generated = output[0, inputs["input_ids"].shape[1]:]
    return {
        "response_seconds": elapsed,
        "ttft_seconds": timer.first - started,
        "output_tokens": len(generated),
        "answer": tokenizer.decode(generated, skip_special_tokens=True),
    }


def vllm_reply(client, conversation):
    first, usage = None, None
    parts = []
    started = perf_counter()
    with client.chat.completions.create(
        model="support-chatbot", messages=conversation,
        temperature=0, max_tokens=128, stream=True,
        stream_options={"include_usage": True},
    ) as stream:
        for chunk in stream:
            content = chunk.choices[0].delta.content if chunk.choices else None
            if content:
                if first is None:
                    first = perf_counter()
                parts.append(content)
            if chunk.usage is not None:
                usage = chunk.usage
    elapsed = perf_counter() - started
    if first is None or usage is None:
        raise RuntimeError("vLLM must return content and completion-token usage.")
    return {
        "response_seconds": elapsed,
        "ttft_seconds": first - started,
        "output_tokens": usage.completion_tokens,
        "answer": "".join(parts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["transformers", "vllm"])
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive.")

    from datasets import load_from_disk
    from transformers import AutoTokenizer

    data = load_from_disk("data/prepared")["validation"]
    if args.samples > len(data):
        parser.error(f"Only {len(data)} validation examples are available.")
    messages = [row["messages"][:-1] for row in data.select(range(args.samples))]
    tokenizer = AutoTokenizer.from_pretrained("outputs/final-model")
    for conversation in messages:
        tokens = tokenizer.apply_chat_template(conversation, add_generation_prompt=True)
        if len(tokens) + 128 > 2048:
            parser.error("A prompt plus 128 output tokens exceeds the server's 2048-token limit.")

    client = None
    if args.backend == "transformers":
        import torch
        from transformers import AutoModelForCausalLM

        if not torch.cuda.is_available():
            parser.error("The Transformers benchmark requires a working CUDA GPU.")
        model = AutoModelForCausalLM.from_pretrained(
            "outputs/final-model", dtype=torch.float16,
        ).to("cuda").eval()
        reply = lambda conversation: transformers_reply(model, tokenizer, conversation)
    else:
        from openai import OpenAI

        client = OpenAI(
            base_url=os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
            api_key="local", timeout=120, max_retries=0,
        )
        reply = lambda conversation: vllm_reply(client, conversation)

    try:
        reply(messages[0])  # Warm-up is not included in the measurements.
        rows = [dict(sample=i, **reply(conversation)) for i, conversation in enumerate(messages)]
    finally:
        if client is not None:
            client.close()

    summary = {
        "backend": args.backend,
        "samples": len(rows),
        "concurrency": 1,
        "precision": "float16",
        "max_new_tokens": 128,
        "ttft_measurement": "first token" if args.backend == "transformers" else "first content chunk over HTTP",
        "mean_response_seconds": mean(row["response_seconds"] for row in rows),
        "mean_ttft_seconds": mean(row["ttft_seconds"] for row in rows),
        "output_tokens_per_second": sum(row["output_tokens"] for row in rows) / sum(row["response_seconds"] for row in rows),
    }
    output = Path("outputs/inference")
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{args.backend}-requests.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / f"{args.backend}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
