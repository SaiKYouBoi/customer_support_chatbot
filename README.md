# Customer Support Chatbot

A customer-support fine-tuning project using Qwen2.5-1.5B-Instruct, LoRA,
QLoRA, a local vLLM API, and a Streamlit chat interface.

The assistant generates replies; it has no access to accounts or order systems.
Generated datasets, model weights, checkpoints, and local environments are
excluded from version control.

## Workflow

Run the notebooks in this order, from the project root or `notebooks/`:

1. [Data exploration and preparation](notebooks/eda.ipynb): load Bitext data,
   clean requests, prepare chat messages, and save request-disjoint splits.
2. [Baseline model](notebooks/preparation.ipynb): load Qwen and inspect replies
   on validation examples.
3. [LoRA training](notebooks/lora_fine_tuning.ipynb): configure adapters, train,
   inspect losses, and save the selected adapter.
4. [QLoRA and evaluation](notebooks/qlora_evaluation.ipynb): train a quantized
   model, compare test answers, calculate metrics, and prepare human review.

Each notebook contains its dependency installation cell. Training and the final
comparison require a CUDA GPU. Model and metric downloads require network
access. Restart kernels where the notebooks indicate to release GPU memory.
The original notebook kernel is named `chatbotllm`; select your own Python
kernel if that environment is unavailable.

The imported LoRA notebook resumes `outputs/qwen-lora/checkpoint-16140`.
For a fresh training run, replace its `trainer.train(resume_from_checkpoint=...)`
call with `trainer.train()`. Existing references to project briefs and step
guides refer to documents that were not included with the source project;
use the notebook sequence above for the available workflow.

## Local inference

Run commands from the repository root. Use a Python environment compatible
with your CUDA installation and the inference dependencies:

```bash
python -m pip install -r requirements-inference.txt
python export_model.py --adapter outputs/qwen-lora/adapter
bash serve.sh
```

The exporter merges an adapter into FP16 weights in `outputs/final-model`.
Use `--adapter baseline` to export the original model, or `--adapter
outputs/qwen-qlora/adapter` to merge the QLoRA adapter. Use an empty output
location: the exporter refuses to overwrite existing files. CPU RAM is needed
for export. Evaluate exported answers before selecting a deployment model.

In another terminal, start the interface:

```bash
streamlit run app.py
```

The default API is `http://127.0.0.1:8000/v1`, with served model name
`support-chatbot`. Set `VLLM_BASE_URL` for a different endpoint. The server
uses a 2048-token context and the app generates up to 128 tokens per reply;
start a new chat when the conversation becomes too long.

For the UI alone, install `requirements.txt`. The inference requirements also
include vLLM, datasets, and PEFT. Dependencies are unpinned in the imported
project; record resolved versions when reproducing experiments.

## Benchmarking

Prepare `data/prepared` and export `outputs/final-model` first. The Transformers
backend needs CUDA; the vLLM backend needs the running local API.

```bash
python benchmark.py transformers --samples 10
python benchmark.py vllm --samples 10
```

Each backend warms up once and then measures the selected validation requests
at concurrency one. Request CSVs and JSON summaries are saved under
`outputs/inference/`. Reports include response latency, time to first token
(or first content chunk over HTTP), and aggregate output-token throughput.
Use the same exported model and machine when comparing the backends.

## Containerized interface

The Docker image contains the Streamlit interface. Run vLLM separately. On
Linux, host networking connects the container to the local API and exposes
its loopback-bound Streamlit listener:

```bash
docker build -t support-chatbot-ui .
docker run --rm --network host support-chatbot-ui
```

Open `http://127.0.0.1:8501`. This container command uses Linux host networking;
it is not a portable port-publishing configuration for other hosts.

## Repository contents

- `app.py`: streaming chat, session history, reset, and API error handling.
- `export_model.py`: FP16 baseline export or adapter merge.
- `serve.sh`: local vLLM server configuration.
- `benchmark.py`: Transformers and vLLM latency measurements.
- `notebooks/`: preparation, training, and evaluation source notebooks.
- `Dockerfile` and `.dockerignore`: a small interface-only build context.

Notebook execution outputs have been cleared for a clean source history.
Training artifacts and evaluation scores must be generated locally; their
presence or quality is not implied by this repository.
