# Kubeflow LLM Fine-tuning & Serving Platform

An automated pipeline on Kubeflow that fine-tunes a small open-source LLM on one topic, tests it, and serves it as an auto-scaling API.

> Template: replace every `TODO` and the `X / Y / N / M` placeholders with your own measured values.

## What it does

Takes a ready-made model (TODO: e.g. Qwen2.5-1.5B-Instruct), teaches it one topic (TODO: e.g. Kubeflow docs Q&A) with LoRA, checks it is better than the original, and deploys it as an OpenAI-style API. One pipeline run does everything.

## How it works

```mermaid
flowchart LR
    A[1. Data prep] --> B[2. Fine-tune<br/>Trainer + LoRA]
    B --> C[3. Evaluate]
    C --> D{4. Better<br/>than base?}
    D -- yes --> E[5. Register]
    E --> F[6. Deploy<br/>KServe + vLLM]
    D -- no --> G[Stop]
```

| Step | What happens |
|---|---|
| Data prep | Clean data, split into train and test |
| Fine-tune | Kubeflow Trainer runs LoRA training on GPUs |
| Evaluate | Compare base vs fine-tuned on a benchmark and your own test set |
| Quality gate | Continue only if the new model is clearly better |
| Register | Save the version with its scores |
| Deploy | KServe + vLLM serve it, scaling with traffic |

## Tech stack

Kubeflow Pipelines (KFP v2), Kubeflow Trainer, Hugging Face PEFT (LoRA), Model Registry or MLflow, KServe + vLLM, MinIO/S3, Prometheus + Grafana.

Tested with: `TODO: pin versions of Kubeflow, Trainer, KFP, KServe, vLLM`

## Repo layout

```
pipelines/    KFP pipeline
components/   pipeline steps
training/     LoRA training script
evaluation/   benchmark + custom test set
serving/      KServe YAML, load tests
infra/        cluster setup
docs/         diagrams and results
```

## Requirements

- Kubernetes cluster with Kubeflow and KServe installed
- At least one NVIDIA GPU node (no GPU? test with a tiny model on CPU first)
- Object storage (MinIO or S3)
- Python 3.10+ and `kubectl`

## Quick start

Adjust these to your cluster and versions.

```bash
git clone https://github.com/<your-username>/kubeflow-llm-finetune-serving.git
cd kubeflow-llm-finetune-serving
pip install -r requirements.txt            # TODO
python pipelines/llm_pipeline.py           # compiles the pipeline (TODO)
# upload and run it in the Kubeflow Pipelines UI
kubectl get inferenceservice kubeflow-assistant
```

Tip: run once with a tiny model and a few examples to check every step, then scale up.

## Use the API

```bash
curl http://<your-endpoint>/openai/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "kubeflow-assistant",
       "messages": [{"role": "user", "content": "How do I pass artifacts in KFP v2?"}]}'
```

The exact URL depends on your KServe setup (TODO).

## Results

Fill with your own measurements only.

| Measure | Result |
|---|---|
| Custom-test accuracy, base vs fine-tuned | X% to Y% |
| Training time, 1 GPU vs 2 GPUs | TODO |
| Throughput | N requests/sec |
| p95 latency | M ms |

Hardware: TODO

## Limitations

- Small model (TODO size) on limited GPUs (TODO), so results apply to a narrow topic.
- Make sure no test question appears in the training data.
- Kubeflow, KServe and vLLM change quickly; this was tested only with the versions listed above.

## License

Apache 2.0. See [LICENSE](LICENSE).
