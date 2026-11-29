# Kubeflow Curriculum Image Generator for Primary Kids

An automated pipeline on Kubeflow that trains an AI model to generate safe, colorful, and lesson-accurate pictures for primary school children (Grades 1–5).

## What it does

Takes a ready-made Vision-Language & Image Generation setup (e.g. **Qwen2.5-VL** + **Stable Diffusion 3.5 Medium** with LoRA), teaches it primary school topics (Science, Math, Nature, and Moral Stories), checks that the pictures match the lesson and are 100% kid-safe, and deploys it as an API. One pipeline run does everything.

## How it works

```mermaid
flowchart LR
    A[1. Data prep] --> B[2. Fine-tune<br/>Trainer + LoRA]
    B --> C[3. Evaluate &<br/>Safety check]
    C --> D{4. Accurate &<br/>kid-safe?}
    D -- yes --> E[5. Register]
    D -- no --> F[Stop]
    E --> G[6. Deploy<br/>KServe]
```

| Step | What happens |
| :--- | :--- |
| **Data prep** | Clean textbook captions and illustrations, resize images, and split into train and test sets |
| **Fine-tune** | Kubeflow Trainer runs LoRA training on GPUs to teach the model kid-friendly educational styles |
| **Evaluate** | Check if the generated images match the lesson topic and pass child-safety filters |
| **Quality gate** | Continue only if the new model creates clearer, more accurate school images than the base model |
| **Register** | Save the approved model version and its test scores |
| **Deploy** | KServe hosts the model as an auto-scaling API for school apps and teachers |

## Tech stack

Kubeflow Pipelines (KFP v2), Kubeflow Trainer, Hugging Face PEFT (LoRA) & Diffusers, Transformers (`Qwen2.5-VL`), Model Registry or MLflow, KServe, MinIO/S3, Prometheus + Grafana.

Tested with: `TODO: pin versions of Kubeflow, Trainer, KFP, KServe, Diffusers`

## Repo layout

```text
pipelines/    KFP pipeline definition
components/   Pipeline steps (prep, train, evaluate, safety check, deploy)
training/     VLM + LoRA image fine-tuning scripts
evaluation/   Curriculum accuracy & kid-safety test scripts
serving/      KServe YAML and API inference wrapper
infra/        Kubernetes and GPU cluster setup
docs/         Architecture diagrams and sample generated images
```

## Requirements

* Kubernetes cluster with Kubeflow and KServe installed
* At least one NVIDIA GPU node (16GB+ VRAM recommended)
* Object storage (MinIO or S3) to store dataset images and model weights
* Python 3.10+ and `kubectl`

## Quick start

Adjust these commands to match your cluster and repository details:

```bash
git clone [https://github.com/Nesar976/kubeflow_llm_finetune_serving.git](https://github.com/Nesar976/kubeflow_llm_finetune_serving.git)
cd kubeflow_llm_finetune_serving
pip install -r requirements.txt
python pipelines/curriculum_vlm_pipeline.py   # compiles the KFP pipeline YAML
# Upload the generated YAML and run it in the Kubeflow Pipelines UI
kubectl get inferenceservice curriculum-image-gen
```

> **Tip:** Run once with a tiny dataset (e.g. 50 plant and animal diagrams) to verify every pipeline step before training on the full curriculum.

## Use the API

Send a grade level and lesson topic to generate an educational illustration:

```bash
curl -X POST http://<your-endpoint>/v1/models/curriculum-image-gen:predict \
  -H "Content-Type: application/json" \
  -d '{
    "grade": "Grade 2",
    "subject": "Science",
    "prompt": "A simple labeled diagram of the water cycle with sun, clouds, rain, and river in a friendly storybook style"
  }'
```

The exact URL depends on your KServe ingress setup (`TODO`).

## Results

Fill with your own test measurements:

| Measure | Result |
| :--- | :--- |
| Curriculum accuracy score (base vs fine-tuned) | `X% to Y%` |
| Kid-safety filter pass rate | `TODO %` |
| Training time (1 GPU vs 2 GPUs) | `TODO` |
| Image generation speed (latency per image) | `M seconds` |

Hardware: `TODO (e.g. 1x NVIDIA A100 / L4)`

## Limitations

* Trained specifically for primary school subjects (Grades 1–5), so complex high-school diagrams may lack detail.
* Spelling inside generated images (like small text labels) can still make mistakes and should be reviewed by a teacher.
* Always keep the NSFW/safety filter enabled in serving before showing images to children.

## License

Apache 2.0. See [LICENSE](LICENSE).
