Kubeflow LLM Fine-tuning & Serving Platform

An automated, end-to-end LLMOps pipeline on Kubeflow. It fine-tunes a small open-source LLM on one domain with LoRA, evaluates it against the base model, registers it, and serves it as an auto-scaling, OpenAI-compatible API with KServe and vLLM.

Status: template README. Replace every TODO and every X / Y / N / M placeholder with your real values and your own measured results before publishing. Do not publish numbers you did not measure.

Table of contents
What this project does
Why it exists
Architecture
Tech stack
Repository layout
Prerequisites
Quick start
How the pipeline works
Evaluation and quality gate
Serving and autoscaling
Calling the API
Results
Limitations and honest notes
Roadmap
Contributing
License
What this project does

In simple words: take a ready-made AI model, teach it to be an expert in one topic (TODO: for example, Kubeflow documentation Q&A), test it, and put it online as an API. The whole process is automated, so one pipeline run does everything.

Real life	This project
A general doctor	Base model (TODO: e.g. Qwen2.5-1.5B-Instruct)
A specialist course	Fine-tuning with LoRA
A licence exam	Evaluation + quality gate
The medical register	Model Registry
A clinic open to patients	KServe + vLLM API
Why it exists

General LLMs do not know a company's private data, can be wrong on narrow topics, and are expensive to call through paid APIs. Fine-tuning a small model and hosting it yourself addresses all three. Doing it by hand is not repeatable, so this project automates the full lifecycle with Kubeflow.

Architecture
yes
no
adapter
model files
Raw data
1. Data prepKFP component
2. Fine-tuneKubeflow Trainer + PEFTLoRA
3. Evaluatebenchmark + custom testset
4. Quality gatebetter than base?
5. RegisterModel Registry / MLflow
6. DeployKServe + vLLM
OpenAI-style API
Stop: not deployed
Object storage

Layers, top to bottom:

Layer	Components
Users and apps	curl / Python client, optional chat UI (Gradio)
Serving	KServe InferenceService, vLLM engine on GPU, autoscaler
Model store	Model Registry (or MLflow), object storage (MinIO / S3), Hugging Face Hub for the base model
Automation	Kubeflow Pipelines (KFP v2)
Training	Kubeflow Trainer (TrainJob), GPU workers, Hugging Face PEFT
Infrastructure	Kubernetes, NVIDIA GPU nodes, Prometheus + Grafana

Full diagrams are in docs/ (TODO: add Kubeflow_LLM_Project_Guide.pdf and the slide deck).

Tech stack
Area	Tool
Orchestration	Kubeflow Pipelines (KFP v2)
Distributed training	Kubeflow Trainer (TrainJob)
Fine-tuning	Hugging Face Transformers + PEFT (LoRA / QLoRA)
Evaluation	lm-evaluation-harness + custom test set (TODO: confirm)
Registry	Kubeflow Model Registry or MLflow (TODO: choose one)
Serving	KServe + vLLM runtime
Storage	MinIO / S3
Monitoring	Prometheus + Grafana
Load testing	k6 or Locust (TODO: choose one)

Kubeflow Trainer, KFP and KServe change quickly between versions. Pin the versions you test with and note them here: TODO: Kubeflow x.y, Trainer x.y, KServe x.y, vLLM x.y, KFP x.y.

Repository layout
kubeflow-llm-finetune-serving/
|-- pipelines/     # KFP pipeline definition + compiled YAML
|-- components/    # prepare_data, launch_trainjob, evaluate, register, deploy
|-- training/      # PEFT / LoRA training script, requirements
|-- evaluation/    # benchmark config + custom test set
|-- serving/       # InferenceService YAML, load-test scripts
|-- infra/         # cluster setup, Helm / Terraform
|-- docs/          # architecture diagrams, results, screenshots
`-- README.md
Prerequisites
A Kubernetes cluster with Kubeflow installed (TODO: kind / minikube for a CPU-only dry run, or a cloud cluster for GPU runs)
At least one NVIDIA GPU node for real training and serving, with the NVIDIA device plugin installed
KServe installed and working
Object storage (MinIO or S3) reachable from the cluster
Python 3.10+ and kubectl on your machine
A Hugging Face account/token if your base model is gated (TODO)

No GPU? Build and test the pipeline with a tiny model on CPU, then do one real run on a rented GPU for your final numbers.

Quick start

The commands below are a starting outline. Adjust them to your cluster and the versions you pinned.

bash
# 1. Clone
git clone https://github.com/<your-username>/kubeflow-llm-finetune-serving.git
cd kubeflow-llm-finetune-serving

# 2. Install local dependencies (TODO: add requirements file)
pip install -r requirements.txt

# 3. Compile the pipeline
python pipelines/llm_pipeline.py        # writes llm_pipeline.yaml (TODO)

# 4. Upload and run it in Kubeflow Pipelines
#    Use the KFP UI or the KFP SDK client (TODO: add your endpoint and auth steps)

# 5. When the run passes the quality gate, check the service
kubectl get inferenceservice kubeflow-assistant

Recommended order the first time: run the whole pipeline with a tiny model and a few examples, confirm every step works, then scale up.

How the pipeline works
#	Step	What happens	Output
1	Data prep	Download, clean and format data as chat examples; split train/test	train/test files
2	Fine-tune	Submit a TrainJob; Kubeflow Trainer runs LoRA training on one or more GPUs	LoRA adapter
3	Evaluate	Score base vs fine-tuned model on a benchmark and a custom test set	scores (JSON)
4	Quality gate	Continue only if the new model passes the rule	pass / fail
5	Register	Save a version with metrics and file location	model version
6	Deploy	Create or update the InferenceService	live endpoint
Data
One narrow topic (TODO: describe your dataset and where it came from)
Training set: about 1,000 to 3,000 examples (TODO: your actual count)
Custom test set: 100 to 200 questions never used in training (TODO: your actual count)
Training row format:
json
{"messages": [
  {"role": "user", "content": "How do I pass an artifact between KFP v2 components?"},
  {"role": "assistant", "content": "Declare an Output[Dataset] in the first component and an Input[Dataset] in the next one."}
]}

(Illustrative example only.)

Training (LoRA on Kubeflow Trainer)

LoRA keeps the base model frozen and trains two small matrices (A and B) next to it, so only a tiny share of parameters is trained and the output is a small adapter file.

python
from peft import LoraConfig, get_peft_model

config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                    target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
model = get_peft_model(base_model, config)

Training runs as a Kubeflow Trainer TrainJob. The pipeline submits it and waits for it to finish. Because LoRA on a 1B-3B model fits on one GPU, "distributed" is shown by running with 1 and 2 workers and comparing time (see Results).

Evaluation and quality gate
Test	Question it answers
Standard benchmark	Did the model get worse in general?
Custom test set	Did it improve on my topic?
Gate rule	Is it safe to ship?

Example gate rule (TODO: set yours before training and do not change it to fit results):

Custom-test score improves by at least 5 points AND general benchmark drops by less than 2 points.

If the gate fails, the pipeline stops and nothing is registered or deployed.

Serving and autoscaling

KServe runs the model as a web service and vLLM generates the answers on the GPU, batching requests for higher throughput. The autoscaler adds pods when traffic grows and removes them when it drops. Each new pod loads the model files from object storage on start.

Example InferenceService (sketch, adjust to your KServe version):

yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: kubeflow-assistant
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 3
    model:
      modelFormat:
        name: huggingface
      args: ["--model_name=kubeflow-assistant", "--backend=vllm"]
      storageUri: s3://models/kubeflow-assistant/v3   # TODO: your path
      resources:
        limits:
          nvidia.com/gpu: "1"

If you serve the adapter without merging it, check how your vLLM version loads LoRA adapters. Merging the adapter into the base model first is the simplest path.

Calling the API
bash
curl http://<your-endpoint>/openai/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "kubeflow-assistant",
       "messages": [{"role": "user", "content": "How do I pass artifacts in KFP v2?"}]}'

The exact URL path depends on your KServe version and gateway setup (TODO: confirm for your cluster).

Results

Fill this table only with numbers from your own runs. Keep the raw logs or screenshots in docs/.

Measure	Base model	Fine-tuned
Custom-test accuracy	X%	Y%
General benchmark score	TODO	TODO
Training time, 1 GPU	TODO	TODO
Training time, 2 GPUs	TODO	TODO
API throughput (req/s)	n/a	N
p95 latency (ms)	n/a	M
Pods vs load during load test	n/a	TODO

Hardware used: TODO (e.g. 1x or 2x GPU type, cloud or local).

Limitations and honest notes
Model size is small (TODO: state it, e.g. 1.5B parameters), so results apply to a narrow domain.
Hardware scale is small (TODO: state GPUs used). "Distributed" means TODO workers, not a large cluster.
Evaluation depends on the quality of the custom test set. Check that no test question leaked into training.
Component APIs (Trainer, KFP, KServe, vLLM) evolve; this was tested only with the versions listed above.
Roadmap
[ ] Multi-node training and better GPU scheduling (for example with Kueue)
[ ] Drift monitoring and automatic re-training triggers
[ ] Canary or A/B rollout for new model versions
[ ] Cost and GPU-utilisation dashboards
[ ] Optional chat UI for demos
Contributing

Issues and pull requests are welcome. Please open an issue first to discuss larger changes. (TODO: add contribution guidelines.)

Where this project exposed gaps in upstream Kubeflow docs or behavior, link the related upstream issues or PRs here (TODO).

License

Apache License 2.0 (matches the Kubeflow ecosystem). See LICENSE.

Acknowledgements
Kubeflow (Pipelines, Trainer, Model Registry)
KServe
vLLM
Hugging Face Transformers and PEFTKubeflow LLM Fine-tuning & Serving Platform

An automated, end-to-end LLMOps pipeline on Kubeflow. It fine-tunes a small open-source LLM on one domain with LoRA, evaluates it against the base model, registers it, and serves it as an auto-scaling, OpenAI-compatible API with KServe and vLLM.

Status: template README. Replace every TODO and every X / Y / N / M placeholder with your real values and your own measured results before publishing. Do not publish numbers you did not measure.

Table of contents
What this project does
Why it exists
Architecture
Tech stack
Repository layout
Prerequisites
Quick start
How the pipeline works
Evaluation and quality gate
Serving and autoscaling
Calling the API
Results
Limitations and honest notes
Roadmap
Contributing
License
What this project does

In simple words: take a ready-made AI model, teach it to be an expert in one topic (TODO: for example, Kubeflow documentation Q&A), test it, and put it online as an API. The whole process is automated, so one pipeline run does everything.

Real life	This project
A general doctor	Base model (TODO: e.g. Qwen2.5-1.5B-Instruct)
A specialist course	Fine-tuning with LoRA
A licence exam	Evaluation + quality gate
The medical register	Model Registry
A clinic open to patients	KServe + vLLM API
Why it exists

General LLMs do not know a company's private data, can be wrong on narrow topics, and are expensive to call through paid APIs. Fine-tuning a small model and hosting it yourself addresses all three. Doing it by hand is not repeatable, so this project automates the full lifecycle with Kubeflow.

Architecture
yes
no
adapter
model files
Raw data
1. Data prepKFP component
2. Fine-tuneKubeflow Trainer + PEFTLoRA
3. Evaluatebenchmark + custom testset
4. Quality gatebetter than base?
5. RegisterModel Registry / MLflow
6. DeployKServe + vLLM
OpenAI-style API
Stop: not deployed
Object storage

Layers, top to bottom:

Layer	Components
Users and apps	curl / Python client, optional chat UI (Gradio)
Serving	KServe InferenceService, vLLM engine on GPU, autoscaler
Model store	Model Registry (or MLflow), object storage (MinIO / S3), Hugging Face Hub for the base model
Automation	Kubeflow Pipelines (KFP v2)
Training	Kubeflow Trainer (TrainJob), GPU workers, Hugging Face PEFT
Infrastructure	Kubernetes, NVIDIA GPU nodes, Prometheus + Grafana

Full diagrams are in docs/ (TODO: add Kubeflow_LLM_Project_Guide.pdf and the slide deck).

Tech stack
Area	Tool
Orchestration	Kubeflow Pipelines (KFP v2)
Distributed training	Kubeflow Trainer (TrainJob)
Fine-tuning	Hugging Face Transformers + PEFT (LoRA / QLoRA)
Evaluation	lm-evaluation-harness + custom test set (TODO: confirm)
Registry	Kubeflow Model Registry or MLflow (TODO: choose one)
Serving	KServe + vLLM runtime
Storage	MinIO / S3
Monitoring	Prometheus + Grafana
Load testing	k6 or Locust (TODO: choose one)

Kubeflow Trainer, KFP and KServe change quickly between versions. Pin the versions you test with and note them here: TODO: Kubeflow x.y, Trainer x.y, KServe x.y, vLLM x.y, KFP x.y.

Repository layout
kubeflow-llm-finetune-serving/
|-- pipelines/     # KFP pipeline definition + compiled YAML
|-- components/    # prepare_data, launch_trainjob, evaluate, register, deploy
|-- training/      # PEFT / LoRA training script, requirements
|-- evaluation/    # benchmark config + custom test set
|-- serving/       # InferenceService YAML, load-test scripts
|-- infra/         # cluster setup, Helm / Terraform
|-- docs/          # architecture diagrams, results, screenshots
`-- README.md
Prerequisites
A Kubernetes cluster with Kubeflow installed (TODO: kind / minikube for a CPU-only dry run, or a cloud cluster for GPU runs)
At least one NVIDIA GPU node for real training and serving, with the NVIDIA device plugin installed
KServe installed and working
Object storage (MinIO or S3) reachable from the cluster
Python 3.10+ and kubectl on your machine
A Hugging Face account/token if your base model is gated (TODO)

No GPU? Build and test the pipeline with a tiny model on CPU, then do one real run on a rented GPU for your final numbers.

Quick start

The commands below are a starting outline. Adjust them to your cluster and the versions you pinned.

bash
# 1. Clone
git clone https://github.com/<your-username>/kubeflow-llm-finetune-serving.git
cd kubeflow-llm-finetune-serving

# 2. Install local dependencies (TODO: add requirements file)
pip install -r requirements.txt

# 3. Compile the pipeline
python pipelines/llm_pipeline.py        # writes llm_pipeline.yaml (TODO)

# 4. Upload and run it in Kubeflow Pipelines
#    Use the KFP UI or the KFP SDK client (TODO: add your endpoint and auth steps)

# 5. When the run passes the quality gate, check the service
kubectl get inferenceservice kubeflow-assistant

Recommended order the first time: run the whole pipeline with a tiny model and a few examples, confirm every step works, then scale up.

How the pipeline works
#	Step	What happens	Output
1	Data prep	Download, clean and format data as chat examples; split train/test	train/test files
2	Fine-tune	Submit a TrainJob; Kubeflow Trainer runs LoRA training on one or more GPUs	LoRA adapter
3	Evaluate	Score base vs fine-tuned model on a benchmark and a custom test set	scores (JSON)
4	Quality gate	Continue only if the new model passes the rule	pass / fail
5	Register	Save a version with metrics and file location	model version
6	Deploy	Create or update the InferenceService	live endpoint
Data
One narrow topic (TODO: describe your dataset and where it came from)
Training set: about 1,000 to 3,000 examples (TODO: your actual count)
Custom test set: 100 to 200 questions never used in training (TODO: your actual count)
Training row format:
json
{"messages": [
  {"role": "user", "content": "How do I pass an artifact between KFP v2 components?"},
  {"role": "assistant", "content": "Declare an Output[Dataset] in the first component and an Input[Dataset] in the next one."}
]}

(Illustrative example only.)

Training (LoRA on Kubeflow Trainer)

LoRA keeps the base model frozen and trains two small matrices (A and B) next to it, so only a tiny share of parameters is trained and the output is a small adapter file.

python
from peft import LoraConfig, get_peft_model

config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                    target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
model = get_peft_model(base_model, config)

Training runs as a Kubeflow Trainer TrainJob. The pipeline submits it and waits for it to finish. Because LoRA on a 1B-3B model fits on one GPU, "distributed" is shown by running with 1 and 2 workers and comparing time (see Results).

Evaluation and quality gate
Test	Question it answers
Standard benchmark	Did the model get worse in general?
Custom test set	Did it improve on my topic?
Gate rule	Is it safe to ship?

Example gate rule (TODO: set yours before training and do not change it to fit results):

Custom-test score improves by at least 5 points AND general benchmark drops by less than 2 points.

If the gate fails, the pipeline stops and nothing is registered or deployed.

Serving and autoscaling

KServe runs the model as a web service and vLLM generates the answers on the GPU, batching requests for higher throughput. The autoscaler adds pods when traffic grows and removes them when it drops. Each new pod loads the model files from object storage on start.

Example InferenceService (sketch, adjust to your KServe version):

yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: kubeflow-assistant
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 3
    model:
      modelFormat:
        name: huggingface
      args: ["--model_name=kubeflow-assistant", "--backend=vllm"]
      storageUri: s3://models/kubeflow-assistant/v3   # TODO: your path
      resources:
        limits:
          nvidia.com/gpu: "1"

If you serve the adapter without merging it, check how your vLLM version loads LoRA adapters. Merging the adapter into the base model first is the simplest path.

Calling the API
bash
curl http://<your-endpoint>/openai/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "kubeflow-assistant",
       "messages": [{"role": "user", "content": "How do I pass artifacts in KFP v2?"}]}'

The exact URL path depends on your KServe version and gateway setup (TODO: confirm for your cluster).

Results

Fill this table only with numbers from your own runs. Keep the raw logs or screenshots in docs/.

Measure	Base model	Fine-tuned
Custom-test accuracy	X%	Y%
General benchmark score	TODO	TODO
Training time, 1 GPU	TODO	TODO
Training time, 2 GPUs	TODO	TODO
API throughput (req/s)	n/a	N
p95 latency (ms)	n/a	M
Pods vs load during load test	n/a	TODO

Hardware used: TODO (e.g. 1x or 2x GPU type, cloud or local).

Limitations and honest notes
Model size is small (TODO: state it, e.g. 1.5B parameters), so results apply to a narrow domain.
Hardware scale is small (TODO: state GPUs used). "Distributed" means TODO workers, not a large cluster.
Evaluation depends on the quality of the custom test set. Check that no test question leaked into training.
Component APIs (Trainer, KFP, KServe, vLLM) evolve; this was tested only with the versions listed above.
Roadmap
[ ] Multi-node training and better GPU scheduling (for example with Kueue)
[ ] Drift monitoring and automatic re-training triggers
[ ] Canary or A/B rollout for new model versions
[ ] Cost and GPU-utilisation dashboards
[ ] Optional chat UI for demos
Contributing

Issues and pull requests are welcome. Please open an issue first to discuss larger changes. (TODO: add contribution guidelines.)

Where this project exposed gaps in upstream Kubeflow docs or behavior, link the related upstream issues or PRs here (TODO).

License

Apache License 2.0 (matches the Kubeflow ecosystem). See LICENSE.

Acknowledgements
Kubeflow (Pipelines, Trainer, Model Registry)
KServe
vLLM
Hugging Face Transformers and PEFT
