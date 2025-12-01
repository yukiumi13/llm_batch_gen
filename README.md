# Prompt Generation Toolkit

A simple, configuration-driven toolkit for generating text from dataset prompts using `vLLM` and hydra for configuration.

## Quick Start

### 1. Installation

```bash
conda install uv -c conda-forge
uv pip install -r pyproject.toml
```

### 2. Configure

Edit `config.yaml` to set up your model, dataset, and prompts.

### 3. Run

To ensure `vLLM` initializes correctly, you may need to set the multiprocessing start method to `spawn`. You can do this by setting the following environment variable:

```bash

VLLM_WORKER_MULTIPROC_METHOD=spawn python generate.py 
```


You can override any configuration settings from the command line:

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn python generate.py +generation.model_name="meta-llama/Llama-3-8B-Instruct"
```
