import os
import hydra
from omegaconf import DictConfig, OmegaConf
import json
import time
from pathlib import Path
import wandb
from vllm import LLM, SamplingParams
from datasets import load_dataset, Dataset
from utils.configs.loader import register_omegaconf_resolvers
from utils.logger import init_log

logger = init_log(__name__)

def prepare_messages_batch(system_prompt, user_prompts):
    """
    Prepares a batch of chat messages.
    """
    return [
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        for user_prompt in user_prompts
    ]

def generate_batch(llm, tokenizer, messages_batch, sampling_params, desc="Generating"):
    """
    Formats prompts and runs vLLM generation.
    Returns:
        generated_texts: List[str] (assuming n=1)
        formatted_prompts: List[str]
        batch_tokens: int
    """
    formatted_prompts = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in messages_batch
    ]
    
    logger.info(f"{desc}...")
    start_time = time.time()
    outputs = llm.generate(formatted_prompts, sampling_params)
    end_time = time.time()
    
    generated_texts = [o.outputs[0].text.strip() for o in outputs]
    batch_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    
    logger.info(f"{desc} finished in {end_time - start_time:.2f}s")
    return generated_texts, formatted_prompts, batch_tokens

@hydra.main(config_path=".", config_name="config")
def main(cfg: DictConfig):
    
    os.environ['HF_DATASETS_CACHE'] = cfg.dataset.cache_dir
    os.environ['HF_HOME'] = cfg.dataset.cache_dir
    
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory is set to: {output_dir}")

    if cfg.wandb.project is None:
        logger.error("WandB project is not configured. Please set cfg.wandb.project.")
        raise ValueError("WandB tracking requested but project name is missing in configuration.")

    logger.info(f"Model: {cfg.generation.model_name}")
    logger.info(f"Dataset: {cfg.dataset.dataset_id}, split: {cfg.dataset.split}")
    
    logger.info("Initializing vLLM Engine...")
    
    llm = LLM(
        model=cfg.generation.model_name,
        tensor_parallel_size=cfg.generation.get('tensor_parallel_size', 1),
        dtype="auto",
        gpu_memory_utilization=0.85,
    )

    sampling_params = SamplingParams(
        **OmegaConf.to_container(cfg.generation.sampling_params, resolve=True)
    )

    wandb.init(
        project=cfg.wandb.project,
        name=cfg.wandb.get('tag'),
        config=OmegaConf.to_container(cfg, resolve=True),
        dir=cfg.wandb.dir,
    )
    logger.info(f"WandB initialized: {cfg.wandb.project}, run id: {wandb.run.id}")

    tokenizer = llm.get_tokenizer() 
    
    gen_dataset = load_dataset(
        cfg.dataset.dataset_id,
        split=cfg.dataset.split,
        cache_dir=cfg.dataset.get('cache_dir', None)
    )
    
    output_filename = f"generated_results_{cfg.dataset.dataset_id.replace('/', '_')}_{cfg.generation.model_name.split('/')[-1]}.json"
    output_path = output_dir / output_filename
    
    all_generated_data = [] 
    
    batch_size = cfg.generation.batch_size
    total_batches = (len(gen_dataset) + batch_size - 1) // batch_size
    
    total_generated_tokens = 0
    total_time = 0.0

    for i in range(total_batches):
        start_index = i * batch_size
        end_index = min((i + 1) * batch_size, len(gen_dataset))
        
        batch = gen_dataset[start_index:end_index]
        
        user_prompts = [
            cfg.generation.user_prompt_template.format(**{k: v[j] for k, v in batch.items()})
            for j in range(len(batch[list(batch.keys())[0]]))
        ]

        logger.info(f"Batch {i+1}/{total_batches}: Processing {len(user_prompts)} prompts...")
        
        batch_start_time = time.time()

        msgs = prepare_messages_batch(cfg.generation.system_prompt, user_prompts)
        generations, prompts, tokens = generate_batch(
            llm, tokenizer, msgs, sampling_params, desc=f"Batch {i+1}"
        )

        for j in range(len(prompts)):
            record = {k: v[j] for k, v in batch.items()}
            record['generation'] = generations[j]
            record['prompt'] = prompts[j]
            all_generated_data.append(record)

        batch_time = time.time() - batch_start_time
        total_time += batch_time
        total_generated_tokens += tokens

        batch_throughput = tokens / batch_time if batch_time > 0 else 0
        wandb.log({
            "batch_throughput_tokens_per_sec": batch_throughput, 
            "total_generated_tokens": total_generated_tokens,
        })
        logger.info(f"Batch {i+1} completed. Throughput: {batch_throughput:.2f} tokens/s.")

    avg_throughput = total_generated_tokens / total_time if total_time > 0 else 0
    
    logger.info("-" * 50)
    logger.info(f"Generation complete. Total tokens: {total_generated_tokens}, Avg Throughput: {avg_throughput:.2f} tokens/s")
    
    wandb.summary["total_samples_processed"] = len(all_generated_data)
    wandb.summary["avg_throughput_tokens_per_sec"] = avg_throughput
    wandb.summary["total_generated_tokens"] = total_generated_tokens

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_generated_data, f, indent=4, ensure_ascii=False)
        
    logger.info(f"Successfully saved all generated data to: {output_path}")

    if hasattr(cfg, 'push_to_hub'):
        hub_cfg = cfg.push_to_hub
        logger.info(f"Pushing dataset to Hugging Face Hub: {hub_cfg.repo_id}")
        hf_dataset = Dataset.from_list(all_generated_data)
        hf_dataset.push_to_hub(
            repo_id=hub_cfg.repo_id,
            split=hub_cfg.get("split", "train"),
            private=hub_cfg.get("private", True),
            commit_message=hub_cfg.get("commit_message", f"Add generated data")
        )
        logger.info("Successfully pushed dataset to the Hub.")

    wandb.finish()

if __name__ == "__main__":
    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True)                                                                                                                                                                                                                            
    register_omegaconf_resolvers()
    main()
