#!/usr/bin/env python3
import os
import yaml
import argparse
from typing import Dict, Any, List, Optional

# Configuration templates
BASE_LORA_CONFIG = {
    'model_name_or_path': '',
    'trust_remote_code': True,
    'stage': 'sft',
    'do_train': True,
    'finetuning_type': 'lora',
    'lora_rank': 8,
    'lora_target': 'all',
    'dataset': '',
    'template': 'llama3',
    'cutoff_len': 4096,
    'max_samples': 3000,
    'overwrite_cache': True,
    'preprocessing_num_workers': 16,
    'dataloader_num_workers': 4,
    'logging_steps': 10,
    'save_steps': 10,
    'plot_loss': True,
    'overwrite_output_dir': True,
    'save_only_model': False,
    'report_to': 'wandb',
    'per_device_train_batch_size': 1,
    'gradient_accumulation_steps': 8,
    'learning_rate': 1.0e-4,
    'num_train_epochs': 3.0,
    'lr_scheduler_type': 'cosine',
    'warmup_ratio': 0.1,
    'fp16': True,
    'ddp_timeout': 180000000,
    'resume_from_checkpoint': None,
    'deepspeed': './ds_z3_config.json',
}

# QLoRA specific configuration
QLORA_CONFIG = {
    'quantization_bit': 4,
    'template': 'llama3',
    'finetuning_type': 'qlora',
    'lora_rank': 64,
    'lora_alpha': 16,
    'lora_dropout': 0.1,
    'deepspeed': './ds_z3_config.json',
}

# Model configurations
MODEL_CONFIGS = {
    'llama3.2-3b': {
        'model_name_or_path': 'meta-llama/Llama-3.2-3B-Instruct',
        'template': 'llama3',
        'output_dir': '/mnt/data2/f2cpp_models/llama3-2-3b-sft-{ft_type}',
        'run_name': 'llama3.2-3b-finetune-{ft_type}',
    },
    'qwen2.5-coder-7b': {
        'model_name_or_path': 'Qwen/Qwen2.5-Coder-7B-Instruct',
        'template': 'qwen2',
        'output_dir': '/mnt/data2/f2cpp_models/qwen2-7b-sft-{ft_type}',
        'run_name': 'qwen2-7b-finetune-{ft_type}',
    },
    'deepseek-coder-6.7b': {
        'model_name_or_path': 'deepseek-ai/deepseek-coder-6.7b-instruct',
        'template': 'deepseek',
        'output_dir': '/mnt/data2/f2cpp_models/deepseek-coder-6.7b-sft-{ft_type}',
        'run_name': 'deepseek-coder-6.7b-finetune-{ft_type}',
    },
    
}




def generate_config(model_name: str, finetuning_type: str = 'lora', dataset: str ='cuda2cpp_codepair_train') -> Dict[str, Any]:
    """Generate configuration for the specified model and finetuning type."""
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model: {model_name}")



    if finetuning_type not in ['lora', 'qlora']:
        raise ValueError("finetuning_type must be either 'lora' or 'qlora'")
    
    # Start with base config
    config = BASE_LORA_CONFIG.copy()
    
    # Get model-specific config and format strings
    model_config = MODEL_CONFIGS[model_name].copy()
    for key in ['output_dir', 'run_name']:
        if key in model_config:
            model_config[key] = model_config[key].format(ft_type=finetuning_type)
    
    # Update with model-specific config
    config.update(model_config)
    
    # Apply QLoRA specific config if needed
    if finetuning_type == 'qlora':
        config.update(QLORA_CONFIG)

    config['dataset'] = dataset
    return config

def save_config(config: Dict[str, Any], output_dir: str, model_name: str, finetuning_type: str) -> str:
    """Save configuration to a YAML file."""
    os.makedirs(output_dir, exist_ok=True)
    config_path = os.path.join(output_dir, f"{model_name.replace('/', '_')}_{finetuning_type}_config.yaml")
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    return config_path


def parse_arguments():
    parser = argparse.ArgumentParser(description='Generate configuration files for model fine-tuning')
    parser.add_argument('--models', type=str, default='all',
                      help='Comma-separated list of model names or "all" (default: all)')
    parser.add_argument('--finetuning-type', type=str, choices=['lora', 'qlora'], default='lora',
                      help='Type of fine-tuning to configure (default: lora)')
    parser.add_argument('--dataset', type=str, choices=['cuda2cpp_codepair_train'], default='cuda2cpp_codepair_train',
                      help='Type of dataset to fine-tune on (default: cuda2cpp_codepair_train)') 
    parser.add_argument('--output-dir', type=str, default='./configs',
                      help='Directory to save configuration files (default: ./configs)')
    return parser.parse_args()

def get_selected_models(selection: str) -> List[str]:
    """Parse model selection from command line arguments."""
    if selection.lower() == 'all':
        return list(MODEL_CONFIGS.keys())
    
    selected = []
    for model in selection.split(','):
        model = model.strip()
        if model in MODEL_CONFIGS:
            selected.append(model)
        else:
            print(f"Warning: Unknown model '{model}', skipping")
    
    if not selected:
        print("No valid models selected. Available models:")
        for i, model_name in enumerate(MODEL_CONFIGS.keys(), 1):
            print(f"  {i}. {model_name}")
        raise ValueError("No valid models specified")
    
    return selected

def main():
    print("\n" + "="*50)
    print("Model Fine-tuning Configuration Generator")
    print("="*50)
    
    args = parse_arguments()
    
    try:
        selected_models = get_selected_models(args.models)
        print(f"\nSelected models: {', '.join(selected_models)}")
        
        # Determine which finetuning types to generate
        finetuning_types = []
        if args.finetuning_type == 'both':
            finetuning_types = ['lora', 'qlora']
        else:
            finetuning_types = [args.finetuning_type]
        
        print(f"Generating configurations for: {', '.join(finetuning_types)} fine-tuning")
        
        # Create output directory
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Generate configs
        config_paths = []
        for model_name in selected_models:
            for ft_type in finetuning_types:
                try:
                    print(f"\n{'='*50}")
                    print(f"Generating {ft_type.upper()} config for: {model_name}")
                    print(f"{'='*50}")
                    
                    # Generate and save config
                    config = generate_config(model_name, ft_type, args.dataset)
                    config_path = save_config(
                        config, 
                        args.output_dir,
                        model_name,
                        ft_type
                    )
                    
                    print(f"✅ Configuration saved to: {config_path}")
                    config_paths.append(config_path)
                    
                except Exception as e:
                    print(f"❌ Error generating config for {model_name} ({ft_type}): {e}")
        
        # Print summary
        print("\n" + "="*50)
        print("Configuration Generation Complete")
        print("="*50)
        print(f"\nGenerated {len(config_paths)} configuration files in: {os.path.abspath(args.output_dir)}")
        print("\nTo start training, run commands like:")
        for path in config_paths:
            print(f"  llamafactory-cli train {os.path.abspath(path)}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())

