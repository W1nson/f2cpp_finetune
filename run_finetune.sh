#!/bin/bash 

export CUDA_VISABLE_DEVICES=7


# run dialogue fine-tuning 

FORCE_TORCHRUN=1 llamafactory-cli train /mnt/data2/chen9619/f2cpp_finetune/configs/codellama13b_lora_config.yaml