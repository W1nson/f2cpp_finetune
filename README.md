# SFT models using Llama Factory 



```
conda create -n f2cpp_train python=3.11 -y 
conda activate f2cpp_train

git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics,deepspeed]" --no-build-isolation
```


## Train models

```bash
FORCE_TORCHRUN=1 llamafactory-cli train llama3_qlora_sft_codepair.yaml
```

