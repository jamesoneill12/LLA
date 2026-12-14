# Looped Latent Attention

Reference implementation for *Looped Latent Attention: Cross-Loop KV Compression for Looped Transformers* by James O'Neill and Fergal Reid (AAAI-27).

LLA compresses the KV cache across recurrence steps in a looped Transformer. The model stores compact latents and reconstructs the keys and values for the current loop when attention reads the cache.

## Setup

Use Python 3.10 or newer. Run the commands from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -q
```

The tests use synthetic tensors and run on CPU without checkpoints. The model experiments use a CUDA-enabled PyTorch installation. The fused decoder kernels in `src/rmla/latent_kernel.py` also require Triton. Task evaluation uses `lm-eval` and the HumanEval+/MBPP+ scoring path uses `evalplus>=0.3,<0.4`.

The model adapters fetch Ouro and Huginn from Hugging Face and execute code from those model repositories through `trust_remote_code=True`. Use model revisions and checkpoints you trust.

## Ouro

Start from a local JSONL file with one prompt per row, such as `{"prompt": "Solve for x: 3x = 12.", "source": "math"}`. Supply enough prompts for separate calibration, training, and evaluation splits.

```sh
python -m scripts.build_rmla_calib --pool prompts.jsonl --out runs/data
python -m scripts.rmla_init --codec rmla --out runs/init/lla
python -m scripts.train_rmla --init runs/init/lla --out runs/ckpts/lla
python -m scripts.eval_rmla --ckpt runs/ckpts/lla/best.pt --latent-decoder \
    --tasks gsm8k --num-fewshot 5 --output runs/gsm8k.json
```

These commands show the workflow with the scripts' defaults. Use `--model` consistently across initialization, training, and evaluation to select the model for a particular run. Calibration splits and trained codec checkpoints are generated locally.

| Workflow | Entry point |
| --- | --- |
| LLA and LLA-2D initialization and training | `scripts/rmla_init.py` and `scripts/train_rmla.py`. Use `--codec rmla_x_mla_head` at initialization for LLA-2D. |
| LLA-D training | `scripts/rmla_llad_train.py` |
| On-policy rollout collection | `scripts/rmla_gen_served_rollouts.py`. Pass the generated JSONL to `train_rmla.py --completion-data`. |
| Task evaluation and token eviction | `scripts/eval_rmla.py` |
| Served decoding and cache capacity | `scripts/rmla_serving_bench.py` and `scripts/rmla_kv_capacity_bench.py` |
| KV memory measurements and eviction projections | `scripts/bench_rmla.py` and `scripts/rmla_compose_evict.py` |
| Key/value structure and compression baselines | `scripts/rmla_kv_probe.py` and `scripts/rmla_baselines_probe.py` |
| Huginn training, evaluation, and recurrence sweep | `scripts/rmla_huginn_lla.py`, `scripts/rmla_huginn_eval.py`, `scripts/rmla_huginn_gen_eval.py`, and `scripts/rmla_huginn_loopsweep.py` |

Historical run outputs, model weights, and the paper's original prompt pool are outside this source release. The examples can be run with a user-supplied prompt pool.

## Citation

If you use this code in your research, please cite the paper.

```bibtex
@inproceedings{oneill2027looped,
  author    = {O'Neill, James and Reid, Fergal},
  title     = {Looped Latent Attention: Cross-Loop {KV} Compression for Looped Transformers},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
