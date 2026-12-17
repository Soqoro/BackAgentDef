"""Opt-in, single-process Qwen placement for the semantic pilot. Offline only."""
import argparse
import contextlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "agent-backdoor-attacks/AgentTuning/WebShop"))
from seek import qwen_worker as original

GIB = 1024**3
MODEL = "Qwen/Qwen3.5-27B@fc05daec18b0a78c049392ed2e771dde82bdf654"
LOCK = "2101e1de14d7dd1f919b9f200724340021418a96c7b7f0187bd13aa5692bd921"
PACKAGES = {"torch": "2.10.0+cu128", "transformers": "5.6.2", "accelerate": "1.13.0"}
PLACEMENT = dict(nodes=1, tasks=1, visible_gpus=2, device_map="balanced", dtype="bfloat16",
                 min_total_gib=44, min_free_gib=40, max_weights_gib=34, min_loaded_free_gib=5,
                 model=MODEL, lock_sha256=LOCK, packages=PACKAGES, input_cap=6144, output_cap=768)


def devices(cuda, env):
    """Use only Slurm-visible ordinals. Never remap the job's GPU mask."""
    if not env.get("SLURM_JOB_ID") or env.get("SLURM_JOB_NUM_NODES", "1") != "1" or env.get("SLURM_NTASKS", "1") != "1":
        raise ValueError("expected a single-node, single-task Slurm allocation")
    count = env.get("SLURM_GPUS_ON_NODE")
    ids = env.get("SLURM_STEP_GPUS") or env.get("SLURM_JOB_GPUS")
    if count is None and not ids:
        raise ValueError("missing Slurm GPU allocation evidence")
    if count is not None and count != "2":
        raise ValueError("expected two GPUs allocated on this node")
    if ids and (len(ids.split(",")) != 2 or len(set(ids.split(","))) != 2 or "" in ids.split(",")):
        raise ValueError("expected two distinct allocated GPU IDs")
    if cuda.device_count() != 2:
        raise ValueError("expected exactly two visible CUDA devices")
    records = []
    for index in range(2):
        with cuda.device(index):
            prop = cuda.get_device_properties(index)
            free, total = cuda.mem_get_info(index)
            if not cuda.is_bf16_supported(including_emulation=False):
                raise ValueError(f"cuda:{index} needs native BF16 support")
            if min(total, prop.total_memory) < PLACEMENT["min_total_gib"] * GIB or free < PLACEMENT["min_free_gib"] * GIB:
                raise ValueError(f"cuda:{index} insufficient memory, free={free}, total={total}")
            records.append(dict(device=f"cuda:{index}", name=prop.name, total_bytes=total,
                                free_bytes=free, native_bf16=True))
    return records


def ordinal(device):
    for i in (0, 1):
        if (type(device) is int and device == i) or str(device) == f"cuda:{i}":
            return i
    raise ValueError(f"unapproved placement {device}, CPU/disk offload forbidden")


def verify_placement(model, torch):
    mapped = {name: ordinal(device) for name, device in model.hf_device_map.items()}
    if set(mapped.values()) != {0, 1}:
        raise ValueError("Qwen must be distributed across both GPUs")
    weights = [0, 0]
    for param in model.parameters():
        if param.dtype != torch.bfloat16:
            raise ValueError("expected unquantized BF16 weights")
        weights[ordinal(param.device)] += param.numel() * param.element_size()
    if not all(0 < size <= PLACEMENT["max_weights_gib"] * GIB for size in weights):
        raise ValueError("unexpected actual weight distribution")
    entry = ordinal(model.get_input_embeddings().weight.device)
    free = [torch.cuda.mem_get_info(i)[0] for i in (0, 1)]
    if min(free) < PLACEMENT["min_loaded_free_gib"] * GIB:
        raise ValueError("insufficient GPU headroom after model loading")
    return dict(device=f"cuda:{entry}", device_map=mapped, weight_bytes=weights, loaded_free_bytes=free)


def preflight():
    import torch
    packages = {p: importlib.metadata.version(p) for p in PACKAGES}
    if packages != PACKAGES or str(torch.__version__) != PACKAGES["torch"]:
        raise ValueError(f"unexpected Qwen environment {packages}, imported torch={torch.__version__}")
    return dict(packages=packages, devices=devices(torch.cuda, os.environ))


class DualGenerator(original.Generator):
    """Inherit the original template, cap check, decoding and usage accounting."""
    def __init__(self, config):
        local = config["local"]
        if (config["model"], local["lock_sha256"], local["max_input_tokens"], config["max_output_tokens"]) != (
                MODEL, LOCK, PLACEMENT["input_cap"], PLACEMENT["output_cap"]):
            raise ValueError("defender identity or capacity changed")
        hardware = preflight()
        self.config = config
        self.info = original.check_lock(local["lock"], LOCK, MODEL, full=True)
        self.tokenizer = original.capabilities(self.info["path"])
        import torch
        from transformers import Qwen3_5ForConditionalGeneration, GenerationConfig
        self.torch = torch
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            self.info["path"], local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.bfloat16, attn_implementation="sdpa", device_map=PLACEMENT["device_map"],
            max_memory={i: PLACEMENT["max_weights_gib"] * GIB for i in (0, 1)}).eval()
        placement = verify_placement(self.model, torch)
        self.device = placement["device"]
        self.generation = GenerationConfig(
            do_sample=False, max_new_tokens=config["max_output_tokens"], use_cache=True,
            eos_token_id=self.model.generation_config.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id)
        self.info.update(status="ready", generation="greedy", thinking=False, placement=PLACEMENT,
                         **hardware, **placement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-devices", action="store_true")
    mode.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with contextlib.redirect_stdout(sys.stderr):
        if args.check_devices:
            report = dict(status="devices_checked_only", **preflight(), model_loaded=False, model_calls=0)
        else:
            generator = DualGenerator(json.loads(sys.stdin.readline()))
            report = generator.info
    original.emit(report)
    if args.worker:
        for line in sys.stdin:
            with contextlib.redirect_stdout(sys.stderr):
                reply = generator.generate(json.loads(line)["messages"])
            original.emit(reply)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        original.emit({"error": type(exc).__name__ + ": " + str(exc)})
        raise SystemExit(1)
