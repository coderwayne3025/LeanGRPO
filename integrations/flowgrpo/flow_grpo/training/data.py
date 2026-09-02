# SPDX-License-Identifier: MIT
# Derived from FlowGRPO; see integrations/flowgrpo/LICENSE.

import gc
import importlib.util
import os

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

from flow_grpo.diffusers_patch.prompt_encoding import encode_prompt
from flow_grpo.distributed_sampling import (
    DistributedKRepeatSampler,
)

from .utils import _cuda_device


class TextPromptDataset(Dataset):
    def __init__(self, dataset, split="train"):
        self.file_path = os.path.join(dataset, f"{split}.txt")
        with open(self.file_path, encoding="utf-8") as f:
            self.prompts = [line.strip() for line in f.readlines()]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": {}}

    @staticmethod
    def collate_fn(examples):
        return [example["prompt"] for example in examples], [
            example["metadata"] for example in examples
        ]


def load_config(spec):
    path, fn_name = spec.split(":", 1)
    if not os.path.isabs(path):
        path = os.path.join(os.getcwd(), path)
    module_name = f"flowgrpo_config_{os.path.basename(path).replace('.', '_')}_{fn_name}"
    module_spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, fn_name)()


def rank0_print(*args, **kwargs):
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(*args, **kwargs, flush=True)


def _move_text_encoders(text_encoders, device):
    target = _cuda_device(device) if device != "cpu" else torch.device("cpu")
    for text_encoder in text_encoders:
        text_encoder.to(target)


def compute_text_embeddings(
    prompt,
    text_encoders,
    tokenizers,
    max_sequence_length,
    device,
    offload_text_encoders=False,
):
    if offload_text_encoders:
        _move_text_encoders(text_encoders, device)
    with torch.no_grad():
        prompt_embeds, pooled_prompt_embeds, _ = encode_prompt(
            text_encoders,
            tokenizers,
            prompt,
            max_sequence_length,
        )
        prompt_embeds = prompt_embeds.to(device)
        pooled_prompt_embeds = pooled_prompt_embeds.to(device)
    if offload_text_encoders:
        _move_text_encoders(text_encoders, "cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return prompt_embeds, pooled_prompt_embeds


def gather_tensor(tensor):
    gathered = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor)
    return torch.cat(gathered, dim=0)


def make_dataloader(config, args):
    if config.prompt_fn != "general_ocr":
        raise NotImplementedError("FSDP2 Flux Fast entry currently supports prompt_fn=general_ocr")
    dataset = TextPromptDataset(config.dataset, "train")
    sampler = DistributedKRepeatSampler(
        dataset=dataset,
        batch_size=config.sample.train_batch_size,
        k=config.sample.num_image_per_prompt,
        num_replicas=dist.get_world_size(),
        rank=dist.get_rank(),
        seed=int(config.seed),
    )
    dataloader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=args.dataloader_num_workers,
        collate_fn=TextPromptDataset.collate_fn,
    )
    return sampler, iter(dataloader)


def make_rollout_generator(config, prompts, device):
    if config.sample.same_latent:
        return [
            torch.Generator(device=device).manual_seed(config.seed + hash(prompt) % (2**31))
            for prompt in prompts
        ]
    return None
