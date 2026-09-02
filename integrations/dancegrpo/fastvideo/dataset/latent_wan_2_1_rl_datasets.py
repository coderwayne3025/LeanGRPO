# Copyright (c) [2025] [FastVideo Team]
# Copyright (c) [2025] [ByteDance Ltd. and/or its affiliates.]
# SPDX-License-Identifier: [Apache License 2.0]
#
# This file has been modified by [ByteDance Ltd. and/or its affiliates.] in 2025.
#
# Original file was released under [Apache License 2.0], with the full license text
# available at [https://github.com/hao-ai-lab/FastVideo/blob/main/LICENSE].
#
# This modified file is released under the same license.

import json
import os
import random

import torch
from torch.utils.data import Dataset


class LatentDataset(Dataset):
    def __init__(
        self,
        json_path,
        num_latent_t,
        cfg_rate,
        max_sequence_length=256,
    ):
        # data_merge_path: video_dir, latent_dir, prompt_embed_dir, json_path
        self.json_path = json_path
        self.cfg_rate = cfg_rate
        self.datase_dir_path = os.path.dirname(json_path)
        # self.video_dir = os.path.join(self.datase_dir_path, "video")
        # self.latent_dir = os.path.join(self.datase_dir_path, "latent")
        self.prompt_embed_dir = os.path.join(self.datase_dir_path, "prompt_embed")
        self.negative_prompt_embeds_dir = os.path.join(
            self.datase_dir_path, "negative_prompt_embeds"
        )
        with open(self.json_path) as f:
            self.data_anno = json.load(f)
        # json.load(f) already keeps the order
        # self.data_anno = sorted(self.data_anno, key=lambda x: x['latent_path'])
        self.num_latent_t = num_latent_t
        # just zero embeddings [max_sequence_length, 4096]
        self.uncond_prompt_embed = torch.zeros(max_sequence_length, 4096).to(torch.float32)
        # max_sequence_length zeros
        self.uncond_prompt_mask = torch.zeros(max_sequence_length).bool()
        self.lengths = [
            data_item["length"] if "length" in data_item else 1 for data_item in self.data_anno
        ]

    def __getitem__(self, idx):
        # latent_file = self.data_anno[idx]["latent_path"]
        prompt_embed_file = self.data_anno[idx]["prompt_embed_path"]
        if random.random() < self.cfg_rate:
            prompt_embed = self.uncond_prompt_embed
            negative_prompt_embeds = self.uncond_prompt_embed
        else:
            prompt_embed = torch.load(
                os.path.join(self.prompt_embed_dir, prompt_embed_file),
                map_location="cpu",
                weights_only=True,
            )
            negative_prompt_embeds_file = self.data_anno[idx].get("negative_prompt_embeds_path")
            if negative_prompt_embeds_file is None:
                negative_prompt_embeds = torch.zeros_like(prompt_embed)
            else:
                negative_prompt_embeds = torch.load(
                    os.path.join(self.negative_prompt_embeds_dir, negative_prompt_embeds_file),
                    map_location="cpu",
                    weights_only=True,
                )
        return prompt_embed, negative_prompt_embeds, self.data_anno[idx]["caption"]

    def __len__(self):
        return len(self.data_anno)


def latent_collate_function(batch):
    # return latent, prompt, latent_attn_mask, text_attn_mask
    # latent_attn_mask: # b t h w
    # text_attn_mask: b 1 l
    # needs to check if the latent/prompt' size and apply padding & attn mask
    prompt_embeds, prompt_attention_masks, caption = zip(*batch)
    # attn mask
    prompt_embeds = torch.stack(prompt_embeds, dim=0)
    prompt_attention_masks = torch.stack(prompt_attention_masks, dim=0)
    # latents = torch.stack(latents, dim=0)
    return prompt_embeds, prompt_attention_masks, caption
