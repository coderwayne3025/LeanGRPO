# Data and reward assets

Model weights, reward-model weights, prompts, and generated media are not
included in this repository.

## Wan2.1-T2V-1.3B

`scripts/train_wan13b.sh` requires four paths:

- `MODEL_PATH`: a Diffusers-compatible Wan2.1-T2V-1.3B checkpoint.
- `DATA_JSON_PATH`: prompt metadata described below.
- `HPSV2_OPENCLIP_PATH`: `open_clip_pytorch_model.bin` used by HPSv2.
- `HPSV2_CHECKPOINT_PATH`: `HPS_v2.1_compressed.pt`.

The prompt dataset has this layout:

```text
wan_prompts/
  metadata.json
  prompt_embed/
    000000.pt
  negative_prompt_embeds/
    000000.pt
```

`metadata.json` is a JSON list:

```json
[
  {
    "caption": "a cinematic view of a city at night",
    "prompt_embed_path": "000000.pt",
    "negative_prompt_embeds_path": "000000.pt"
  }
]
```

Embedding paths are relative to the corresponding directories beside the JSON
file. `negative_prompt_embeds_path` is optional; omitting it uses a zero
embedding. Prompt tensors must match the Wan text-encoder representation used
by the model, which is `[max_sequence_length, 4096]` in the public launcher.

## FLUX.1-dev

`scripts/train_flux.sh` requires `PROMPT_DATA_DIR` containing one prompt per
line:

```text
flux_prompts/
  train.txt
```

For example:

```text
a red bicycle leaning against a brick wall
a studio photograph of a glass sculpture
```

FLUX and PickScore model files may be supplied as local paths. Hugging Face
repository identifiers also work when the environment has the required access
and cached credentials. Do not place access tokens in a launcher or commit
downloaded model files to this repository.
