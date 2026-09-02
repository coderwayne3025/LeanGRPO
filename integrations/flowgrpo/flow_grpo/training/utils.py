# SPDX-License-Identifier: MIT
# Derived from FlowGRPO; see integrations/flowgrpo/LICENSE.


import torch


def backward_with_autograd_policy(loss, args, force_single_thread=False):
    with torch.autograd.set_multithreading_enabled(
        not args.deterministic_autograd and not force_single_thread
    ):
        loss.backward()


def _cuda_device(device):
    if isinstance(device, int):
        return torch.device("cuda", device)
    return torch.device(device)


def unwrap_config(transformer):
    module = getattr(transformer, "module", transformer)
    config = getattr(module, "config", None)
    if config is not None and hasattr(config, "guidance_embeds"):
        return config
    base_model = getattr(module, "base_model", None)
    if base_model is not None:
        inner = getattr(base_model, "model", base_model)
        config = getattr(inner, "config", None)
        if config is not None:
            return config
    raise AttributeError("Could not find underlying Flux transformer config")
