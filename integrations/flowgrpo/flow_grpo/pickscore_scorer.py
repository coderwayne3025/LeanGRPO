import time

import torch
from transformers import CLIPModel, CLIPProcessor

from flow_grpo.local_model_paths import resolve_model_path


def _synchronize(device):
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


class PickScoreScorer(torch.nn.Module):
    def __init__(
        self,
        device="cuda",
        dtype=torch.float32,
        offload=False,
        offload_strategy="cpu_shadow",
        empty_cache_before_load=True,
        empty_cache_after_offload=True,
    ):
        super().__init__()
        processor_path = resolve_model_path(
            "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
            "CLIP-ViT-H-14-laion2B-s32B-b79K",
        )
        model_path = resolve_model_path(
            "yuvalkirstain/PickScore_v1",
            "PickScore_v1",
        )
        self.device = torch.device(device)
        self.dtype = dtype
        self.offload = bool(offload)
        if offload_strategy not in {"cpu_shadow", "move"}:
            raise ValueError(f"Unsupported PickScore offload strategy: {offload_strategy}")
        self.offload_strategy = offload_strategy
        self.empty_cache_before_load = bool(empty_cache_before_load)
        self.empty_cache_after_offload = bool(empty_cache_after_offload)
        self.processor = CLIPProcessor.from_pretrained(processor_path)
        self.model = (
            CLIPModel.from_pretrained(model_path).eval().requires_grad_(False).to(dtype=dtype)
        )
        self._cpu_parameter_data = None
        self._cpu_buffer_data = None
        if self.offload and self.offload_strategy == "cpu_shadow":
            self._cpu_parameter_data = [
                (parameter, parameter.detach()) for parameter in self.model.parameters()
            ]
            self._cpu_buffer_data = [(buffer, buffer.detach()) for buffer in self.model.buffers()]
        elif not self.offload:
            self.model.to(self.device)
        self.model_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (*self.model.parameters(), *self.model.buffers())
        )
        self._last_runtime_stats = self._empty_runtime_stats()

    def _empty_runtime_stats(self):
        return {
            "h2d_seconds": 0.0,
            "preload_cleanup_seconds": 0.0,
            "forward_seconds": 0.0,
            "d2h_seconds": 0.0,
            "release_seconds": 0.0,
            "cleanup_seconds": 0.0,
            "model_bytes": int(self.model_bytes) if hasattr(self, "model_bytes") else 0,
            "offload_enabled": self.offload,
        }

    @property
    def model_device(self):
        return next(self.model.parameters()).device

    def load_to_device(self):
        if self.model_device == self.device:
            return 0.0
        _synchronize(self.device)
        start = time.perf_counter()
        if self.offload_strategy == "cpu_shadow" and self._cpu_parameter_data is not None:
            for parameter, cpu_data in self._cpu_parameter_data:
                parameter.data = cpu_data.to(self.device)
            for buffer, cpu_data in self._cpu_buffer_data:
                buffer.data = cpu_data.to(self.device)
        else:
            self.model.to(self.device)
        _synchronize(self.device)
        return time.perf_counter() - start

    def offload_to_cpu(self):
        uses_cpu_shadow = (
            self.offload_strategy == "cpu_shadow" and self._cpu_parameter_data is not None
        )
        if self.model_device.type == "cpu" and not uses_cpu_shadow:
            return 0.0
        _synchronize(self.device)
        start = time.perf_counter()
        if uses_cpu_shadow:
            for parameter, cpu_data in self._cpu_parameter_data:
                parameter.data = cpu_data
            for buffer, cpu_data in self._cpu_buffer_data:
                buffer.data = cpu_data
        else:
            self.model.to("cpu")
        _synchronize(self.device)
        return time.perf_counter() - start

    def release_cuda_cache(self):
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return 0.0
        _synchronize(self.device)
        start = time.perf_counter()
        torch.cuda.empty_cache()
        _synchronize(self.device)
        return time.perf_counter() - start

    def get_last_runtime_stats(self):
        return dict(self._last_runtime_stats)

    def _move_inputs(self, inputs):
        moved = {}
        for key, value in inputs.items():
            if value.is_floating_point():
                moved[key] = value.to(device=self.device, dtype=self.dtype)
            else:
                moved[key] = value.to(device=self.device)
        return moved

    def _score_on_device(self, prompt, images):
        image_inputs = self.processor(
            images=images,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        image_inputs = self._move_inputs(image_inputs)
        text_inputs = self.processor(
            text=prompt,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        text_inputs = self._move_inputs(text_inputs)

        image_embs = self.model.get_image_features(**image_inputs)
        image_embs = image_embs / image_embs.norm(p=2, dim=-1, keepdim=True)
        text_embs = self.model.get_text_features(**text_inputs)
        text_embs = text_embs / text_embs.norm(p=2, dim=-1, keepdim=True)

        logit_scale = self.model.logit_scale.exp()
        scores = (logit_scale * (text_embs @ image_embs.T)).diag()
        return scores / 26

    @torch.no_grad()
    def __call__(self, prompt, images):
        stats = self._empty_runtime_stats()
        try:
            if self.offload:
                if self.empty_cache_before_load:
                    stats["preload_cleanup_seconds"] = self.release_cuda_cache()
                stats["h2d_seconds"] = self.load_to_device()
            _synchronize(self.device)
            start = time.perf_counter()
            scores = self._score_on_device(prompt, images)
            _synchronize(self.device)
            stats["forward_seconds"] = time.perf_counter() - start
            return scores
        finally:
            if self.offload:
                offload_seconds = self.offload_to_cpu()
                if self.offload_strategy == "cpu_shadow":
                    stats["release_seconds"] = offload_seconds
                else:
                    stats["d2h_seconds"] = offload_seconds
                if self.empty_cache_after_offload:
                    stats["cleanup_seconds"] = self.release_cuda_cache()
            self._last_runtime_stats = stats
