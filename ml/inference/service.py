"""
Model Inference Service
========================
Wraps all trained models behind a unified inference interface.
Handles model loading, caching, and batched inference.
"""
from __future__ import annotations
import os
import time
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np

logger = logging.getLogger(__name__)

# Simple in-memory result cache
_inference_cache: Dict[str, Any] = {}
_CACHE_MAX = 500


def _cache_key(model_name: str, inputs: dict) -> str:
    """Generate a deterministic cache key from model name + inputs."""
    payload = json.dumps({"model": model_name, **inputs}, sort_keys=True, default=str)
    return hashlib.md5(payload.encode()).hexdigest()


class ModelRegistry:
    """
    Central registry for all NPUS models.
    Supports lazy loading and hot-swapping model versions.
    """

    def __init__(self, model_dir: str = "./checkpoints"):
        self.model_dir = Path(model_dir)
        self._models: Dict[str, Any] = {}
        self._metadata: Dict[str, dict] = {}

    def register(self, name: str, model: Any, version: str = "1.0.0", metadata: dict = None):
        self._models[name] = model
        self._metadata[name] = {"version": version, "loaded_at": time.time(), **(metadata or {})}
        logger.info(f"Registered model: {name} v{version}")

    def get(self, name: str) -> Optional[Any]:
        return self._models.get(name)

    def list_models(self) -> Dict[str, dict]:
        return {name: meta for name, meta in self._metadata.items()}

    def load_temporal_transformer(self, path: Optional[str] = None) -> Any:
        """Load or return cached Temporal Transformer."""
        if "temporal_transformer" in self._models:
            return self._models["temporal_transformer"]

        from ml.models.temporal_transformer import build_temporal_transformer
        model_path = path or str(self.model_dir / "temporal_transformer_best.pt")
        model = build_temporal_transformer(
            pretrained_path=model_path if Path(model_path).exists() else None
        )
        model.eval()
        self.register("temporal_transformer", model, version="1.2.1")
        return model

    def load_world_model(self, path: Optional[str] = None) -> Any:
        """Load or return cached World Model."""
        if "world_model" in self._models:
            return self._models["world_model"]

        from ml.models.world_model import RSSMConfig, WorldModel
        config = RSSMConfig()
        model = WorldModel(config)

        model_path = path or str(self.model_dir / "world_model_best.pt")
        if Path(model_path).exists():
            import torch
            state = torch.load(model_path, map_location="cpu")
            model.load_state_dict(state, strict=False)
        model.eval()
        self.register("world_model", model, version="0.9.0")
        return model


class CREInferenceService:
    """
    High-level inference service for the Counterfactual Reality Engine.
    Adds caching, timing, and batching on top of the core CRE.
    """

    def __init__(self, registry: Optional[ModelRegistry] = None, use_cache: bool = True):
        from backend.services.counterfactual_engine import CounterfactualRealityEngine
        self.cre = CounterfactualRealityEngine()
        self.registry = registry or ModelRegistry()
        self.use_cache = use_cache
        self._total_calls = 0
        self._total_latency = 0.0

    def infer(
        self,
        intervention_type: str,
        intervention_year: int,
        description: str,
        magnitude: float,
        start_year: int = 1900,
        end_year: int = 2050,
        scenario_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run a cached CRE inference.

        Returns the full timeline response dict.
        """
        import uuid
        sid = scenario_id or str(uuid.uuid4())

        cache_key = _cache_key("cre", {
            "type": intervention_type, "year": intervention_year,
            "magnitude": magnitude, "start": start_year, "end": end_year,
        })

        if self.use_cache and cache_key in _inference_cache:
            logger.debug("CRE cache hit", extra={"key": cache_key})
            result = _inference_cache[cache_key].copy()
            result["scenario_id"] = sid
            return result

        from backend.services.counterfactual_engine import Intervention, InterventionType
        t0 = time.time()
        intervention = Intervention(
            type=InterventionType(intervention_type),
            year=intervention_year,
            description=description,
            magnitude=magnitude,
        )
        timeline = self.cre.simulate(intervention, start_year, end_year, sid)
        result = self.cre.to_api_response(timeline)

        latency_ms = (time.time() - t0) * 1000
        self._total_calls += 1
        self._total_latency += latency_ms
        result["_latency_ms"] = round(latency_ms, 2)

        if self.use_cache:
            if len(_inference_cache) >= _CACHE_MAX:
                # Evict oldest entries (simple LRU approximation)
                evict = list(_inference_cache.keys())[:50]
                for k in evict:
                    del _inference_cache[k]
            _inference_cache[cache_key] = result

        logger.info(f"CRE inference: {latency_ms:.1f}ms scenario={sid}")
        return result

    def stats(self) -> Dict[str, Any]:
        return {
            "total_calls": self._total_calls,
            "avg_latency_ms": round(self._total_latency / max(1, self._total_calls), 2),
            "cache_size": len(_inference_cache),
            "models": self.registry.list_models(),
        }


# Module-level singleton
_inference_service: Optional[CREInferenceService] = None


def get_inference_service() -> CREInferenceService:
    global _inference_service
    if _inference_service is None:
        _inference_service = CREInferenceService()
    return _inference_service
