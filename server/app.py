from __future__ import annotations

import argparse
import json
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

from .config_utils import load_experiment_config
from .engine import MoEPriorityEngine


class GenerateRequest(BaseModel):
    request_id: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=0)
    max_new_tokens: int = Field(..., ge=1, le=4096)
    slo_ms: int = Field(..., ge=1)
    meta: Dict[str, Any] = Field(default_factory=dict)


def create_app(cfg: Dict[str, Any]) -> FastAPI:
    app = FastAPI(title="moe-priority-serving")
    engine = MoEPriorityEngine(cfg)

    @app.on_event("startup")
    async def _startup() -> None:
        await engine.start()

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        await engine.stop()

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {"status": "ok", "variant_name": engine.variant_name, "dispatch_policy": str(engine.scheduler.cfg.dispatch_policy), "reroute_policy": "none" if not engine.router.enable_load_aware else str(engine.router.reroute_policy)}

    @app.get("/stats")
    async def stats() -> Dict[str, Any]:
        return engine.get_stats()

    @app.post("/admin/reset")
    async def reset() -> Dict[str, Any]:
        await engine.reset()
        return {"status": "reset"}

    @app.post("/generate")
    async def generate(req: GenerateRequest):
        try:
            rs = await engine.submit_request(
                request_id=req.request_id,
                prompt=req.prompt,
                meta=req.meta,
                max_new_tokens=req.max_new_tokens,
                slo_ms=req.slo_ms,
                y_true=req.meta.get("y_true"),
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        async def token_stream():
            while True:
                ev = await rs.output_queue.get()
                if ev is None:
                    break
                yield json.dumps(ev, ensure_ascii=False) + "\n"

        headers = {
            "X-Priority-Level": str(rs.priority_level),
            "X-Priority-Score": f"{rs.priority_score:.6f}",
            "X-Criticality-Label": str(rs.criticality_label),
            "X-Criticality-Prior": f"{rs.criticality_prior:.6f}",
            "X-Priority-Uncertainty": f"{rs.priority_uncertainty:.6f}",
            "X-Input-Tokens-Est": str(rs.input_tokens_est),
            "X-Variant": str(engine.variant_name),
            "X-Submit-Time-Ms-Sim": f"{rs.submit_time_ms:.3f}",
        }
        return StreamingResponse(token_stream(), media_type="application/jsonl", headers=headers)

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    host = cfg.get("server", {}).get("host", "0.0.0.0")
    port = int(cfg.get("server", {}).get("port", 8000))
    log_level = cfg.get("server", {}).get("log_level", "info")

    app = create_app(cfg)
    uvicorn.run(app, host=host, port=port, log_level=log_level)


if __name__ == "__main__":
    main()
