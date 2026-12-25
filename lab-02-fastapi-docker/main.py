import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

root = Path(__file__).parent
example = json.loads((root / "example.json").read_text())
Number = Annotated[float, Field(ge=-3.4e38, le=3.4e38)]


class AvitoRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid",
                              json_schema_extra={"example": example})
    category_id: int = Field(ge=0, le=16777216,
                             description="Код категории")
    features: list[Number] = Field(
        min_length=63, max_length=63,
        description="От f1 до rate_trend в порядке schema.json")


class AvitoResponse(BaseModel):
    score: float = Field(allow_inf_nan=False,
                         description="Оценка для сортировки по убыванию")
    model_status: Literal["ready"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(root / "ranker.onnx"), options,
        providers=["CPUExecutionProvider"])
    x = session.get_inputs()[0]
    if x.shape[-1] != 64 or x.type != "tensor(float)":
        raise RuntimeError("Expected float32[N,64]")
    app.state.session = session
    app.state.input_name = x.name
    logging.getLogger("uvicorn.error").info("ONNX ready: %s", x.shape)
    try:
        yield
    finally:
        del app.state.session


app = FastAPI(title="Avito CatBoost", version="1.0", lifespan=lifespan)


@app.post("/v1/predict", response_model=AvitoResponse)
def predict(data: AvitoRequest, request: Request):
    state = request.app.state
    row = np.array([[data.category_id, *data.features]], np.float32)
    result = state.session.run(None, {state.input_name: row})
    return AvitoResponse(score=result[0].item(), model_status="ready")
