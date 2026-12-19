"""Web server for the digit pad.

Run from the repo root: python -m uvicorn ink_reader.app:app --port 8080
"""
import os

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ink_reader import reader

HERE = os.path.dirname(__file__)

# one picture at a time is fast enough on the CPU
the_reader = reader.Reader()
the_reader.load_state_dict(torch.load(reader.SAVE_TO, map_location="cpu"))
the_reader.eval()

app = FastAPI(title="Digit pad")


class Drawing(BaseModel):
    side: int
    ink: list[float]


@app.get("/")
def page():
    return FileResponse(os.path.join(HERE, "pad.html"))


@app.post("/guess")
def guess(drawing: Drawing):
    if drawing.side < 8 or drawing.side > 400 or len(drawing.ink) != drawing.side ** 2:
        raise HTTPException(400, "ink must hold side x side numbers")
    ink = np.clip(np.array(drawing.ink).reshape(drawing.side, drawing.side), 0, 1)

    picture = reader.prepare(ink)
    with torch.no_grad():
        scores = the_reader(torch.tensor(picture, dtype=torch.float32).reshape(1, 1, 28, 28))
    chances = torch.softmax(scores, dim=1)[0].tolist()

    return {"guess": int(np.argmax(chances)), "chances": chances,
            "picture": picture.round(3).reshape(-1).tolist()}
