"""Describes a traffic-sign photo with an OpenAI vision model.

Runs on a laptop: the JetBot image is stuck on Python 3.6, which the OpenAI SDK
does not support.
"""

import base64
import os
from functools import lru_cache

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from openai import OpenAI, OpenAIError

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_IMAGE_BYTES = 2 * 1024 * 1024
# "What is the boxed traffic sign in this photo? Just give the answer."
PROMPT = "照片內框起來的號誌是什麼，直接跟我講答案就好?"

app = FastAPI(title="JetBot scene server")


@lru_cache
def get_client() -> OpenAI:
    return OpenAI()  # reads OPENAI_API_KEY


# A plain `def`: FastAPI runs it in a thread, so the blocking SDK call does not
# stall the event loop.
@app.post("/describe")
def describe(
    file: UploadFile = File(...), client: OpenAI = Depends(get_client)
) -> dict:
    image = file.file.read(MAX_IMAGE_BYTES + 1)
    if len(image) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image is larger than 2 MB")

    encoded = base64.b64encode(image).decode("ascii")
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                        },
                    ],
                }
            ],
        )
    except OpenAIError as error:
        raise HTTPException(502, "The vision model request failed") from error
    return {"description": response.choices[0].message.content}
