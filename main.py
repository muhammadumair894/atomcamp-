"""Run locally:  python main.py   →  http://localhost:7860"""

import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "api.index:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "7860")),
        reload=os.getenv("RELOAD") == "1",
    )
