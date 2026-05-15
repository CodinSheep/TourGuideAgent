"""FastAPI web server exposing the museum tour guide agent over SSE."""

import json
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Ensure src/ is importable regardless of how the module is invoked.
_src_dir = Path(__file__).resolve().parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse

from config import ASSETS_DIR, MEM_DIR
from my_agent import create_agent

agent = None
PATH_OUTPUT = MEM_DIR / 'search_path_result.png'


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    logging.info('Initializing agent...')
    agent = create_agent()
    agent.memory.add({'role': 'system', 'content': agent.assemble_sys_prompt()})
    logging.info('Agent ready.')
    yield


app = FastAPI(lifespan=lifespan)


def event_stream(message: str):
    """Sync generator that yields SSE-formatted strings from agent events."""
    if agent is None:
        yield f"event: error\ndata: {json.dumps({'error': 'Agent not initialized'})}\n\n"
        return

    try:
        for event in agent.process_message(message):
            yield (
                f"event: {event['type']}\n"
                f"data: {json.dumps(event['data'], ensure_ascii=False)}\n\n"
            )
    except GeneratorExit:
        pass
    except Exception:
        logging.exception('Unhandled error in event stream')
        yield (
            "event: error\ndata: "
            + json.dumps({'error': 'Internal server error'})
            + "\n\n"
        )


@app.post("/chat/stream")
async def chat_stream(request: Request):
    body = await request.json()
    message = body.get("message", "")
    if not message:
        return StreamingResponse(
            iter([f"event: error\ndata: {json.dumps({'error': 'Empty message'})}\n\n"]),
            media_type="text/event-stream",
        )

    return StreamingResponse(
        event_stream(message),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/path-image")
async def path_image():
    if PATH_OUTPUT.exists():
        return FileResponse(str(PATH_OUTPUT), media_type="image/png")
    return {"error": "No path image available"}


@app.get("/")
async def root():
    return FileResponse(str(ASSETS_DIR / "web" / "index.html"))


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
