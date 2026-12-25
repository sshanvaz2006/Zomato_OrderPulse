"""Streaming fallback for the preliminary resolution API."""

from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from orderpulse.api.resolution import ResolveRequest, resolve

router = APIRouter()


@router.post(
    "/v1/agent/resolve/stream",
    responses={503: {"description": "Resolution service is unavailable."}},
)
async def resolve_stream(request: ResolveRequest) -> StreamingResponse:
    """Stream one unavailable fallback event; no action is executed."""
    fallback = await resolve(request)

    async def events() -> AsyncIterator[str]:
        """Yield one server-sent event containing the fallback."""
        yield f"event: fallback\ndata: {fallback.model_dump_json()}\n\n"

    return StreamingResponse(
        events(),
        status_code=503,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store"},
    )
