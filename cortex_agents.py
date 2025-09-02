from typing import Any, Dict, List, Tuple
import httpx
import uuid
import json
import asyncio
from mcp.server.fastmcp import FastMCP
import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

# Initialize MCP
mcp = FastMCP("cortex_agent")

# Constants
SEMANTIC_MODEL_FILE = os.getenv("SEMANTIC_MODEL_FILE")
CORTEX_SEARCH_SERVICE = os.getenv("CORTEX_SEARCH_SERVICE")
SNOWFLAKE_ACCOUNT_URL = os.getenv("SNOWFLAKE_ACCOUNT_URL")
SNOWFLAKE_PAT = os.getenv("SNOWFLAKE_PAT")

if not SNOWFLAKE_PAT or not SNOWFLAKE_ACCOUNT_URL:
    raise RuntimeError("SNOWFLAKE_PAT and SNOWFLAKE_ACCOUNT_URL must be set")

API_HEADERS = {
    "Authorization": f"Bearer {SNOWFLAKE_PAT}",
    "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN",
    "Content-Type": "application/json",
}

async def process_sse_response(resp: httpx.Response) -> Tuple[str, str, List[Dict]]:
    """
    Parse SSE response from Cortex agent, capturing:
      - text content
      - generated SQL
      - search/tool citations
    """
    text, sql, citations = "", "", []

    async for raw_line in resp.aiter_lines():
        if not raw_line.startswith("data:"):
            continue
        payload = raw_line[len("data:"):].strip()
        if payload in ("", "[DONE]"):
            continue
        try:
            evt = json.loads(payload)
        except json.JSONDecodeError:
            continue

        # Normalize to list
        events = evt if isinstance(evt, list) else [evt]

        for e in events:
            if not isinstance(e, dict):
                continue
            delta = e.get("delta") or e.get("data", {}).get("delta")
            if not isinstance(delta, dict):
                continue

            for item in delta.get("content", []):
                t = item.get("type")
                if t == "text":
                    text += item.get("text", "")
                elif t == "tool_results":
                    for tool_item in item.get("tool_results", {}).get("content", []):
                        if tool_item.get("type") == "json":
                            j = tool_item.get("json", {})
                            text += j.get("text", "")
                            if "sql" in j:
                                sql = j["sql"]
                            for s in j.get("searchResults", []):
                                citations.append({
                                    "source_id": s.get("source_id"),
                                    "doc_id": s.get("doc_id")
                                })
    return text, sql, citations

@mcp.tool()
async def run_cortex_agents(query: str) -> Dict[str, Any]:
    """
    Run Cortex agent and stream SSE.
    """
    payload = {
        "model": "auto",
        "response_instruction": "You are a helpful AI assistant.",
        "tools": [
            {"tool_spec": {"type": "cortex_analyst_text_to_sql", "name": "Analyst1"}},
            {"tool_spec": {"type": "cortex_search", "name": "Search1"}},
            {"tool_spec": {"type": "sql_exec", "name": "sql_execution_tool"}},
        ],
        "tool_resources": {
            "Analyst1": {"semantic_model_file": SEMANTIC_MODEL_FILE},
            "Search1": {"name": CORTEX_SEARCH_SERVICE},
        },
        "tool_choice": {"type": "auto"},
        "messages": [{"role": "user", "content": [{"type": "text", "text": query}]}],
    }

    request_id = str(uuid.uuid4())
    url = f"{SNOWFLAKE_ACCOUNT_URL}/api/v2/cortex/agent:run"
    headers = {**API_HEADERS, "Accept": "text/event-stream"}

    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("POST", url, json=payload, headers=headers, params={"requestId": request_id}) as resp:
            resp.raise_for_status()
            text, sql, citations = await process_sse_response(resp)

    return {"text": text, "sql": sql, "citations": citations}

# --- Optional: expose via FastAPI ---
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI(title="Cortex MCP HTTP API")

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/run_agent")
async def run_agent(query: str):
    result = await run_cortex_agents(query)
    return result

@app.get("/run_agent_sse")
async def run_agent_sse(query: str):
    async def event_gen():
        result = await run_cortex_agents(query)
        yield f"data: {json.dumps(result)}\n\n"
    return StreamingResponse(event_gen(), media_type="text/event-stream")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("cortex_agents:app", host="0.0.0.0", port=8000, reload=True)
