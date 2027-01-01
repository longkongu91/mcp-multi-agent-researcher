from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class JSONRPCRequest(BaseModel):
    jsonrpc: str = "2.0"
    id: str | int | None = None
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


class JSONRPCError(BaseModel):
    code: int
    message: str
    data: Any | None = None


class JSONRPCResponse(BaseModel):
    jsonrpc: str = "2.0"
    id: str | int | None = None
    result: Any | None = None
    error: JSONRPCError | None = None


class MCPToolSpec(BaseModel):
    name: str
    description: str
    inputSchema: dict[str, Any]


class MCPResourceSpec(BaseModel):
    uri: str
    name: str
    description: str
    mimeType: str = "application/json"
