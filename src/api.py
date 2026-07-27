import os
from typing import Any, Iterator, Optional
from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field
from sse_starlette import EventSourceResponse
from functools import reduce
from langchain_core.messages.human import HumanMessage

from qwshen.common.logging import RagLogger
from qwshen.common.chat_history import ConversationHistory
from qwshen.service.service import ServiceOperator
from qwshen.launcher import Launcher

CTX_API_VERSION: str = "1.0.0"
CTX_API_TOKEN: str = "ctx-api-token"
CTX_API_PORT: str = "CTX_API_PORT"

CTX_COMPLETION_PATH: str = "CTX_COMPLETION_PATH"
CTX_SEARCH_PATH: str = "CTX_SEARCH_PATH"
CTX_HISTORY_PATH: str = "CTX_HISTORY_PATH"

class CompletionRequest(BaseModel):
    user_query: str = Field(..., min_length=1, description="The user's question to answer using retrieved context")

class SearchRequest(BaseModel):
    user_query: str = Field(..., min_length=1, description="The query to run similarity search for")
    search_kwargs: dict[str, Any] = Field(default_factory=dict, description="Additional retriever search kwargs, e.g. {\"k\": 30}")
    output_column: Optional[str] = Field(default=None, description="Metadata field to return instead of the raw page content")

class CompletionResponse(BaseModel):
    answer: str = Field(..., description="The full generated answer, consolidated after generation completes")

class SearchResponse(BaseModel):
    results: list[str] = Field(..., description="Matched chunk text (or metadata values if output_column was set), one per retrieved document")

class HistoryMessage(BaseModel):
    role: str = Field(..., description="Either 'human' or 'ai'")
    content: str = Field(..., description="The message content")

class HistoryResponse(BaseModel):
    messages: list[HistoryMessage] = Field(..., description="The conversation transcript, oldest first")

#
# The ContextAPI class responds user-queries for text generation and similarity search. The chat/search methods will return an iterator of string, which will be used for streaming response back to user.
class ContextAPI(FastAPI):
    def __init__(self, title: str, version: str, description: str):
        super().__init__(title=title, version=version, description=description)

        tokenServices = ContextAPI._init_setup()
        self._context_services = {}
        self._search_services = {}
        tokens = []
        for token, service in tokenServices:
            if ServiceOperator.is_context_service(service):
                self._context_services[token] = service
            elif ServiceOperator.is_search_service(service):
                self._search_services[token] = service
            tokens.append(token)
        self._api_tokens = set(tokens)

    def completion(self, api_token: str, session_id: str, pay_load: dict) -> Iterator[str]:
        try:
            user_query, _, _ = self._verify(pay_load)
            context_service = self._context_services.get(api_token, None)
            if context_service is None:
                RagLogger.logger().error(f"Context-Service not authroized - {session_id}")
                raise HTTPException(401, f"Context-Service not authroized - {session_id}")
            
            RagLogger.logger().debug(f"user-query for completion [{context_service.get_name()}] received: {user_query} from {session_id}")
            for message in context_service.process(user_query, kwargs={"session_id": session_id}):
                yield message.content if message is not None else ""
            RagLogger.logger().info(f"user-query for completion [{context_service.get_name()}] done: {user_query}")
        except Exception as e:
            RagLogger.logger().error(str(e))
            raise HTTPException(500, "Server internal error")

    def search(self, api_token: str, pay_load: dict) -> Iterator[str]:
        try:
            user_query, search_kwargs, output_column = self._verify(pay_load)

            search_service = self._search_services.get(api_token, None)
            if search_service is None:
                RagLogger.logger().error(f"Search service not authroized")
                raise HTTPException(401, f"Search service not authorized")
            
            RagLogger.logger().debug(f"user-query for search [{search_service.get_name()}] received: {user_query}")
            for message in search_service.process(user_query, search_kwargs):
                yield (message.metadata.get(output_column, "") if output_column is not None else message.page_content) if message is not None else ""
            RagLogger.logger().debug(f"user-query for search [{search_service.get_name()}] done: {user_query}")
        except Exception as e:
            RagLogger.logger().error(str(e))
            raise HTTPException(500, "Server error")

    def history(self, api_token: str, session_id: str) -> Iterator[str]:
        try:
            context_service = self._context_services.get(api_token, None)
            if context_service is None:
                RagLogger.logger().error(f"Context-Service not authroized - {session_id}")
                raise HTTPException(401, f"Context-Service not authroized - {session_id}")

            context_service.launch_chat_history(session_id)

            RagLogger.logger().debug(f"fetching conversation history for {session_id}")
            for message in ConversationHistory.get_messages(session_id=session_id):
                yield "^~@^HM" if isinstance(message, HumanMessage) else "^~@^AM"
                yield message.content
            RagLogger.logger().debug(f"fetching conversation history for {session_id} done")    
        except Exception as e:
            RagLogger.logger().error(str(e))
            raise HTTPException(500, "Server error")

    def authenticate(self, api_token: Optional[str], sid: Optional[str] = None):
        if api_token is None or api_token not in self._api_tokens:
            RagLogger.logger().error(f"No api-token provided or api-token invalid")
            raise HTTPException(401, "No api-token provided")
        return (api_token, sid)

    def _verify(self, pay_load: dict) -> tuple[str, str]:
        user_query: str = pay_load.get("user_query", None)
        if user_query is None or len(user_query) <= 0:
            RagLogger.logger().error("No user-query provided")
            raise HTTPException(401, "No user-query provided")
        return user_query, pay_load.get("search_kwargs", {}), pay_load.get("output_column", None)
    
    @staticmethod
    def _init_setup():
        indexers, services = Launcher.start()
        if reduce(lambda x, y: x or y, [indexer.index_scheduled() for indexer in indexers], False):
            RagLogger.logger().info("Indexing scheduled.")

        tokenServices = []
        for service in services:
            for token in service[1]:
                tokenServices.append((token, service[0]))
        return tokenServices

    @staticmethod
    def getApiPort():
        return int(os.environ.get(CTX_API_PORT, "8000"))
    @staticmethod
    def getCompletionPath():
        return os.environ.get(CTX_COMPLETION_PATH, "/completion")
    @staticmethod
    def getSearchPath():
        return os.environ.get(CTX_SEARCH_PATH, "/search")
    @staticmethod
    def getHistoryPath():
        return os.environ.get("CTX_HISTORY_PATH", "/history")

# create context-api object
ctxApi = ContextAPI(title="Context API Service", version=CTX_API_VERSION, description="Context API service for chat-completion/similarity-search")

STREAM_DESCRIPTION = "If true (default), stream the response as SSE. If false, wait for completion and return one consolidated JSON response (useful for Swagger's \"Try it out\" or simple non-streaming clients)."

@ctxApi.post(
    ContextAPI.getCompletionPath(),
    summary="Chat completion",
    description="Answers a user query using retrieved context and a chat model.",
    tags=["completion"],
    response_model=CompletionResponse
)
async def completion(
    body: CompletionRequest,
    sid: str = Query(..., description="Session ID (UUID) identifying the conversation"),
    stream: bool = Query(default=True, description=STREAM_DESCRIPTION),
    ctx_api_token: Optional[str] = Header(default=None, alias=CTX_API_TOKEN, description="API access token issued for a configured service")
):
    api_token, session_id = ctxApi.authenticate(ctx_api_token, sid)
    if api_token not in ctxApi._context_services:
        raise HTTPException(401, "Context service not authroized")
    if stream:
        return EventSourceResponse(ctxApi.completion(api_token, session_id, body.model_dump()), media_type="text/event-stream")
    answer = "".join(ctxApi.completion(api_token, session_id, body.model_dump()))
    return CompletionResponse(answer=answer)

@ctxApi.post(
    ContextAPI.getSearchPath(),
    summary="Similarity search",
    description="Runs a similarity search against a configured retrieval and returns matching documents (or a metadata column).",
    tags=["search"],
    response_model=SearchResponse
)
async def search(
    body: SearchRequest,
    sid: Optional[str] = Query(default=None, description="Optional session ID (UUID)"),
    stream: bool = Query(default=True, description=STREAM_DESCRIPTION),
    ctx_api_token: Optional[str] = Header(default=None, alias=CTX_API_TOKEN, description="API access token issued for a configured service")
):
    api_token, _ = ctxApi.authenticate(ctx_api_token, sid)
    if api_token not in ctxApi._search_services:
        raise HTTPException(401, "Search service not authroized")
    if stream:
        return EventSourceResponse(ctxApi.search(api_token, body.model_dump()), media_type="text/event-stream")
    return SearchResponse(results=list(ctxApi.search(api_token, body.model_dump())))

@ctxApi.get(
    ContextAPI.getHistoryPath(),
    summary="Conversation history",
    description="Returns the chat history for a session, marking each message as human or AI.",
    tags=["history"],
    response_model=HistoryResponse
)
async def history(
    sid: str = Query(..., description="Session ID (UUID) identifying the conversation"),
    stream: bool = Query(default=True, description=STREAM_DESCRIPTION),
    ctx_api_token: Optional[str] = Header(default=None, alias=CTX_API_TOKEN, description="API access token issued for a configured service")
):
    api_token, session_id = ctxApi.authenticate(ctx_api_token, sid)
    if api_token not in ctxApi._context_services:
        raise HTTPException(401, "Context service not authroized")
    if stream:
        return EventSourceResponse(ctxApi.history(api_token, session_id), media_type="text/event-stream")
    items = list(ctxApi.history(api_token, session_id))
    messages = [
        HistoryMessage(role="human" if items[i] == "^~@^HM" else "ai", content=items[i + 1])
        for i in range(0, len(items), 2)
    ]
    return HistoryResponse(messages=messages)

if __name__ == "__main__":
    ssl_cert = os.environ.get("RAG_API_SSL_CERT", None)
    ssl_key = os.environ.get("RAG_API_SSL_KEY", None)

    import uvicorn
    if ssl_cert is not None and ssl_key is not None:
        RagLogger.logger().info("ContextAPI is running with TLS")
        ssl_key_pwd = os.environ.get("RAG_API_SSL_KEY_PWD", None)
        if ssl_key_pwd is None:
            uvicorn.run(ctxApi, host="0.0.0.0", port=ContextAPI.getApiPort(), ssl_certfile=ssl_cert, ssl_keyfile=ssl_key) 
        else:
            uvicorn.run(ctxApi, host="0.0.0.0", port=ContextAPI.getApiPort(), ssl_certfile=ssl_cert, ssl_keyfile=ssl_key, ssl_keyfile_password=ssl_key_pwd) 
    else:
        RagLogger.logger().info("Cert is not provided. ContextAPI is running without TLS")
        uvicorn.run(ctxApi, host="0.0.0.0", port=ContextAPI.getApiPort()) 
