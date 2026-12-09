"""The API with a pretend language model, for load tests.

Run it instead of app.main:  uvicorn loadtest.mock_app:app
Everything else is real: auth, rate limits, the semantic cache, embedding, search, reranking
and the database. Only the model call is replaced, so the numbers show what our own code costs
and no provider quota is spent. It lives outside app/ so production code has no test switch
that could be turned on by mistake.
"""
from app.llm import gateway
from app.main import create_app
from loadtest import pretend_model

gateway.stream_reply = pretend_model.pretend_model
app = create_app()
# Behind the same API key as everything else: no unprotected route, even for a test helper.
app.include_router(pretend_model.stats_router)
