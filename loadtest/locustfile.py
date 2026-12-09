"""Load test for InsureAssist: 20 virtual users asking questions about one policy.

Needs only Locust and the standard library. Run it against the mock-model API
(see docs/loadtest.md) so no provider quota is used.
"""
import json
import os
import random

import requests
from locust import HttpUser, between, events, task

API_KEY = os.environ.get("API_KEY", "")
# Pairs of paraphrases: the second wording of each pair can be served from the semantic cache.
QUESTIONS = [
    "What is the waiting period for pre-existing diseases?",
    "How long is the wait before pre-existing conditions are covered?",
    "Is maternity treatment covered?",
    "Does the policy pay for maternity?",
    "What is excluded from cover?",
    "Which things does the policy not pay for?",
    "Is hospitalisation abroad covered?",
    "Does the policy cover treatment in another country?",
    "What is the sum insured?",
    "How much cover does the policy provide?",
    "Is dental treatment covered?",
    "Will the policy pay for dental work?",
]
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}


def find_ready_document_id(host: str) -> str:
    """Return DOCUMENT_ID, or the newest document that has finished ingestion."""
    if os.environ.get("DOCUMENT_ID"):
        return os.environ["DOCUMENT_ID"]
    response = requests.get(f"{host}/documents", headers=HEADERS, timeout=10)
    response.raise_for_status()
    for document in response.json():
        if document["status"] == "ready":
            return document["document_id"]
    raise RuntimeError("No ready document. Upload a policy and wait until it is ready.")


class PolicyAsker(HttpUser):
    """Mostly asks questions, sometimes lists documents or checks health."""

    wait_time = between(1, 3)

    def on_start(self) -> None:
        """Pick the document to ask about."""
        self.document_id = find_ready_document_id(self.host)

    @task(6)
    def ask_question(self) -> None:
        """Ask one question and read the whole streamed answer."""
        body = {"document_id": self.document_id, "question": random.choice(QUESTIONS)}
        with self.client.post(
            "/chat", json=body, headers=HEADERS, name="/chat", catch_response=True
        ) as response:
            if response.status_code != 200:
                response.failure(f"status {response.status_code}")
            elif "event: error" in response.text:
                response.failure("error event in the stream")
            elif "event: done" not in response.text:
                response.failure("stream ended without done")

    @task(2)
    def list_documents(self) -> None:
        """Open the document list."""
        self.client.get("/documents?limit=20", headers=HEADERS, name="/documents")

    @task(1)
    def check_health(self) -> None:
        """Ask the health endpoint, which needs no key."""
        self.client.get("/health", name="/health")


@events.test_stop.add_listener
def report_cache_effect(environment, **_: object) -> None:
    """Print how many chat requests needed the (pretend) model, and so the cache hit rate."""
    chat = environment.stats.get("/chat", "POST")
    try:
        stats = requests.get(
            f"{environment.host}/loadtest/stats", headers=HEADERS, timeout=10
        ).json()
    except (requests.RequestException, json.JSONDecodeError):
        print("Could not read /loadtest/stats: is the API running loadtest.mock_app?")
        return
    answered = chat.num_requests - chat.num_failures
    misses = stats["model"]
    hit_rate = 1 - misses / answered if answered else 0.0
    print(f"chat answered: {answered}, model calls: {misses}, cache hit rate: {hit_rate:.0%}")
