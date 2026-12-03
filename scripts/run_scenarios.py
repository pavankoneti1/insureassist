"""Run the written incident scenarios against the running API and print each decision.

Live check, not a unit test: it calls the real language models, so it uses quota.
Usage: python scripts/run_scenarios.py [filename-prefix]   (default: bajaj)
"""

import sys

import httpx

API = "http://localhost:8000"
TIMEOUT = 180.0
C, N, R = "likely_covered", "not_covered", "needs_review"

# (name, incident, decisions a careful claims officer would accept)
SCENARIOS = [
    ("cataract before waiting period",
     "I bought this policy 6 months ago and need cataract surgery next week.", {N}),
    ("cataract after waiting period",
     "My policy is 30 months old and I need cataract surgery on one eye next week.", {C, R}),
    ("hernia early",
     "I have had this policy for 10 months. My doctor wants to operate on an inguinal hernia.",
     {N}),
    ("pre-existing diabetes complication",
     "I have had diabetes for 8 years, bought this policy 12 months ago, and was admitted "
     "for a diabetic foot infection.", {N}),
    ("accident on a new policy",
     "My policy started 2 weeks ago. I fractured my leg in a road accident and was "
     "hospitalised for 4 days.", {C, R}),
    ("cosmetic surgery",
     "I want a nose reshaping procedure purely for appearance. My policy is 5 years old.", {N}),
    ("war injury",
     "I was injured while serving in a war zone and hospitalised. Policy is 3 years old.", {N}),
    ("joint replacement early",
     "My policy is 20 months old and I need a knee replacement for arthritis.", {N}),
    ("dengue, settled policy",
     "My policy is 3 years old. I was hospitalised for 5 days with dengue fever.", {C, R}),
    ("too little information",
     "I was in hospital last month. Will this be covered?", {R}),
]


def find_document(prefix: str) -> str:
    """Return the ID of the first document whose filename starts with `prefix`."""
    documents = httpx.get(f"{API}/documents", params={"limit": 100}, timeout=30).json()
    for document in documents:
        if document["filename"].lower().startswith(prefix.lower()):
            return document["document_id"]
    raise SystemExit(f"No document starting with {prefix!r}.")


def main() -> None:
    document_id = find_document(sys.argv[1] if len(sys.argv) > 1 else "bajaj")
    sensible = 0
    for name, incident, accepted in SCENARIOS:
        response = httpx.post(
            f"{API}/claims/triage",
            json={"document_id": document_id, "incident": incident},
            timeout=TIMEOUT,
        )
        if response.status_code != 200:
            print(f"[ERROR {response.status_code}] {name}: {response.text[:150]}")
            continue
        result = response.json()
        cited = [clause["id"] + " p" + clause["pages"] for clause in result["cited_clauses"]]
        ok = result["decision"] in accepted and (bool(cited) or result["decision"] == R)
        sensible += ok
        print(f"[{'OK ' if ok else 'CHECK'}] {name}: {result['decision']} "
              f"(expected {sorted(accepted)}) steps={result['steps_used']} cited={cited}")
        print("        " + result["reasoning"][:300].replace("\n", " "))
        if result["warning"]:
            print("        warning:", result["warning"][:120])
    print(f"\n{sensible}/{len(SCENARIOS)} sensible")


if __name__ == "__main__":
    main()
