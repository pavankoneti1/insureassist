"""InsureAssist chat screen.  Run:  docker compose up ui"""
import httpx
import streamlit as st

from app.core.config import get_settings
from ui import api_client
from ui.formatting import (
    clause_title,
    decision_label,
    escape_markdown,
    source_title,
    status_label,
    tool_call_line,
)

MAX_QUESTION_CHARACTERS = 1000
MAX_INCIDENT_CHARACTERS = 3000
ASK_MODE = "Ask questions"
CLAIM_MODE = "Check a claim"
INCOMPLETE_NOTE = "This answer is incomplete. Do not rely on it."


@st.cache_resource
def get_client() -> httpx.Client:
    """One HTTP client, reused across screen refreshes."""
    settings = get_settings()
    api_key = settings.api_key.get_secret_value() if settings.api_key else None
    return api_client.create_client(settings.api_url, api_key)


def show_upload(client: httpx.Client) -> None:
    """Let the user add a policy PDF."""
    uploaded = st.file_uploader("Add a policy (PDF, up to 10 MB)", type="pdf")
    # Not "Upload": the file box above already has a button with that name.
    if st.button("Add policy", disabled=uploaded is None, width="stretch"):
        try:
            with st.spinner("Uploading..."):
                document, is_new = api_client.upload_document(
                    client, uploaded.name, uploaded.getvalue()
                )
        except api_client.ApiError as error:
            st.error(escape_markdown(str(error)))
            return
        note = "Uploaded. It is being processed." if is_new else "This file was already uploaded."
        st.success(f"{note} Status: {status_label(document['status'])}")


def show_documents(documents: list[dict]) -> None:
    """List every policy with its status."""
    for document in documents:
        st.markdown(
            f"{status_label(document['status'])} · {escape_markdown(document['filename'])}"
        )
        if document["error_message"]:
            st.caption(escape_markdown(document["error_message"]))


def choose_document(documents: list[dict]) -> dict | None:
    """Pick which ready policy to ask about."""
    ready = {d["document_id"]: d for d in documents if d["status"] == "ready"}
    if not ready:
        return None
    chosen = st.selectbox(
        "Ask about", options=list(ready), format_func=lambda key: ready[key]["filename"]
    )
    return ready[chosen]


def show_message(message: dict) -> None:
    """Draw one chat message with its sources and notices."""
    with st.chat_message(message["role"]):
        if message["text"]:
            st.markdown(escape_markdown(message["text"]))
        for citation in message.get("citations", []):
            with st.expander(escape_markdown(source_title(citation))):
                if citation["section_heading"]:
                    st.caption(escape_markdown(citation["section_heading"]))
                st.text(citation["content"])
        if message.get("warning"):
            st.warning(message["warning"])
        if message.get("error"):
            st.error(escape_markdown(message["error"]))


def receive_answer(
    client: httpx.Client, document_id: str, question: str, placeholder: object
) -> dict:
    """Stream one answer into the placeholder and return the finished message."""
    answer = {"role": "assistant", "text": ""}
    try:
        for name, data in api_client.stream_chat(
            client, document_id, question, st.session_state.sessions.get(document_id)
        ):
            if name == "session":
                st.session_state.sessions[document_id] = data["session_id"]
            elif name == "token":
                answer["text"] += data["text"]
                placeholder.markdown(escape_markdown(answer["text"]))
            elif name == "sources":
                answer["citations"] = data["citations"]
                answer["warning"] = data["warning"]
            elif name == "error":
                note = f" {INCOMPLETE_NOTE}" if data["incomplete"] else ""
                answer["error"] = f"{data['message']}{note} (Reference: {data['request_id']})"
    except api_client.ApiError as error:
        note = f" {INCOMPLETE_NOTE}" if answer["text"] else ""
        answer["error"] = f"{error}{note}"
    return answer


def show_chat(client: httpx.Client, document: dict) -> None:
    """The conversation about one policy."""
    document_id = document["document_id"]
    messages = st.session_state.chats.setdefault(document_id, [])
    if messages and st.button("New conversation"):
        messages.clear()
        st.session_state.sessions.pop(document_id, None)
    hint = st.empty()
    if not messages:
        hint.info("Ask a question, for example: What is the waiting period for existing diseases?")
    for message in messages:
        show_message(message)

    if question := st.chat_input("Ask about this policy", max_chars=MAX_QUESTION_CHARACTERS):
        hint.empty()
        messages.append({"role": "user", "text": question})
        show_message(messages[-1])
        with st.chat_message("assistant"):
            placeholder = st.empty()
            placeholder.markdown("Searching the policy…")
            messages.append(receive_answer(client, document_id, question, placeholder))
        # Redraw so the finished answer appears with its sources.
        st.rerun()


def show_triage_result(result: dict) -> None:
    """Draw the agent's first opinion, the clauses it relied on and how it checked."""
    # Words as well as colour, and the same wording as the label.
    announce = {"likely_covered": st.success, "not_covered": st.error}.get(
        result["decision"], st.warning
    )
    announce(decision_label(result["decision"]))
    st.markdown(escape_markdown(result["reasoning"]))
    if result["warning"]:
        st.warning(escape_markdown(result["warning"]))
    if result["cited_clauses"]:
        st.markdown("**Clauses relied on**")
        for clause in result["cited_clauses"]:
            with st.expander(escape_markdown(clause_title(clause))):
                st.text(clause["text"])
    with st.expander("How the agent checked"):
        for call in result["tool_calls"]:
            st.text(tool_call_line(call))
        st.caption(f"Steps used: {result['steps_used']}")
    st.caption("A first opinion to help a claims officer. It is not a decision on the claim.")


def show_claim_check(client: httpx.Client, document: dict) -> None:
    """Describe an incident and get the agent's first opinion on it."""
    document_id = document["document_id"]
    incident = st.text_area(
        "Describe what happened",
        max_chars=MAX_INCIDENT_CHARACTERS,
        height=160,
        placeholder="For example: My policy is 30 months old and I need cataract surgery.",
        help="Say what happened and how long the policy has been in force.",
        key=f"incident-{document_id}",
    )
    # Not disabled while empty: a text box only hands over its text when it loses focus, so a
    # disabled button could swallow a phone user's first tap.
    if st.button("Check claim", width="stretch"):
        if not incident.strip():
            st.warning("Describe the incident first.")
        else:
            try:
                with st.spinner("Checking the policy… this can take up to a minute."):
                    result = api_client.triage_claim(client, document_id, incident)
            except api_client.ApiError as error:
                st.session_state.claims.pop(document_id, None)
                st.error(escape_markdown(str(error)))
            else:
                st.session_state.claims[document_id] = result
    if result := st.session_state.claims.get(document_id):
        show_triage_result(result)


def main() -> None:
    """Draw the whole screen."""
    st.set_page_config(page_title="InsureAssist", page_icon="🛡️")
    st.session_state.setdefault("chats", {})
    st.session_state.setdefault("sessions", {})
    st.session_state.setdefault("claims", {})
    client = get_client()

    st.title("InsureAssist")
    st.caption(
        "Answers are generated from the policy you choose. Check the cited pages, and do not "
        "type personal details."
    )
    with st.sidebar:
        st.header("Policies")
        show_upload(client)
        st.button("Refresh status", width="stretch")

    try:
        documents = api_client.list_documents(client)
    except api_client.ApiError as error:
        st.error(escape_markdown(str(error)))
        return

    with st.sidebar:
        show_documents(documents)
    document = choose_document(documents)
    if document is None:
        st.info(
            "No policy is ready yet. Upload a PDF from the sidebar (the » button on phones), "
            "then press Refresh status."
        )
        return
    mode = st.radio(
        "What do you want to do?",
        [ASK_MODE, CLAIM_MODE],
        horizontal=True,
        label_visibility="collapsed",
    )
    if mode == CLAIM_MODE:
        show_claim_check(client, document)
    else:
        show_chat(client, document)


if __name__ == "__main__":
    main()
