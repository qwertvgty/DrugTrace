from __future__ import annotations

import json
import os

import httpx
import streamlit as st

API_URL = os.getenv("DRUGTRACE_API_URL", "http://localhost:8000")

st.set_page_config(page_title="DrugTrace", page_icon="🧬", layout="wide")
st.title("DrugTrace")
st.caption("Auditable drug-intelligence workflow · research use only")

with st.form("new-run"):
    query = st.text_input("Disease or target", placeholder="KRAS G12C")
    submitted = st.form_submit_button("Start research run")
    if submitted and query.strip():
        response = httpx.post(
            f"{API_URL}/v1/runs",
            json={"query": query.strip(), "query_type": "auto", "cache_mode": "live_preferred"},
            timeout=10,
        )
        response.raise_for_status()
        st.session_state["run_id"] = response.json()["run_id"]

run_id = st.text_input("Run ID", value=st.session_state.get("run_id", ""))
if run_id and st.button("Refresh status"):
    response = httpx.get(f"{API_URL}/v1/runs/{run_id}", timeout=10)
    if response.is_success:
        payload = response.json()
        st.metric("Status", payload["status"])
        st.json(payload)
        if payload["status"] in {"WAITING_APPROVAL", "COMPLETED"}:
            report = httpx.get(f"{API_URL}/v1/runs/{run_id}/report", timeout=10)
            if report.is_success:
                artifact = report.json()
                st.markdown(artifact["markdown"])
                json_report = json.dumps(artifact["report_json"], ensure_ascii=False, indent=2)
                first, second, third = st.columns(3)
                first.download_button("Download JSON", json_report, f"{run_id}.json")
                second.download_button("Download Markdown", artifact["markdown"], f"{run_id}.md")
                third.download_button("Download HTML", artifact["html"], f"{run_id}.html")
                approvals = httpx.get(f"{API_URL}/v1/runs/{run_id}/approvals", timeout=10)
                if approvals.is_success and approvals.json()["items"]:
                    with st.expander("Approval audit log"):
                        st.json(approvals.json()["items"])
                if payload["status"] == "WAITING_APPROVAL":
                    st.subheader("Human approval")
                    reviews = httpx.get(f"{API_URL}/v1/runs/{run_id}/reviews", timeout=10)
                    review_items = []
                    if reviews.is_success:
                        review_items = reviews.json()["items"]
                        with st.expander("Reviewer and validator findings", expanded=True):
                            st.json(review_items)
                    claims = artifact["report_json"].get("claims", [])
                    evidence_by_id = {
                        item["evidence_id"]: item
                        for item in artifact["report_json"].get("evidence", [])
                    }
                    flagged_claims = [
                        item
                        for item in claims
                        if item.get("status") in {"PENDING_REVIEW", "CONFLICT"}
                    ]
                    for item in flagged_claims:
                        with st.expander(item["text"], expanded=True):
                            st.caption(
                                f"Status: {item['status']} · Confidence: "
                                f"{item['confidence_level']} {item['confidence_score']:.3f}"
                            )
                            reasons: list[str] = []
                            for review in review_items:
                                output = review.get("output", {})
                                for finding in output.get("claim_reviews", []):
                                    if finding.get("claim_id") == item["claim_id"]:
                                        reasons.append(str(finding.get("rationale", "")))
                                for issue in output.get("issues", []):
                                    if issue.get("claim_id") == item["claim_id"]:
                                        reasons.append(str(issue.get("message", "")))
                            for reason in dict.fromkeys(reason for reason in reasons if reason):
                                st.warning(reason)
                            st.markdown("**Supporting and conflicting evidence**")
                            linked_ids = list(item.get("evidence_ids", []))
                            for conflicting_claim_id in item.get("conflict_ids", []):
                                conflicting = next(
                                    (
                                        claim
                                        for claim in claims
                                        if claim["claim_id"] == conflicting_claim_id
                                    ),
                                    None,
                                )
                                if conflicting:
                                    linked_ids.extend(conflicting.get("evidence_ids", []))
                            for evidence_id in dict.fromkeys(linked_ids):
                                evidence_item = evidence_by_id.get(evidence_id)
                                if evidence_item:
                                    st.markdown(
                                        f"- [{evidence_item['source']}:"
                                        f"{evidence_item['source_record_id']}]"
                                        f"({evidence_item['source_url']}) — "
                                        f"retrieved {evidence_item['retrieved_at']}"
                                    )
                            st.info(
                                "Suggested action: inspect the cited source, then accept, edit, "
                                "reject, or request one budgeted evidence search."
                            )
                    claim_labels = {
                        f"{item['claim_id'][:8]} · {item['text'][:90]}": item["claim_id"]
                        for item in claims
                    }
                    with st.form("approval-form"):
                        action = st.selectbox(
                            "Action",
                            ["ACCEPT", "EDIT", "REJECT", "REQUEST_MORE_EVIDENCE"],
                        )
                        selected = st.selectbox(
                            "Claim", ["Entire run", *claim_labels], disabled=not claims
                        )
                        edited_text = st.text_area("Edited claim text")
                        note = st.text_area("Approval note")
                        operator = st.text_input("Operator", value="local-user")
                        tool_id = st.selectbox(
                            "Supplemental tool",
                            [
                                "resolve_biomedical_entity",
                                "search_pubmed",
                                "search_europe_pmc",
                                "search_clinical_trials",
                                "search_chembl",
                                "get_target_disease_associations",
                                "get_known_drugs",
                                "fetch_pubmed_articles",
                            ],
                        )
                        arguments_text = st.text_area(
                            "Supplemental arguments (JSON)",
                            value=json.dumps(
                                {"query": payload["query"], "limit": 5}, ensure_ascii=False
                            ),
                        )
                        submit_approval = st.form_submit_button("Submit decision")
                    if submit_approval:
                        request: dict[str, object] = {
                            "action": action,
                            "claim_id": claim_labels.get(selected),
                            "edited_text": edited_text or None,
                            "note": note or None,
                            "operator": operator,
                        }
                        if action == "REQUEST_MORE_EVIDENCE":
                            try:
                                request.update(
                                    {
                                        "tool_id": tool_id,
                                        "arguments": json.loads(arguments_text),
                                        "objective": note or "Human-requested evidence",
                                    }
                                )
                            except json.JSONDecodeError as exc:
                                st.error(f"Invalid arguments JSON: {exc}")
                                st.stop()
                        decision = httpx.post(
                            f"{API_URL}/v1/runs/{run_id}/approval",
                            json=request,
                            timeout=30,
                        )
                        if decision.is_success:
                            st.success(f"Decision recorded: {decision.json()['status']}")
                        else:
                            st.error(decision.text)
    else:
        st.error(response.text)
