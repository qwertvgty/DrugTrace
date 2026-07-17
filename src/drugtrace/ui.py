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
        if payload["status"] == "COMPLETED":
            report = httpx.get(f"{API_URL}/v1/runs/{run_id}/report", timeout=10)
            if report.is_success:
                artifact = report.json()
                st.markdown(artifact["markdown"])
                json_report = json.dumps(artifact["report_json"], ensure_ascii=False, indent=2)
                first, second, third = st.columns(3)
                first.download_button("Download JSON", json_report, f"{run_id}.json")
                second.download_button("Download Markdown", artifact["markdown"], f"{run_id}.md")
                third.download_button("Download HTML", artifact["html"], f"{run_id}.html")
    else:
        st.error(response.text)
