import json
import pandas as pd
import streamlit as st
from sentinel.core import load, score, drift, features, FIELDS, TYPES, MERCHANTS, COUNTRIES

st.set_page_config(page_title="SentinelGuard", page_icon="🛡️", layout="wide")
st.title("🛡️ SentinelGuard")
st.caption("Banking fraud intelligence and explainable risk scoring · demo model trained on synthetic data")
bundle = st.cache_resource(load)()
from sentinel.advanced import agents, ring_scores, OnlineModel, check_cheque
one, batch, perf, more = st.tabs(["Score transaction", "Batch, alerts & drift", "Model performance", "Advanced"])

with one:
    with st.form("txn"):
        txn = {"amount": st.number_input("Amount", 1.0, value=2500.0),
               "timestamp": f"2026-01-01 {st.slider('Hour of day', 0, 23, 14):02d}:00:00",
               "type": st.selectbox("Type", TYPES), "merchant_category": st.selectbox("Merchant", MERCHANTS),
               "country": st.selectbox("Country", COUNTRIES),
               "device_risk": st.slider("Device risk", 0.0, 1.0, 0.2), "ip_risk": st.slider("IP risk", 0.0, 1.0, 0.2)}
        go = st.form_submit_button("Check transaction", type="primary")
    if go:
        result = score(bundle, txn)
        {"BLOCK": st.error, "REVIEW": st.warning, "APPROVE": st.success}[result["decision"]](
            f"{result['decision']} · fraud score {result['fraud_probability']:.1%} · {result['latency_ms']} ms")
        st.write(f"Top reasons: {result['explanation_method']}")
        st.bar_chart(pd.DataFrame(result["reasons"]).set_index("feature"))
        st.write("Specialist agent findings", agents(txn) or "none")
        if result["decision"] != "APPROVE":
            st.session_state.setdefault("alerts", []).append({**txn, "decision": result["decision"]})
    if st.session_state.get("alerts"):
        st.subheader("Alert queue (this session)")
        st.dataframe(pd.DataFrame(st.session_state["alerts"]))

with batch:
    file = st.file_uploader("CSV with columns: " + ", ".join(FIELDS), type="csv")
    if file:
        try:
            df = pd.read_csv(file)
            missing = set(FIELDS) - set(df.columns)
            if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
            p = bundle["model"].predict_proba(bundle["scaler"].transform(features(df)))[:, 1]
            df["fraud_score"], df["alert"] = p, p >= bundle["threshold"]
            st.metric("Alerts", int(df.alert.sum()))
            st.dataframe(df.sort_values("fraud_score", ascending=False).head(200))
            st.download_button("Download results", df.to_csv(index=False), "scored.csv")
            st.write("Drift (PSI, above 0.2 needs attention)", drift(bundle, df))
        except Exception as e:
            st.error(f"Could not score this file: {e}")

with perf:
    m = bundle["metrics"]
    a, b, c = st.columns(3)
    a.metric("Recall", f"{m['recall']:.1%}"); b.metric("False positive rate", f"{m['false_positive_rate']:.2%}")
    c.metric("PR-AUC", f"{m['pr_auc']:.3f}")
    st.code(json.dumps(m, indent=2))

with more:
    st.subheader("Fraud rings")
    links = st.text_area("Links, one per line: account,device", "a1,d1\na2,d1\na3,d2")
    bad = st.text_input("Known fraud accounts (comma separated)", "a1")
    if st.button("Score ring"):
        edges = [tuple(x.strip() for x in line.split(",")) for line in links.splitlines() if line.count(",") == 1]
        st.write(ring_scores(edges, {b.strip() for b in bad.split(",")}) if edges else "Add at least one link.")
    st.subheader("Online learning from analyst feedback")
    online = st.session_state.setdefault("online", OnlineModel())
    d, i = st.slider("Feedback: device risk", 0.0, 1.0, .5), st.slider("Feedback: IP risk", 0.0, 1.0, .5)
    for col, label, name in zip(st.columns(2), (1, 0), ("Mark fraud", "Mark genuine")):
        if col.button(name):
            online.learn([d, i], label)
            st.success(f"Learned. Online fraud score: {online.predict([d, i]):.1%}")
    st.subheader("Cheque review (AWS Bedrock, optional)")
    model_id = st.text_input("Bedrock model ID")
    cheque = st.file_uploader("Cheque image", type=["jpg", "jpeg", "png"])
    if st.button("Review cheque", disabled=not (model_id and cheque)):
        try:
            st.write(check_cheque(cheque.getvalue(), model_id, "png" if cheque.name.lower().endswith("png") else "jpeg"))
        except Exception as e:
            st.error(f"Bedrock is not available: {e}")
