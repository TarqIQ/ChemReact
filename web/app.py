# web/app.py

import streamlit as st
import requests
import json

st.set_page_config(page_title="ChemReact", page_icon="⚗️", layout="wide")

st.title("⚗️ ChemReact: AI-Powered Synthesis Assistant")

# Initialize session state for query
if "query_text" not in st.session_state:
    st.session_state.query_text = ""

# Sidebar
st.sidebar.header("Settings")
max_evidence = st.sidebar.slider("Max Evidence Items", 1, 10, 5)
show_evidence = st.sidebar.checkbox("Show Retrieved Evidence", value=True)

# Main interface
query = st.text_area(
    "Enter your chemistry question:",
    value=st.session_state.query_text,
    placeholder="e.g., How can I synthesize aspirin from salicylic acid?",
    height=100
)

if st.button("Submit Query"):
    if query:
        with st.spinner("Processing query..."):
            # Call API
            response = requests.post(
                "http://localhost:8000/query",
                json={"query": query, "max_evidence": max_evidence}
            )
            
            if response.status_code == 200:
                result = response.json()
                
                # Display response
                st.subheader("Response")
                st.write(result['response'])
                
                # Display evidence
                if show_evidence:
                    st.subheader(f"Retrieved Evidence ({result['evidence_count']} items)")
                    for i, ev in enumerate(result['evidence'], 1):
                        with st.expander(f"Evidence {i}"):
                            st.json(ev)
            else:
                st.error(f"Error: {response.text}")
    else:
        st.warning("Please enter a query")

# Example queries
st.sidebar.header("Example Queries")
examples = [
    "What is the product of Diels-Alder reaction between butadiene and ethylene?",
    "How can I optimize the synthesis of paracetamol?",
    "What is the mechanism of the Heck reaction?",
    "Suggest green chemistry alternatives for the nitration of benzene"
]

for example in examples:
    if st.sidebar.button(example):
        st.session_state.query_text = example
        st.rerun()