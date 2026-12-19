"""Part E4: Offline Streamlit Care Assistant console."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL, hash_embed, mock_answer
from rag import SYSTEM_PROMPT, build_chunks, rank_chunks

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_kb_store():
    articles_df = pd.read_csv(BASE_DIR / "data" / "kb_articles.csv", dtype=str, keep_default_na=False)
    choice = json.loads((BASE_DIR / "outputs" / "rag_choice.json").read_text(encoding="utf-8"))
    strategy = choice["strategy"]
    chunks = build_chunks(articles_df, strategy)
    vecs = np.vstack([hash_embed(c["text"]) for c in chunks])
    return chunks, vecs, choice


def main():
    st.title("Airtel Care Assistant")

    chunks, vecs, choice = load_kb_store()
    k = int(choice["k"])
    threshold = float(choice["threshold"])

    if "history" not in st.session_state:
        st.session_state.history = []

    question = st.text_input("Ask the care desk", key="question")
    ask_clicked = st.button("Ask", key="ask")

    if ask_clicked:
        decision = guard(question)
        if decision != "allow":
            msg = f"Blocked: {decision}"
            st.warning(msg)
            st.session_state.history.append({"question": question, "outcome": msg})
        else:
            q_vec = hash_embed(question)
            order, sims = rank_chunks(q_vec, vecs)
            top_sim = float(sims[order[0]])
            if top_sim < threshold:
                answer = FALLBACK
            else:
                top_texts = [chunks[int(idx)]["text"] for idx in order[:k]]
                prompt = SYSTEM_PROMPT + "\nFACTS:\n" + "\n".join(top_texts) + "\nQUESTION: " + question
                answer = mock_answer(prompt)

            if answer in (FALLBACK, REFUSAL):
                st.error(answer)
            else:
                st.success(answer)
            st.session_state.history.append({"question": question, "outcome": answer})

    st.sidebar.markdown("### Session History")
    for item in st.session_state.history:
        st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
        st.sidebar.divider()


if __name__ == "__main__":
    main()
