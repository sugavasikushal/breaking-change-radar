import streamlit as st
import rag

st.title("Breaking Change Radar")
st.write("Ask what breaks when you upgrade a library.")

# ---------- Section 1: Ask a question ----------
version = st.selectbox("Version", ["2.0.0", "2.1.0"])
question = st.text_input("Your question", "What are the backwards incompatible API changes?")

if st.button("Ask"):
    with st.spinner("Searching and thinking..."):
        sources = rag.search_with_rerank(question, k=2, version=version)
        context = "\n\n---\n\n".join(sources)
        prompt = f"""Answer the question using the context below.
Be direct and short. If the context describes the behavior (even briefly, like "raises an error"), state it.
Say "I don't know" only if the context has nothing related to the question.

Context:
{context}

Question: {question}"""
        reply = rag.ollama.chat(
            model="llama3.2",
            messages=[{"role": "user", "content": prompt}],
        )
    st.subheader("Answer")
    st.write(reply["message"]["content"])

    st.subheader("Sources")
    for s in sources:
        with st.expander(s[:80].replace("\n", " ")):
            st.text(s)

# ---------- Section 2: Upgrade check ----------
st.divider()
st.header("Upgrade check")

from_v = st.selectbox("From version", ["2.0.0"], key="from_v")
to_v = st.selectbox("To version", ["2.1.0"], key="to_v")

if st.button("Check upgrade"):
    with st.spinner("Checking breaking changes..."):
        q = f"backwards incompatible API changes and deprecations when upgrading from {from_v} to {to_v}"
        up_sources = rag.search_with_rerank(q, k=6, version=to_v)
        up_context = "\n\n---\n\n".join(up_sources)
        up_prompt = f"""A user is upgrading pandas from {from_v} to {to_v}.
Using ONLY the context below, list what could break or is deprecated.
If the context has nothing relevant, say "I don't know".

Context:
{up_context}"""
        up_reply = rag.ollama.chat(
            model="llama3.2",
            messages=[{"role": "user", "content": up_prompt}],
        )
    st.subheader("Upgrade report")
    st.write(up_reply["message"]["content"])

    st.subheader("Sources")
    for s in up_sources:
        with st.expander(s[:80].replace("\n", " ")):
            st.text(s)