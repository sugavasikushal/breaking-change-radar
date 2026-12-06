import streamlit as st
import rag

st.title("Breaking Change Radar")
st.write("Ask what breaks when you upgrade a library.")

version = st.selectbox("Version", ["2.0.0", "2.1.0"])
question = st.text_input("Your question", "What are the backwards incompatible API changes?")

if st.button("Ask"):
    with st.spinner("Searching and thinking..."):
        sources = rag.search_with_rerank(question, k=6, version=version)
        context = "\n\n---\n\n".join(sources)
        prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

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