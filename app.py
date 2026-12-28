import streamlit as st
import os
if os.getenv("ATHENA_ENGINE", "v1").lower() == "tableaware":
    from athena.engine_tableaware import index_pdf, ask, get_documents, remove_document, get_runtime_info
else:
    from athena.engine import index_pdf, ask, get_documents, remove_document, get_runtime_info

st.set_page_config(page_title="ATHENA", page_icon="◈", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2rem;}
.hero {padding: 1.4rem 1.6rem; border: 1px solid rgba(128,128,128,.25); border-radius: 18px; margin-bottom: 1.2rem;}
.small-muted {color: #888; font-size: .9rem;}
[data-testid="stChatMessage"] {border-radius: 14px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><div class="small-muted">ARIA ECOSYSTEM · ACADEMIC INTELLIGENCE</div><h1 style="margin:.25rem 0">◈ ATHENA</h1><div>Advanced Thinking & Higher Education Neural Assistant</div><div class="small-muted">Private, document-grounded academic intelligence running locally.</div></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Knowledge library")
    st.caption("Add a public university document. The assignment requires at least 40 pages.")
    uploaded = st.file_uploader("Upload PDF", type=["pdf"])
    if uploaded and st.button("Index document", type="primary", use_container_width=True):
        with st.spinner("Extracting pages and creating local embeddings..."):
            try:
                result = index_pdf(uploaded.getvalue(), uploaded.name)
                st.success(f"Indexed {result['pages']} pages · {result['chunks']} passages")
                if result["pages"] < 40:
                    st.warning("This PDF is below the assignment's 40-page minimum.")
            except Exception as e:
                st.error(str(e))
    st.divider()
    st.subheader("Indexed documents")
    docs = get_documents()
    if not docs:
        st.caption("No documents yet.")
    for d in docs:
        st.write(f"**{d['name']}**")
        st.caption(f"{d['pages']} pages · {d['chunks']} passages")
        if st.button("Remove", key=f"remove_{d['id']}"):
            remove_document(d["id"])
            st.rerun()
    st.divider()
    st.caption("Runtime")
    st.code(get_runtime_info(), language="text")

if not get_documents():
    st.info("Upload a PDF from the sidebar to begin. ATHENA will answer only from indexed document passages.")
else:
    st.subheader("Ask ATHENA")
    question = st.chat_input("Ask about the indexed university document...")
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence and generating a local answer..."):
                try:
                    result = ask(question)
                    st.write(result["answer"])
                    if result["sources"]:
                        st.markdown("**Evidence used**")
                        for src in result["sources"]:
                            with st.expander(f"{src['document']} · Page {src['page']}"):
                                st.write(src["text"])
                    st.caption(f"Retrieval: {result['retrieval_ms']:.0f} ms · Generation: {result['generation_ms']:.0f} ms")
                except Exception as e:
                    st.error(str(e))

st.divider()
st.caption("ATHENA is a prototype. Verify answers and citations before relying on them. Initial model and embedding downloads require internet; inference and document storage are local.")
