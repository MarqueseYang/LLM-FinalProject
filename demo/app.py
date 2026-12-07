import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import streamlit as st
from agent import context, decision, options, prepare, STRATEGIES
from fixtures import DATABASES, EXAMPLES, Fixed, init
from models import Chat, Live


def rows_text(rows, n=3):
    """A short one-line preview of a query result, e.g. '4' or 'Ann, Bob, Cy …'."""
    shown = [str(r[0]) if len(r) == 1 else "(" + ", ".join(map(str, r)) + ")" for r in rows[:n]]
    return ", ".join(shown) + (" …" if len(rows) > n else "") if rows else "no rows"


@st.cache_resource
def setup():
    init()
    return True


st.set_page_config(page_title="Clarify Before You Query", layout="wide")
setup()
st.title("Clarify Before You Query")
a,b,c = st.columns(3)
domain = a.selectbox("Domain", list(EXAMPLES),
                     format_func=lambda d: "PRACTIQ · singer" if d == "singer" else d)
prepared_mode = "Prepared candidates (no model)"
mode = b.selectbox("Candidate source", [prepared_mode, "Live model"])
policy = c.selectbox("Decision strategy", STRATEGIES, index=4)
k = st.slider("Consensus threshold k (N = 5; experiments use 5)",1,5,5)
questions = EXAMPLES[domain]
if mode == prepared_mode:
    q = st.selectbox("Example question",questions)
else:
    example = st.selectbox("Example question (edit it below or type your own)",questions)
    q = st.text_input("Database question",example,key="live_q_"+example)
key = (domain, mode, q)
if st.button("Generate candidates",disabled=not q.strip()):
    st.session_state.pop("run",None)
    try:
        model = Fixed() if mode == prepared_mode else Live(Chat("GEN"))
        path = DATABASES[domain]
        ctx = context(path,domain,q)
        wait = ("Executing 5 prepared candidate queries..." if mode == prepared_mode else
                "Generating, executing and checking 5 candidate queries (about 15-60 s with a live model)...")
        with st.spinner(wait):
            trace = prepare(model,path,ctx)
            judgments = [model.judge(ctx,s) for s in ("S2","S3")] if trace.groups else [None,None]
        st.session_state.run = (key,trace,judgments)
    except KeyError as e:
        st.error(f"Live model is not configured: missing environment variable {e}. Set GEN_BASE_URL, GEN_API_KEY and GEN_MODEL (see README section 2), or use {prepared_mode}.")
    except Exception as e:
        st.error(f"The run failed: {e}.")
if "run" in st.session_state and st.session_state.run[0]==key:
    _, t, judges = st.session_state.run
    if t.history:
        with st.expander("Candidate SQL and execution history"):
            st.json(t.history)
    if t.status != "ok":
        st.info(f"{t.status}: {t.reason}")
        st.stop()
    st.write("Result clusters (candidate numbers start at 1)")
    st.table([{"cluster":i+1,"votes":len(g),"candidates":", ".join(str(x+1) for x in g),
               "result":rows_text(t.results[g[0]].rows)} for i,g in enumerate(t.groups)])
    ask = decision(policy,[len(g) for g in t.groups],k,*judges)
    if ask:
        st.subheader("Which interpretation did you mean?")
        opts = options(t)
        for i,o in enumerate(opts):
            r = t.results[o["candidate"]]
            st.markdown(f"**{i+1}. {o['label']}**  \nResult: `{rows_text(r.rows)}` ({len(r.rows)} row{'s' if len(r.rows)!=1 else ''})")
            if o["assumptions"]:
                st.caption("Assumptions: " + "; ".join(o["assumptions"]))
        selected = st.radio("Choose one option", list(range(len(opts)))+[-1], index=None,
                            format_func=lambda i: opts[i]["label"] if i>=0 else "None of the above",
                            key=str((key,tuple(o["label"] for o in opts))))
        if selected is None or selected < 0:
            if selected == -1:
                st.info("No matching interpretation.")
            st.stop()
        idx = opts[selected]["candidate"]
    else:
        st.write("Decision: answer directly from the largest cluster.")
        idx = t.groups[0][0]
    st.subheader("Answer")
    st.code(t.drafts[idx].sql,language="sql")
    import pandas as pd
    st.dataframe(pd.DataFrame(t.results[idx].rows,columns=t.results[idx].columns))
