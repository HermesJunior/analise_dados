import streamlit as st
from db.db import DATABASE, criar_engine

st.set_page_config(page_title="Benford | Gastos dos Deputados",
                   page_icon=":bar_chart:",
                   layout="wide")

@st.cache_resource
def conectar_banco() -> DATABASE:
    return DATABASE(criar_engine())

st.session_state["db"] = conectar_banco()
st.session_state.setdefault("usuario", None)

pagina_login = st.Page("paginas/login.py",
                       title="Login",
                       icon=":material/login:")

pagina_analise = st.Page("paginas/analise.py",
                         title="Análise de Benford",
                         icon=":material/bar_chart:")

if st.session_state["usuario"] == None:
    pagina = st.navigation(pages=[pagina_login], position="hidden")
else:
    with st.sidebar:
        st.write(f"Olá, **{st.session_state['usuario']['nome']}**")

        sair = st.button(label="Sair",
            icon=":material/logout:",
            width="stretch"
        )
        if sair:
            st.session_state["usuario"] = None
            st.rerun()

    pagina = st.navigation(pages=[pagina_analise])

pagina.run()