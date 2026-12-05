import streamlit as st
from db.db import DATABASE, criar_engine

st.set_page_config(page_title="Benford | Gastos dos Deputados",
                   page_icon=":bar_chart:",
                   layout="wide",
                   initial_sidebar_state=(
                       "collapsed" if st.session_state.get("usuario") is None
                       else "auto"
                   ))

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

pagina_criar_usuario = st.Page("paginas/criar_usuario.py",
                               title="Criar usuário",
                               icon=":material/person_add:")

pagina_listar_usuarios = st.Page("paginas/listar_usuarios.py",
                                 title="Listar usuários",
                                 icon=":material/group:")

pagina_deletar_usuario = st.Page("paginas/deletar_usuario.py",
                                 title="Deletar usuário",
                                 icon=":material/person_remove:")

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
            processamento = st.session_state.pop("processamento_notas", None)
            if processamento is not None:
                processamento.cancelar()
            st.session_state["usuario"] = None
            st.rerun()

    paginas = [pagina_analise]
    if st.session_state["usuario"]["is_admin"]:
        paginas.extend([
            pagina_criar_usuario,
            pagina_listar_usuarios,
            pagina_deletar_usuario,
        ])
    pagina = st.navigation(pages=paginas)

pagina.run()