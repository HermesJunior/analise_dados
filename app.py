import streamlit as st
from sqlalchemy.exc import SQLAlchemyError
from db.db import DATABASE, criar_engine
from funcoes.recursos import consultar_acesso, inicializar_recursos

st.set_page_config(page_title="Benford | Gastos dos Deputados",
                   page_icon=":bar_chart:",
                   layout="wide",
                   initial_sidebar_state=(
                       "collapsed" if st.session_state.get("usuario") is None
                       else "auto"
                   ))

@st.cache_resource
def conectar_banco() -> DATABASE:
    db = DATABASE(criar_engine())
    inicializar_recursos(db)
    return db

try:
    st.session_state["db"] = conectar_banco()
except ValueError as erro:
    st.error(f"Configuração inválida: {erro}")
    st.stop()
except SQLAlchemyError:
    st.error("Não foi possível inicializar o banco de dados e o catálogo de recursos.")
    st.stop()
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

pagina_backpropagation = st.Page("paginas/backpropagation.py",
                                 title="Backpropagation", icon=":material/neurology:")
pagina_kmeans = st.Page("paginas/kmeans.py", title="K-means", icon=":material/scatter_plot:")
pagina_meus_recursos = st.Page("paginas/meus_recursos.py",
                               title="Meus recursos", icon=":material/apps:")
pagina_gerenciar_recursos = st.Page("paginas/gerenciar_recursos.py",
                                   title="Gerenciar recursos", icon=":material/key:")

if st.session_state["usuario"] == None:
    pagina = st.navigation(pages=[pagina_login], position="hidden")
else:
    try:
        cliente, permitidos = consultar_acesso(
            st.session_state["db"], st.session_state["usuario"]["usuario"],
        )
    except (PermissionError, SQLAlchemyError) as erro:
        processamento = st.session_state.pop("processamento_notas", None)
        if processamento is not None:
            processamento.cancelar()
        st.error(f"Não foi possível verificar seu acesso: {erro}")
        st.stop()
    st.session_state["usuario"] = {
        "nome": cliente["nome"], "usuario": cliente["usuario"], "is_admin": cliente["is_admin"],
    }
    if "benford" not in permitidos:
        processamento = st.session_state.pop("processamento_notas", None)
        if processamento is not None:
            processamento.cancelar()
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
            for chave in (
                "resultado_backpropagation", "resultado_kmeans", "resultado_analise",
                "download_notas", "segregacoes_notas", "digitos_notas",
            ):
                st.session_state.pop(chave, None)
            st.session_state["usuario"] = None
            st.rerun()

    paginas = [
        pagina for codigo, pagina in (
            ("benford", pagina_analise), ("backpropagation", pagina_backpropagation),
            ("kmeans", pagina_kmeans),
        ) if codigo in permitidos
    ]
    paginas.append(pagina_meus_recursos)
    if st.session_state["usuario"]["is_admin"]:
        paginas.extend([
            pagina_criar_usuario,
            pagina_listar_usuarios,
            pagina_deletar_usuario,
            pagina_gerenciar_recursos,
        ])
    pagina = st.navigation(pages=paginas)

pagina.run()