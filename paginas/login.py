import bcrypt
import streamlit as st
from db.db import DATABASE

db: DATABASE = st.session_state["db"]

_, centro, _ = st.columns([1, 1.2, 1])

with centro:
    st.title(":bar_chart: Lei de Benford")
    st.caption("""Análise dos gastos da cota 
    parlamentar dos deputados federais""")

    with st.form("form_login"):
        usuario = st.text_input("Usuário")
        senha = st.text_input("Senha", type="password")
        entrar = st.form_submit_button("Entrar", type="primary",
                                       width="stretch")

    if entrar:
        dados_usuario = db.buscar_usuario(usuario.strip())

        if dados_usuario == None:
            st.error("Usuário incorreto ou deletado")
            st.stop()

        senha_correta = bcrypt.checkpw(
            password=senha.encode("utf-8"),
            hashed_password=dados_usuario["senha_hash"].encode("utf-8")
        )

        if not senha_correta:
            st.error("Senha incorreta")
            st.stop()
        else:
            st.session_state["usuario"] = {
                "nome": dados_usuario["nome"],
                "usuario": dados_usuario["usuario"],
                "is_admin": dados_usuario["is_admin"]
            }
            st.rerun()