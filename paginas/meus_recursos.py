import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from funcoes.recursos import RECURSOS, consultar_acesso

st.title("Meus recursos")
sessao = st.session_state.get("usuario")
if sessao is None:
    st.error("Faça login para consultar seus recursos.")
    st.stop()
try:
    cliente, permitidos = consultar_acesso(st.session_state["db"], sessao["usuario"])
except (PermissionError, SQLAlchemyError) as erro:
    st.error(f"Não foi possível consultar seus recursos: {erro}")
    st.stop()
if cliente["is_admin"]:
    st.info("Administradores ativos têm acesso a todos os recursos.")
else:
    st.caption("Após confirmar a compra, solicite ao administrador a liberação do recurso.")
for codigo, nome in RECURSOS.items():
    st.write(f"**{nome}** — {'Disponível' if codigo in permitidos else 'Não adquirido'}")
