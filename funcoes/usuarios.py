import pandas as pd
import streamlit as st
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from db.db import DATABASE


def checar_administrador() -> tuple[DATABASE, str]:
    sessao = st.session_state.get("usuario")
    if sessao is None:
        st.error("Faça login como administrador para gerenciar usuários.")
        st.stop()
    db: DATABASE = st.session_state["db"]
    try:
        usuario = db.buscar_usuario(sessao["usuario"])
    except SQLAlchemyError:
        st.error("Não foi possível verificar suas permissões no banco de dados.")
        st.stop()
    if usuario is None or not usuario["is_admin"]:
        st.error("Somente administradores ativos podem gerenciar usuários.")
        st.stop()
    return db, usuario["usuario"]


def listar_usuarios(db: DATABASE) -> pd.DataFrame:
    try:
        return db.select_query("""
            SELECT 
                nome, usuario, email, is_admin, is_active, data_cadastro
            FROM 
                tb_clientes 
            WHERE 
                deletado = FALSE 
            ORDER BY 
                nome, usuario
        """)
    except SQLAlchemyError:
        st.error("Não foi possível listar os usuários no banco de dados.")
        st.stop()


def executar_alteracao(
    db: DATABASE, administrador: str, sql: str) -> int:
    
    with db.engine.begin() as connection:
        # Evita exclusões simultâneas dos administradores.
        connection.execute(text("LOCK TABLE tb_clientes IN SHARE ROW EXCLUSIVE MODE"))
        autorizado = connection.execute(text(f"""
            SELECT 
                usuario 
            FROM 
                tb_clientes
            WHERE 
                usuario = '{administrador}' AND is_admin = TRUE
                AND is_active = TRUE AND deletado = FALSE
        """)).scalar_one_or_none()
        if autorizado is None:
            st.error("Somente administradores ativos podem gerenciar usuários.")
            st.stop()
        return connection.execute(text(sql)).rowcount

    st.stop()
