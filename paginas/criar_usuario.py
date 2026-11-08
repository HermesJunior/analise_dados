import re
import bcrypt
import streamlit as st
from funcoes.usuarios import executar_alteracao, checar_administrador

db, administrador = checar_administrador()
st.title("Criar usuário")

with st.form("form_criar_usuario", clear_on_submit=True):
    nome = st.text_input("Nome", max_chars=150).strip()
    usuario = st.text_input("Usuário", max_chars=50).strip()
    email = st.text_input("E-mail", max_chars=255).strip()
    senha = st.text_input("Senha", type="password")
    confirmacao = st.text_input("Confirmar senha", type="password")
    is_admin = st.checkbox("Administrador")
    criar = st.form_submit_button("Criar usuário", type="primary")

if criar:
    senha_hash = bcrypt.hashpw(senha.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    if len(email) > 255 or re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email) is None:
        raise ValueError("Informe um e-mail válido com até 255 caracteres.")
    if senha != confirmacao:
        raise ValueError("A confirmação da senha não corresponde à senha informada.")

    executar_alteracao(db, administrador, f"""
        INSERT INTO tb_clientes (nome, usuario, email, senha_hash, is_admin)
        VALUES ('{nome}', '{usuario}', '{email}', '{senha_hash}', {is_admin})
    """)
    st.success("Usuário criado com sucesso.")
