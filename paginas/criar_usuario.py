import re
import bcrypt
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError
from funcoes.recursos import RECURSOS, criar_usuario_com_recursos
from funcoes.usuarios import checar_administrador

db, administrador = checar_administrador()
st.title("Criar usuário")

# O prefixo evita colidir com chaves da sessão, como "usuario" (usuário logado).
CAMPOS = tuple(f"novo_{campo}" for campo in ("nome", "usuario", "email", "senha", "confirmacao", "is_admin", "recursos"))


def criar() -> None:
    estado = st.session_state
    nome, usuario, email = estado.novo_nome.strip(), estado.novo_usuario.strip(), estado.novo_email.strip()
    senha, confirmacao, is_admin = estado.novo_senha, estado.novo_confirmacao, estado.novo_is_admin
    if not nome or not usuario or not senha:
        estado.resultado_criacao = ("erro", "Informe nome, usuário e senha.")
    elif len(email) > 255 or re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email) is None:
        estado.resultado_criacao = ("erro", "Informe um e-mail válido com até 255 caracteres.")
    elif senha != confirmacao:
        estado.resultado_criacao = ("erro", "A confirmação da senha não corresponde à senha informada.")
    else:
        senha_hash = bcrypt.hashpw(senha.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
        try:
            criar_usuario_com_recursos(
                db, administrador, nome=nome, usuario=usuario, email=email, senha_hash=senha_hash,
                is_admin=is_admin, recursos=[] if is_admin else estado.get("novo_recursos", []),
            )
        except (PermissionError, ValueError, SQLAlchemyError) as erro:
            estado.resultado_criacao = ("erro", f"Não foi possível criar o usuário: {erro}")
        else:
            estado.resultado_criacao = ("sucesso", "Usuário criado com sucesso.")
            for campo in CAMPOS:
                estado[campo] = [] if campo == "novo_recursos" else False if campo == "novo_is_admin" else ""


# Sem st.form, para que o campo de recursos apareça ou suma assim que "Administrador" mudar.
st.text_input("Nome", max_chars=150, key="novo_nome")
st.text_input("Usuário", max_chars=50, key="novo_usuario")
st.text_input("E-mail", max_chars=255, key="novo_email")
st.text_input("Senha", type="password", key="novo_senha")
st.text_input("Confirmar senha", type="password", key="novo_confirmacao")
is_admin = st.checkbox("Administrador", key="novo_is_admin")
if is_admin:
    st.caption("Administradores têm acesso a todos os recursos; não é preciso escolhê-los.")
else:
    st.multiselect(
        "Recursos adquiridos", list(RECURSOS), format_func=RECURSOS.__getitem__, key="novo_recursos",
        help="Recursos cuja compra foi confirmada pelo cliente.",
    )
st.button("Criar usuário", type="primary", on_click=criar)

resultado = st.session_state.pop("resultado_criacao", None)
if resultado is not None:
    (st.success if resultado[0] == "sucesso" else st.error)(resultado[1])
