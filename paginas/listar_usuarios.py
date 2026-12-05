import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from funcoes.recursos import RECURSOS, recursos_por_usuario
from funcoes.usuarios import checar_administrador, listar_usuarios


db, _ = checar_administrador()
st.title("Listar usuários")

df_usuarios = listar_usuarios(db)
try:
    acessos = recursos_por_usuario(db, list(df_usuarios["usuario"]))
except SQLAlchemyError:
    st.error("Não foi possível consultar os recursos de cada usuário.")
    acessos = {}


def descrever_recursos(usuario: str, administrador: bool) -> str:
    if administrador:
        return "Todos (administrador)"
    codigos = acessos.get(usuario, set())
    return ", ".join(RECURSOS[codigo] for codigo in RECURSOS if codigo in codigos) or "Nenhum"


df_usuarios["recursos"] = [
    descrever_recursos(usuario, bool(administrador))
    for usuario, administrador in zip(df_usuarios["usuario"], df_usuarios["is_admin"])
]
df_usuarios = df_usuarios.rename(columns={
    "nome": "Nome", 
    "usuario": "Usuário", 
    "email": "E-mail",
    "is_admin": "Administrador", 
    "is_active": "Ativo",
    "recursos": "Recursos adquiridos",
    "data_cadastro": "Cadastro",
})

st.caption(
    "A coluna de recursos mostra a que cada usuário tem acesso: os recursos liberados pelo "
    "administrador ou, para administradores, todos."
)
st.dataframe(df_usuarios, hide_index=True)
