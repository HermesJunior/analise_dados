import streamlit as st

from funcoes.usuarios import checar_administrador, listar_usuarios


db, _ = checar_administrador()
st.title("Listar usuários")

df_usuarios = listar_usuarios(db)
df_usuarios = df_usuarios.rename(columns={
    "nome": "Nome", 
    "usuario": "Usuário", 
    "email": "E-mail",
    "is_admin": "Administrador", 
    "is_active": "Ativo", 
    "data_cadastro": "Cadastro",
})

st.dataframe(df_usuarios, hide_index=True)
