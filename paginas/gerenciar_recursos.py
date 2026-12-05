import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from funcoes.recursos import RECURSOS, atualizar_recursos_usuario, recursos_adquiridos
from funcoes.usuarios import checar_administrador, listar_usuarios

db, administrador = checar_administrador()
st.title("Gerenciar recursos adquiridos")
st.caption(
    "Marque os recursos cuja compra foi confirmada. Desmarcar um recurso revoga o acesso. "
    "Esta página não cobra pagamentos. Administradores ativos têm acesso a todos os recursos."
)
usuarios = listar_usuarios(db)
usuarios = usuarios.loc[usuarios["is_active"]]
if usuarios.empty:
    st.info("Não há usuários ativos para gerenciar.")
    st.stop()
nomes = dict(zip(usuarios["usuario"], usuarios["nome"]))
usuario = st.selectbox(
    "Usuário", list(nomes), format_func=lambda login: f"{nomes[login]} ({login})",
)
try:
    adquiridos = recursos_adquiridos(db, usuario)
except (PermissionError, SQLAlchemyError) as erro:
    st.error(f"Não foi possível carregar os recursos adquiridos: {erro}")
    st.stop()
with st.form(f"recursos_adquiridos_{usuario}"):
    selecionados = st.multiselect(
        "Recursos adquiridos", list(RECURSOS),
        default=[codigo for codigo in RECURSOS if codigo in adquiridos],
        format_func=RECURSOS.__getitem__,
        key=f"recursos_selecionados_{usuario}",
    )
    salvar = st.form_submit_button("Salvar recursos", type="primary")
if salvar:
    try:
        atualizar_recursos_usuario(db, administrador, usuario, selecionados)
    except (PermissionError, ValueError, SQLAlchemyError) as erro:
        st.error(f"Não foi possível atualizar os recursos: {erro}")
    else:
        st.success("Recursos atualizados. O acesso será verificado novamente no próximo uso.")
