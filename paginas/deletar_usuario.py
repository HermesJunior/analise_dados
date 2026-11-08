import streamlit as st
from funcoes.usuarios import executar_alteracao, checar_administrador, listar_usuarios


db, administrador = checar_administrador()
st.title("Deletar usuário")
st.caption("A exclusão é lógica. Sua própria conta não pode ser excluída.")

usuarios = listar_usuarios(db)
opcoes = usuarios.loc[usuarios["usuario"] != administrador, "usuario"].tolist()
if not opcoes:
    st.info("Não há outros usuários disponíveis para exclusão.")
    st.stop()

with st.form("form_excluir_usuario", clear_on_submit=True):
    usuario = st.selectbox("Usuário para excluir", options=opcoes)
    confirmar = st.checkbox("Confirmo a exclusão do usuário selecionado")
    excluir = st.form_submit_button("Excluir usuário", type="primary")

if excluir:
    if not confirmar:
        st.warning("Confirme a exclusão antes de continuar.")
    elif usuario == administrador:
        st.error("Não é permitido excluir a própria conta.")
    else:
        afetados = executar_alteracao(db, administrador, f"""
            UPDATE tb_clientes SET deletado = TRUE, is_active = FALSE
            WHERE usuario = '{usuario}' AND deletado = FALSE
        """)
        if afetados == 0:
            st.warning("O usuário não foi encontrado ou já foi excluído.")
        else:
            st.session_state["usuario_excluido"] = True
            st.success("Usuário excluído com sucesso.")
            import time
            time.sleep(1)
            st.rerun()
