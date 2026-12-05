import streamlit as st
from sqlalchemy import (
    BigInteger, Boolean, Column, DateTime, ForeignKey, Integer, MetaData, String, Table, Text,
    UniqueConstraint, delete, func, insert, select,
)
from sqlalchemy.dialects.postgresql import insert as inserir_postgresql
from sqlalchemy.engine import Connection
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from db.db import DATABASE

RECURSOS = {
    "benford": "Análise de Benford",
    "backpropagation": "Backpropagation",
    "kmeans": "K-means",
}

METADATA = MetaData(schema="public")
CLIENTES = Table(
    "tb_clientes", METADATA,
    Column("id", BigInteger, primary_key=True),
    Column("nome", String),
    Column("usuario", String),
    Column("is_admin", Boolean),
    Column("is_active", Boolean),
    Column("deletado", Boolean),
)
CATALOGO = Table(
    "tb_recursos", METADATA,
    Column("codigo", String(32), primary_key=True),
    Column("nome", String(80), nullable=False),
)
AQUISICOES = Table(
    "tb_clientes_recursos", METADATA,
    Column("cliente_id", BigInteger, ForeignKey("public.tb_clientes.id"), primary_key=True),
    Column("recurso_codigo", String(32), ForeignKey("public.tb_recursos.codigo"), primary_key=True),
    Column("adquirido_em", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("concedido_por", BigInteger, ForeignKey("public.tb_clientes.id"), nullable=False),
)
MODELOS_SALVOS = Table(
    "tb_modelos_salvos", METADATA,
    Column("id", BigInteger().with_variant(Integer(), "sqlite"), primary_key=True, autoincrement=True),
    Column("cliente_id", BigInteger, ForeignKey("public.tb_clientes.id", ondelete="CASCADE"), nullable=False),
    Column("recurso_codigo", String(32), ForeignKey("public.tb_recursos.codigo"), nullable=False),
    Column("nome", String(80), nullable=False),
    Column("tarefa", String(16), nullable=False),
    Column("versao_formato", Integer, nullable=False),
    Column("resumo", Text, nullable=False),
    Column("conteudo", Text, nullable=False),
    Column("criado_em", DateTime(timezone=True), nullable=False, server_default=func.now()),
    UniqueConstraint("cliente_id", "recurso_codigo", "nome", name="uq_modelos_salvos_nome"),
)


def inicializar_recursos(db: DATABASE) -> None:
    with db.engine.begin() as con:
        METADATA.create_all(con, tables=[CATALOGO, AQUISICOES, MODELOS_SALVOS])
        comando = inserir_postgresql(CATALOGO).values([
            {"codigo": codigo, "nome": nome} for codigo, nome in RECURSOS.items()
        ])
        con.execute(comando.on_conflict_do_nothing(index_elements=["codigo"]))


def _validar_cliente(cliente: dict | None) -> dict:
    if cliente is None or not cliente["is_active"] or cliente["deletado"]:
        raise PermissionError("Usuário inativo, excluído ou não encontrado.")
    return cliente


def _buscar_cliente(con: Connection, usuario: str) -> dict | None:
    linha = con.execute(
        select(CLIENTES).where(CLIENTES.c.usuario == usuario)
    ).mappings().one_or_none()
    return dict(linha) if linha is not None else None


def _cliente(con: Connection, usuario: str) -> dict:
    return _validar_cliente(_buscar_cliente(con, usuario))


def _adquiridos(con: Connection, cliente_id: int) -> set[str]:
    return set(con.execute(
        select(AQUISICOES.c.recurso_codigo).where(AQUISICOES.c.cliente_id == cliente_id)
    ).scalars())


def recursos_adquiridos(db: DATABASE, usuario: str) -> set[str]:
    with db.engine.connect() as con:
        cliente = _cliente(con, usuario)
        return _adquiridos(con, cliente["id"])


def recursos_por_usuario(db: DATABASE, usuarios: list[str]) -> dict[str, set[str]]:
    """Recursos efetivamente acessíveis a cada usuário (administradores têm todos)."""
    with db.engine.connect() as con:
        clientes = con.execute(
            select(CLIENTES.c.id, CLIENTES.c.usuario, CLIENTES.c.is_admin)
            .where(CLIENTES.c.usuario.in_(usuarios))
        ).mappings().all()
        compras: dict[int, set[str]] = {}
        for cliente_id, codigo in con.execute(select(AQUISICOES.c.cliente_id, AQUISICOES.c.recurso_codigo)):
            compras.setdefault(cliente_id, set()).add(codigo)
    return {
        cliente["usuario"]: set(RECURSOS) if cliente["is_admin"] else compras.get(cliente["id"], set())
        for cliente in clientes
    }


def consultar_acesso(db: DATABASE, usuario: str) -> tuple[dict, set[str]]:
    with db.engine.connect() as con:
        cliente = _cliente(con, usuario)
        permitidos = set(RECURSOS) if cliente["is_admin"] else _adquiridos(con, cliente["id"])
    return cliente, permitidos


def exigir_recurso(db: DATABASE, usuario: str, recurso: str) -> None:
    if recurso not in RECURSOS:
        raise ValueError("Recurso desconhecido.")
    _, permitidos = consultar_acesso(db, usuario)
    if recurso not in permitidos:
        raise PermissionError(
            f"Você não adquiriu o recurso {RECURSOS[recurso]}. "
            "Solicite a liberação ao administrador após confirmar a compra."
        )


def atualizar_recursos_usuario(
    db: DATABASE, administrador: str, usuario: str, codigos: list[str],
) -> None:
    selecionados = set(codigos)
    if not selecionados.issubset(RECURSOS):
        raise ValueError("Selecione somente recursos do catálogo.")
    with db.engine.begin() as con:
        # A ordem dos bloqueios evita deadlocks entre administradores.
        linhas = con.execute(
            select(CLIENTES)
            .where(CLIENTES.c.usuario.in_([administrador, usuario]))
            .order_by(CLIENTES.c.id).with_for_update()
        ).mappings().all()
        clientes = {linha["usuario"]: dict(linha) for linha in linhas}
        admin = _validar_cliente(clientes.get(administrador))
        if not admin["is_admin"]:
            raise PermissionError("Somente administradores ativos podem liberar recursos.")
        destinatario = _validar_cliente(clientes.get(usuario))
        atuais = _adquiridos(con, destinatario["id"])
        revogados = atuais - selecionados
        if revogados:
            con.execute(delete(AQUISICOES).where(
                AQUISICOES.c.cliente_id == destinatario["id"],
                AQUISICOES.c.recurso_codigo.in_(revogados),
            ))
        novos = selecionados - atuais
        if novos:
            con.execute(insert(AQUISICOES), [
                {
                    "cliente_id": destinatario["id"],
                    "recurso_codigo": codigo,
                    "concedido_por": admin["id"],
                }
                for codigo in sorted(novos)
            ])


def criar_usuario_com_recursos(
    db: DATABASE, administrador: str, *, nome: str, usuario: str, email: str, senha_hash: str,
    is_admin: bool, recursos: list[str],
) -> None:
    """Cria o usuário e registra os recursos adquiridos na mesma transação."""
    selecionados = set(recursos)
    if not selecionados.issubset(RECURSOS):
        raise ValueError("Selecione somente recursos do catálogo.")
    try:
        with db.engine.begin() as con:
            admin = _validar_cliente(_buscar_cliente(con, administrador))
            if not admin["is_admin"]:
                raise PermissionError("Somente administradores ativos podem criar usuários.")
            novo_id = con.execute(text("""
                INSERT INTO tb_clientes (nome, usuario, email, senha_hash, is_admin)
                VALUES (:nome, :usuario, :email, :senha_hash, :is_admin)
                RETURNING id
            """), {
                "nome": nome, "usuario": usuario, "email": email,
                "senha_hash": senha_hash, "is_admin": is_admin,
            }).scalar_one()
            # Administradores já acessam todos os recursos sem registro de compra.
            if selecionados and not is_admin:
                con.execute(insert(AQUISICOES), [
                    {"cliente_id": novo_id, "recurso_codigo": codigo, "concedido_por": admin["id"]}
                    for codigo in sorted(selecionados)
                ])
    except IntegrityError as erro:
        raise ValueError("Já existe um usuário com esse nome de usuário ou e-mail.") from erro


def checar_recurso(recurso: str) -> tuple[DATABASE, str]:
    sessao = st.session_state.get("usuario")
    if sessao is None:
        st.error("Faça login para utilizar este recurso.")
        st.stop()
    db: DATABASE = st.session_state["db"]
    try:
        exigir_recurso(db, sessao["usuario"], recurso)
    except (PermissionError, SQLAlchemyError) as erro:
        if recurso == "benford":
            processamento = st.session_state.pop("processamento_notas", None)
            if processamento is not None:
                processamento.cancelar()
        st.error(
            str(erro) if isinstance(erro, PermissionError)
            else "Não foi possível verificar os recursos adquiridos no banco de dados."
        )
        st.stop()
    return db, sessao["usuario"]
