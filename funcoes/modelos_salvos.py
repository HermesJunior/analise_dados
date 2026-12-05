"""Armazenamento, por usuário, de modelos treinados no formato JSON explícito."""
import json
from datetime import datetime
from weakref import WeakSet

from sqlalchemy import delete, func, insert, select
from sqlalchemy.exc import IntegrityError

from db.db import DATABASE
from funcoes.modelo_salvo import VERSAO_FORMATO, resumo_artefato, validar_artefato
from funcoes.recursos import MODELOS_SALVOS, _cliente, exigir_recurso

RECURSOS_COM_MODELO = {"backpropagation", "kmeans"}
LIMITE_MODELOS_POR_RECURSO = 20
TAMANHO_MAXIMO_BYTES = 10 * 1024 * 1024
TAMANHO_MAXIMO_NOME = 80


def _validar_nome(nome: str) -> str:
    nome = " ".join(str(nome).split())
    if not nome or len(nome) > TAMANHO_MAXIMO_NOME:
        raise ValueError(f"Informe um nome de 1 a {TAMANHO_MAXIMO_NOME} caracteres para o modelo.")
    if any(ord(caractere) < 32 for caractere in nome):
        raise ValueError("O nome do modelo não pode conter caracteres de controle.")
    return nome


_ENGINES_COM_TABELA: WeakSet = WeakSet()


def _garantir_tabela(db: DATABASE) -> None:
    # O banco é mantido em cache pelo Streamlit; se o app não foi reiniciado depois da
    # criação desta tabela, ela é criada aqui (idempotente).
    if db.engine in _ENGINES_COM_TABELA:
        return
    with db.engine.begin() as con:
        MODELOS_SALVOS.create(con, checkfirst=True)
    _ENGINES_COM_TABELA.add(db.engine)


def _exigir_recurso_com_modelo(db: DATABASE, usuario: str, recurso: str) -> None:
    if recurso not in RECURSOS_COM_MODELO:
        raise ValueError("Este recurso não permite salvar modelos.")
    exigir_recurso(db, usuario, recurso)
    _garantir_tabela(db)


def salvar_modelo(db: DATABASE, usuario: str, recurso: str, nome: str, artefato: dict) -> int:
    _exigir_recurso_com_modelo(db, usuario, recurso)
    nome = _validar_nome(nome)
    validar_artefato(artefato)
    if artefato["recurso"] != recurso:
        raise ValueError("O modelo não pertence a este recurso.")
    try:
        conteudo = json.dumps(artefato, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as erro:
        raise ValueError(f"O modelo não pôde ser convertido para JSON: {erro}") from erro
    if len(conteudo.encode("utf-8")) > TAMANHO_MAXIMO_BYTES:
        raise ValueError(
            f"O modelo ultrapassa o limite de {TAMANHO_MAXIMO_BYTES // (1024 * 1024)} MB. "
            "Reduza o número de atributos, de termos de texto ou de neurônios."
        )
    resumo = json.dumps({
        **resumo_artefato(artefato),
        "metricas": {
            nome_metrica: valor for nome_metrica, valor in artefato.get("metricas", {}).items()
            if isinstance(valor, (int, float)) and not isinstance(valor, bool)
        },
    }, ensure_ascii=False, allow_nan=False)
    try:
        with db.engine.begin() as con:
            cliente = _cliente(con, usuario)
            existentes = con.execute(
                select(func.count()).select_from(MODELOS_SALVOS).where(
                    MODELOS_SALVOS.c.cliente_id == cliente["id"],
                    MODELOS_SALVOS.c.recurso_codigo == recurso,
                )
            ).scalar_one()
            if existentes >= LIMITE_MODELOS_POR_RECURSO:
                raise ValueError(
                    f"Limite de {LIMITE_MODELOS_POR_RECURSO} modelos salvos atingido. "
                    "Exclua um modelo antes de salvar outro."
                )
            resultado = con.execute(insert(MODELOS_SALVOS).values(
                cliente_id=cliente["id"], recurso_codigo=recurso, nome=nome,
                tarefa=artefato["tarefa"], versao_formato=VERSAO_FORMATO, resumo=resumo,
                conteudo=conteudo,
            ))
            return int(resultado.inserted_primary_key[0])
    except IntegrityError as erro:
        raise ValueError(f"Já existe um modelo salvo com o nome '{nome}'. Escolha outro nome.") from erro


def listar_modelos(db: DATABASE, usuario: str, recurso: str) -> list[dict]:
    _exigir_recurso_com_modelo(db, usuario, recurso)
    with db.engine.connect() as con:
        cliente = _cliente(con, usuario)
        linhas = con.execute(
            select(
                MODELOS_SALVOS.c.id, MODELOS_SALVOS.c.nome, MODELOS_SALVOS.c.tarefa,
                MODELOS_SALVOS.c.criado_em, MODELOS_SALVOS.c.resumo,
            ).where(
                MODELOS_SALVOS.c.cliente_id == cliente["id"],
                MODELOS_SALVOS.c.recurso_codigo == recurso,
            ).order_by(MODELOS_SALVOS.c.criado_em.desc(), MODELOS_SALVOS.c.id.desc())
        ).mappings().all()
    modelos = []
    for linha in linhas:
        criado_em = linha["criado_em"]
        if isinstance(criado_em, str):
            criado_em = datetime.fromisoformat(criado_em)
        modelos.append({
            "id": linha["id"], "nome": linha["nome"], "tarefa": linha["tarefa"],
            "criado_em": criado_em, "resumo": json.loads(linha["resumo"]),
        })
    return modelos


def carregar_modelo(db: DATABASE, usuario: str, recurso: str, modelo_id: int) -> dict:
    _exigir_recurso_com_modelo(db, usuario, recurso)
    with db.engine.connect() as con:
        cliente = _cliente(con, usuario)
        conteudo = con.execute(
            select(MODELOS_SALVOS.c.conteudo).where(
                MODELOS_SALVOS.c.id == modelo_id,
                MODELOS_SALVOS.c.cliente_id == cliente["id"],
                MODELOS_SALVOS.c.recurso_codigo == recurso,
            )
        ).scalar_one_or_none()
    if conteudo is None:
        raise LookupError("Modelo não encontrado.")
    try:
        artefato = json.loads(conteudo)
    except ValueError as erro:
        raise ValueError("Modelo salvo inválido ou de versão incompatível.") from erro
    validar_artefato(artefato)
    return artefato


def excluir_modelo(db: DATABASE, usuario: str, recurso: str, modelo_id: int) -> None:
    _exigir_recurso_com_modelo(db, usuario, recurso)
    with db.engine.begin() as con:
        cliente = _cliente(con, usuario)
        removidos = con.execute(delete(MODELOS_SALVOS).where(
            MODELOS_SALVOS.c.id == modelo_id,
            MODELOS_SALVOS.c.cliente_id == cliente["id"],
            MODELOS_SALVOS.c.recurso_codigo == recurso,
        )).rowcount
    if removidos != 1:
        raise LookupError("Modelo não encontrado.")
