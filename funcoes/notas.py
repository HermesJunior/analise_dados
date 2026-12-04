import math
import ssl
from collections.abc import Callable
from io import BytesIO
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener
from zipfile import ZIP_DEFLATED, ZipFile

import certifi
import pandas as pd
import sqlparse
from sqlparse.sql import Identifier, IdentifierList
from sqlparse.tokens import DML


def consulta_notas(sql: str, digitos: list[int]) -> str:

    """
    Gera uma consulta SQL para buscar notas fiscais com base nos dígitos fornecidos.

    Parâmetros:
    sql (str): A consulta SQL original.
    digitos (list[int]): Lista de dígitos a serem filtrados.

    Retorna:
    str: A consulta SQL modificada para buscar notas fiscais.
    """

    if not digitos or any(type(d) is not int or d not in range(1, 10) for d in digitos):
        raise ValueError("Selecione dígitos de 1 a 9.")
    comandos = sqlparse.parse(sql)
    if len(comandos) != 1 or comandos[0].get_type() != "SELECT":
        raise ValueError("A consulta da análise deve ser um único SELECT.")
    prefixo = []
    encontrou_cte = False
    for token in comandos[0].tokens:
        if token.ttype is DML and token.normalized == "SELECT":
            break
        identificadores = (
            list(token.get_identifiers()) if isinstance(token, IdentifierList)
            else [token] if isinstance(token, Identifier) else []
        )
        encontrou_cte |= any(
            identificador.get_name() == "gastos_filtrados"
            for identificador in identificadores
        )
        prefixo.append(str(token))
    if not encontrou_cte:
        raise ValueError("A consulta não contém gastos_filtrados. Faça uma nova análise.")
    valores = ", ".join(str(d) for d in sorted(set(digitos)))
    return "".join(prefixo) + (
        f"SELECT * FROM gastos_filtrados WHERE primeiro_digito IN ({valores})"
    )


def selecionar_notas(
    dados: pd.DataFrame,
    digitos: list[int],
    percentual: int,
    metodo: str,
    colunas_grupo: list[str],
    coluna_arquivo: str = "urldocumento",
) -> pd.DataFrame:
    if not 1 <= percentual <= 100:
        raise ValueError("O percentual deve estar entre 1 e 100.")
    if metodo not in {"Aleatória", "Maior valor"}:
        raise ValueError("Método de seleção inválido.")
    faltantes = set(["primeiro_digito", coluna_arquivo, "vlrdocumento", *colunas_grupo]) - set(dados.columns)
    if faltantes:
        raise ValueError(f"Colunas ausentes nas notas: {sorted(faltantes)}")
    notas = dados.loc[dados["primeiro_digito"].isin(digitos)].copy()
    notas = notas.loc[
        notas[coluna_arquivo].notna()
        & notas[coluna_arquivo].astype(str).str.strip().ne("")
    ]
    notas[coluna_arquivo] = notas[coluna_arquivo].astype(str).str.strip()
    # Uma mesma nota pode aparecer em vários lançamentos do gasto.
    chaves = [*colunas_grupo, "primeiro_digito"]
    notas = notas.sort_values("vlrdocumento", ascending=False).drop_duplicates(
        subset=[*chaves, coluna_arquivo]
    )
    if notas.empty:
        return notas
    amostras = []
    for _, grupo in notas.groupby(chaves, dropna=False, sort=False):
        quantidade = math.ceil(len(grupo) * percentual / 100)
        amostras.append(
            grupo.sample(n=quantidade, random_state=42)
            if metodo == "Aleatória" else grupo.head(quantidade)
        )
    return pd.concat(amostras, ignore_index=True)


def validar_url(url: str) -> None:
    partes = urlsplit(url)
    if (
        partes.scheme != "https"
        or partes.hostname not in {
            "camara.leg.br", "www.camara.leg.br", "camara.gov.br", "www.camara.gov.br",
        }
        or partes.username is not None
        or partes.password is not None
        or partes.port not in {None, 443}
    ):
        raise ValueError("A URL deve usar HTTPS em um domínio oficial da Câmara.")


class RedirecionamentoCamara(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validar_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def baixar_pdf(url: str) -> bytes:
    validar_url(url)
    contexto = ssl.create_default_context()
    contexto.load_verify_locations(cafile=certifi.where())
    cliente = build_opener(RedirecionamentoCamara(), HTTPSHandler(context=contexto))
    with cliente.open(Request(url, headers={"User-Agent": "Benford"}), timeout=20) as resposta:
        conteudo = resposta.read()
    if not conteudo.startswith(b"%PDF-"):
        raise ValueError("O documento retornado não é um PDF.")
    return conteudo


def criar_zip_notas(
    notas: pd.DataFrame,
    progresso: Callable[[int, int], None] | None = None,
    *,
    coluna_arquivo: str = "urldocumento",
    ler_arquivo: Callable[[str], tuple[bytes, str]] | None = None,
) -> tuple[bytes, pd.DataFrame]:
    buffer = BytesIO()
    registros = []
    arquivos = {}
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as arquivo:
        for indice, (_, nota) in enumerate(notas.iterrows(), start=1):
            registro = nota.to_dict()
            origem = str(nota[coluna_arquivo]).strip()
            nome = ""
            erro = ""
            try:
                if origem not in arquivos:
                    conteudo, extensao = (
                        ler_arquivo(origem) if ler_arquivo is not None
                        else (baixar_pdf(origem), ".pdf")
                    )
                    if extensao not in {".pdf", ".png", ".jpg", ".jpeg", ".webp"}:
                        raise ValueError("Extensão de arquivo não permitida.")
                    nome = f"digito_{int(nota['primeiro_digito'])}/nota_{indice:06d}{extensao}"
                    arquivo.writestr(nome, conteudo)
                    arquivos[origem] = nome
                nome = arquivos[origem]
            except (URLError, TimeoutError, OSError, ValueError) as exc:
                erro = str(exc)
            registro.update(arquivo=nome, erro=erro)
            registros.append(registro)
            if progresso is not None:
                progresso(indice, len(notas))
        manifesto = pd.DataFrame(registros)
        arquivo.writestr(
            "notas.csv", manifesto.to_csv(index=False).encode("utf-8-sig")
        )
    return buffer.getvalue(), manifesto
