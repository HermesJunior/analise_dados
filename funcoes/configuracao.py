"""Escolha do ambiente (local ou AWS) a partir do arquivo config.toml."""
import os
import tomllib
from pathlib import Path

from dotenv import dotenv_values

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
ARQUIVO_CONFIG = RAIZ_PROJETO / "config.toml"
AMBIENTES = ("local", "aws")
ARQUIVOS_BANCO = {"local": "db.local.env", "aws": "db.env"}
ARQUIVO_AWS = "aws.env"


def ambiente(arquivo: Path = ARQUIVO_CONFIG) -> str:
    """Retorna "local" ou "aws". A variável BENFORD_AMBIENTE, se definida, tem precedência."""
    valor = os.environ.get("BENFORD_AMBIENTE")
    if valor is None:
        if not arquivo.exists():
            return "local"
        try:
            with arquivo.open("rb") as origem:
                valor = tomllib.load(origem).get("ambiente", "local")
        except tomllib.TOMLDecodeError as erro:
            raise ValueError(f"{arquivo.name} inválido: {erro}") from erro
    valor = str(valor).strip().lower()
    if valor not in AMBIENTES:
        raise ValueError(f'Ambiente inválido: use "local" ou "aws" em {arquivo.name}.')
    return valor


def ler_env(nome_arquivo: str, obrigatorias: tuple[str, ...]) -> dict[str, str]:
    """Credenciais do .env da raiz do projeto, completadas pelas variáveis de ambiente.

    O arquivo é opcional (em produção, como no App Platform, só há variáveis de ambiente) e
    tem precedência sobre elas. Nada é gravado em os.environ.
    """
    caminho = RAIZ_PROJETO / nome_arquivo
    valores: dict[str, str] = {}
    if caminho.exists():
        valores = {
            chave.upper(): valor.strip() for chave, valor in dotenv_values(caminho).items() if valor
        }
    ambiente_do_processo = {chave.upper(): valor.strip() for chave, valor in os.environ.items() if valor}
    for chave in obrigatorias:
        if not valores.get(chave) and ambiente_do_processo.get(chave):
            valores[chave] = ambiente_do_processo[chave]
    faltando = [chave for chave in obrigatorias if not valores.get(chave)]
    if faltando:
        raise ValueError(
            f"Defina {', '.join(faltando)} em {nome_arquivo} ou como variável de ambiente."
        )
    return valores


def credenciais_banco(modo: str | None = None) -> dict[str, str]:
    modo = modo or ambiente()
    return ler_env(ARQUIVOS_BANCO[modo], ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASS"))


def credenciais_s3() -> dict[str, str]:
    return ler_env(ARQUIVO_AWS, ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3_BUCKET", "S3_REGION"))
