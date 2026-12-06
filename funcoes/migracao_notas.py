"""Envia ao S3 os documentos das notas guardados em disco e atualiza `caminho_arquivo`.

Uso (ambiente = "aws" em config.toml):
    python -m funcoes.migracao_notas              # simulação: só relata o que seria feito
    python -m funcoes.migracao_notas --executar   # envia os arquivos e atualiza o banco

É idempotente e não apaga os arquivos locais.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

from sqlalchemy import text

from db.db import DATABASE
from funcoes.armazenamento import PREFIXO_S3, RAIZ_PADRAO, TIPOS_CONTEUDO, ArmazenamentoS3
from funcoes.notas_usuario import nome_fisico, tipo_documento


def _chave_do_objeto(caminho: Path, raiz: Path) -> str:
    """Chave `notas/<usuario>-<id>/<tabela>-<id>/<arquivo>`, igual ao caminho dentro da pasta notas/."""
    relativo = caminho.resolve().relative_to(raiz.resolve())
    return (PurePosixPath(raiz.name) / PurePosixPath(relativo.as_posix())).as_posix()


def migrar_notas(
    db: DATABASE, s3: ArmazenamentoS3, raiz: Path = RAIZ_PADRAO, executar: bool = False,
) -> Counter:
    resumo: Counter = Counter()
    enviados: dict[str, str] = {}
    with db.engine.connect() as con:
        tabelas = con.execute(text("SELECT nome_fisico FROM public.tb_tabelas_notas ORDER BY id")).scalars().all()
        for interno in tabelas:
            tabela = nome_fisico(interno)
            linhas = con.execute(text(f"""
                SELECT id, caminho_arquivo FROM {tabela}
                WHERE caminho_arquivo IS NOT NULL AND caminho_arquivo NOT LIKE :s3
            """), {"s3": f"{PREFIXO_S3}%"}).all()
            for identificador, caminho_texto in linhas:
                resumo["linhas_pendentes"] += 1
                if caminho_texto in enviados:
                    referencia = enviados[caminho_texto]
                else:
                    caminho = Path(caminho_texto.replace("\\", "/"))
                    try:
                        chave = _chave_do_objeto(caminho, raiz)
                    except ValueError:
                        resumo["fora_da_pasta_notas"] += 1
                        print(f"Ignorado (fora de {raiz}/): {caminho_texto}")
                        continue
                    if not caminho.is_file():
                        resumo["arquivo_ausente"] += 1
                        print(f"Arquivo ausente: {caminho_texto}")
                        continue
                    referencia = s3.referencia(chave)
                    if executar:
                        conteudo = caminho.read_bytes()
                        tipo_documento(caminho.name, conteudo)
                        s3.cliente.put_object(
                            Bucket=s3.bucket, Key=chave, Body=conteudo, ServerSideEncryption="AES256",
                            ContentType=TIPOS_CONTEUDO.get(caminho.suffix.lower(), "application/octet-stream"),
                        )
                    resumo["arquivos_enviados" if executar else "arquivos_a_enviar"] += 1
                    enviados[caminho_texto] = referencia
                if executar:
                    con.execute(
                        text(f"UPDATE {tabela} SET caminho_arquivo = :ref WHERE id = :id"),
                        {"ref": referencia, "id": identificador},
                    )
                    con.commit()
                    resumo["linhas_atualizadas"] += 1
    return resumo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--executar", action="store_true", help="envia os arquivos e atualiza o banco")
    argumentos = parser.parse_args()
    from db.db import criar_engine
    from funcoes.configuracao import ambiente

    if ambiente() != "aws":
        print('Defina ambiente = "aws" em config.toml (ou BENFORD_AMBIENTE=aws) antes de migrar.')
        return 1
    resumo = migrar_notas(
        DATABASE(criar_engine()), ArmazenamentoS3.das_credenciais(), executar=argumentos.executar,
    )
    print(("Migração concluída: " if argumentos.executar else "Simulação (nada foi alterado): ") + str(dict(resumo)))
    if not argumentos.executar and resumo["linhas_pendentes"]:
        print("Para aplicar, rode novamente com --executar.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
