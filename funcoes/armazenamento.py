"""Armazenamento dos documentos das notas: pasta local ou bucket S3, conforme config.toml."""
import os
from pathlib import Path, PurePosixPath
from typing import Protocol

from funcoes.configuracao import ambiente, credenciais_s3

PREFIXO_S3 = "s3://"
RAIZ_PADRAO = Path("notas")
TIPOS_CONTEUDO = {
    ".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg", ".webp": "image/webp",
}


class Armazenamento(Protocol):
    def salvar(self, chave: str, conteudo: bytes) -> str:
        """Grava o documento em `chave` (relativa à raiz) e devolve a referência para o banco."""

    def ler(self, referencia: str, pastas: list[Path]) -> bytes:
        """Lê a referência, desde que esteja diretamente em uma das `pastas` autorizadas."""

    def remover(self, referencia: str) -> None: ...


class ArmazenamentoLocal:
    def __init__(self, raiz: Path = RAIZ_PADRAO):
        self.raiz = raiz

    def salvar(self, chave: str, conteudo: bytes) -> str:
        destino = self.raiz / chave
        # Pastas privadas ao usuário do sistema; o arquivo nunca sobrescreve outro.
        destino.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        for pasta in (destino.parent.parent, destino.parent):
            pasta.chmod(0o700)
        descritor = os.open(destino, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descritor, "wb") as arquivo:
            arquivo.write(conteudo)
        # Barras normais funcionam em Windows, Linux e macOS e valem entre sistemas no banco.
        return destino.as_posix()

    def ler(self, referencia: str, pastas: list[Path]) -> bytes:
        if referencia.startswith(PREFIXO_S3):
            raise ValueError(
                "O arquivo está no S3, mas o ambiente é local. Use ambiente = \"aws\" em config.toml."
            )
        raiz_resolvida = self.raiz.resolve()
        caminho = Path(referencia.replace("\\", "/")).resolve()
        permitidas = [raiz_resolvida / pasta.relative_to(self.raiz) for pasta in pastas]
        if not any(
            pasta.is_relative_to(raiz_resolvida) and caminho.parent == pasta for pasta in permitidas
        ):
            raise ValueError("O arquivo está fora da pasta autorizada para esta tabela.")
        return caminho.read_bytes()

    def remover(self, referencia: str) -> None:
        Path(referencia.replace("\\", "/")).unlink(missing_ok=True)


class ArmazenamentoS3:
    """Objetos em `s3://<bucket>/notas/<usuario>-<id>/<tabela>-<id>/<uuid>.<ext>`, criptografados."""

    def __init__(self, bucket: str, cliente, raiz: Path = RAIZ_PADRAO):
        self.bucket = bucket
        self.cliente = cliente
        self.raiz = raiz

    @classmethod
    def das_credenciais(cls) -> "ArmazenamentoS3":
        import boto3
        from botocore.config import Config

        credenciais = credenciais_s3()
        cliente = boto3.client(
            "s3", region_name=credenciais["S3_REGION"],
            aws_access_key_id=credenciais["AWS_ACCESS_KEY_ID"],
            aws_secret_access_key=credenciais["AWS_SECRET_ACCESS_KEY"],
            config=Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 3}),
        )
        return cls(credenciais["S3_BUCKET"], cliente)

    def _chave(self, chave: str) -> str:
        return (PurePosixPath(self.raiz.as_posix()) / chave).as_posix()

    def referencia(self, chave_objeto: str) -> str:
        return f"{PREFIXO_S3}{self.bucket}/{chave_objeto}"

    def _chave_da_referencia(self, referencia: str) -> str:
        prefixo = f"{PREFIXO_S3}{self.bucket}/"
        if not referencia.startswith(prefixo):
            raise ValueError("A referência não pertence ao bucket configurado.")
        return referencia[len(prefixo):]

    def salvar(self, chave: str, conteudo: bytes) -> str:
        chave_objeto = self._chave(chave)
        try:
            self.cliente.put_object(
                Bucket=self.bucket, Key=chave_objeto, Body=conteudo,
                ContentType=TIPOS_CONTEUDO.get(PurePosixPath(chave).suffix.lower(), "application/octet-stream"),
                ServerSideEncryption="AES256",
            )
        except Exception as erro:
            raise OSError(f"Falha ao gravar o documento no S3: {type(erro).__name__}") from erro
        return self.referencia(chave_objeto)

    def ler(self, referencia: str, pastas: list[Path]) -> bytes:
        if not referencia.startswith(PREFIXO_S3):
            raise ValueError(
                "O arquivo ainda está no disco local, mas o ambiente é aws. "
                "Envie-o ao S3 com: python -m funcoes.migracao_notas --executar"
            )
        chave_objeto = self._chave_da_referencia(referencia)
        permitidas = {PurePosixPath(pasta.as_posix()) for pasta in pastas}
        if PurePosixPath(chave_objeto).parent not in permitidas or ".." in chave_objeto.split("/"):
            raise ValueError("O arquivo está fora da pasta autorizada para esta tabela.")
        try:
            return self.cliente.get_object(Bucket=self.bucket, Key=chave_objeto)["Body"].read()
        except Exception as erro:
            raise OSError(f"Falha ao ler o documento no S3: {type(erro).__name__}") from erro

    def remover(self, referencia: str) -> None:
        try:
            self.cliente.delete_object(Bucket=self.bucket, Key=self._chave_da_referencia(referencia))
        except Exception as erro:
            raise OSError(f"Falha ao remover o documento no S3: {type(erro).__name__}") from erro


_armazenamento_s3: ArmazenamentoS3 | None = None


def obter_armazenamento(raiz: Path | None = None) -> Armazenamento:
    """Armazenamento do ambiente atual. Com `raiz` explícita, usa sempre a pasta local."""
    global _armazenamento_s3
    if raiz is not None:
        return ArmazenamentoLocal(raiz)
    if ambiente() == "aws":
        if _armazenamento_s3 is None:
            _armazenamento_s3 = ArmazenamentoS3.das_credenciais()
        return _armazenamento_s3
    return ArmazenamentoLocal(RAIZ_PADRAO)
