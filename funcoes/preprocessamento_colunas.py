from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.sparse import sparray, spmatrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer, strip_accents_unicode
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler, OneHotEncoder, OrdinalEncoder, PowerTransformer,
    RobustScaler, StandardScaler,
)
from sklearn.utils.validation import check_is_fitted


TipoColuna = Literal["numerica", "categorica", "booleana", "data", "texto"]
TipoConfigurado = Literal["automatico", "numerica", "categorica", "booleana", "data", "texto"]
EscalaColuna = Literal["global", "padrao", "minmax", "robusta", "nenhuma"]
AusentesColuna = Literal["global", "mediana", "media", "frequente", "constante", "erro"]
CampoData = Literal["ano", "mes", "dia", "dia_semana", "hora", "minuto", "trimestre", "fim_semana"]

TIPOS: dict[TipoConfigurado, str] = {
    "automatico": "Automático", "numerica": "Numérica", "categorica": "Categórica",
    "booleana": "Booleana (0/1)", "data": "Data/hora", "texto": "Texto livre (TF-IDF)",
}
CAMPOS_DATA: dict[CampoData, str] = {
    "ano": "Ano", "mes": "Mês", "dia": "Dia do mês", "dia_semana": "Dia da semana",
    "hora": "Hora", "minuto": "Minuto", "trimestre": "Trimestre", "fim_semana": "Fim de semana",
}
LIMITE_CELULAS_TEXTO = 5_000_000


@dataclass(frozen=True)
class PreprocessamentoColuna:
    tipo: TipoConfigurado = "automatico"
    escala: EscalaColuna = "global"
    ausentes: AusentesColuna = "global"
    valor_constante: float | str = 0
    transformacao: Literal["nenhuma", "log1p", "yeo_johnson"] = "nenhuma"
    limites_quantis: tuple[float, float] | None = None
    codificacao: Literal["global", "onehot", "ordinal", "frequencia"] = "global"
    ordem: tuple[str, ...] = ()
    frequencia_minima: float | None = None
    rotulo_agrupado: str = "Outros"
    formato_data: str = ""
    dia_primeiro: bool = True
    campos_data: tuple[CampoData, ...] = ("ano", "mes", "dia", "dia_semana")
    datas_ciclicas: bool = False
    max_termos: int = 1000
    ngram_max: Literal[1, 2] = 1
    min_documentos: int = 1
    palavras_ignoradas: tuple[str, ...] = ()


PERFIS_COLUNA: dict[TipoColuna, dict[str, tuple[str, PreprocessamentoColuna]]] = {
    "numerica": {
        "imputacao": ("Somente imputação, sem alterar a escala", PreprocessamentoColuna(
            tipo="numerica", escala="nenhuma", ausentes="mediana",
        )),
        "robusta": ("Escala robusta (RobustScaler), para outliers", PreprocessamentoColuna(
            tipo="numerica", escala="robusta", ausentes="mediana",
        )),
        "log1p": ("Log1p, para assimetria e valores não negativos", PreprocessamentoColuna(
            tipo="numerica", escala="nenhuma", ausentes="mediana", transformacao="log1p",
        )),
        "yeo_johnson": ("Yeo-Johnson, aceita valores negativos", PreprocessamentoColuna(
            tipo="numerica", escala="nenhuma", ausentes="mediana", transformacao="yeo_johnson",
        )),
        "outliers": ("Limitar outliers por quantis + RobustScaler", PreprocessamentoColuna(
            tipo="numerica", escala="robusta", ausentes="mediana", limites_quantis=(0.01, 0.99),
        )),
        "original": ("Sem transformações, exigir dados completos", PreprocessamentoColuna(
            tipo="numerica", escala="nenhuma", ausentes="erro",
        )),
    },
    "categorica": {
        "onehot": ("One-hot, para categorias nominais de baixa cardinalidade", PreprocessamentoColuna(
            tipo="categorica", escala="nenhuma", ausentes="frequente", codificacao="onehot",
        )),
        "ordinal": ("Ordinal, somente quando existe uma ordem real", PreprocessamentoColuna(
            tipo="categorica", escala="nenhuma", ausentes="frequente", codificacao="ordinal",
        )),
        "frequencia": ("Frequência, alternativa para alta cardinalidade", PreprocessamentoColuna(
            tipo="categorica", escala="nenhuma", ausentes="frequente", codificacao="frequencia",
        )),
        "agrupar_onehot": ("Agrupar categorias raras + one-hot", PreprocessamentoColuna(
            tipo="categorica", escala="nenhuma", ausentes="frequente", codificacao="onehot",
            frequencia_minima=0.05,
        )),
        "agrupar_frequencia": ("Agrupar categorias raras + frequência", PreprocessamentoColuna(
            tipo="categorica", escala="nenhuma", ausentes="frequente", codificacao="frequencia",
            frequencia_minima=0.05,
        )),
    },
    "booleana": {
        "binaria": ("Converter para 0/1, imputar pelo valor mais frequente", PreprocessamentoColuna(
            tipo="booleana", escala="nenhuma", ausentes="frequente",
        )),
        "zero": ("Converter para 0/1, preencher ausentes com 0", PreprocessamentoColuna(
            tipo="booleana", escala="nenhuma", ausentes="constante", valor_constante=0,
        )),
        "um": ("Converter para 0/1, preencher ausentes com 1", PreprocessamentoColuna(
            tipo="booleana", escala="nenhuma", ausentes="constante", valor_constante=1,
        )),
        "original": ("Converter para 0/1, exigir dados completos", PreprocessamentoColuna(
            tipo="booleana", escala="nenhuma", ausentes="erro",
        )),
    },
    "data": {
        "calendario": ("Componentes de calendário", PreprocessamentoColuna(
            tipo="data", escala="nenhuma", ausentes="mediana",
        )),
        "ciclica": ("Componentes periódicos em seno/cosseno", PreprocessamentoColuna(
            tipo="data", escala="nenhuma", ausentes="mediana",
            campos_data=("mes", "dia_semana", "hora"), datas_ciclicas=True,
        )),
    },
    "texto": {
        "tfidf": ("TF-IDF com unigramas", PreprocessamentoColuna(
            tipo="texto", escala="nenhuma", ausentes="constante", valor_constante="",
        )),
        "tfidf_bigramas": ("TF-IDF com unigramas e bigramas", PreprocessamentoColuna(
            tipo="texto", escala="nenhuma", ausentes="constante", valor_constante="", ngram_max=2,
        )),
    },
}


DESCRICOES_PERFIS: dict[TipoColuna, dict[str, str]] = {
    "numerica": {
        "imputacao": (
            "Apenas preenche valores ausentes (mediana, por padrão) e mantém a escala original. "
            "Use quando a coluna já está em escala adequada ou quando o escalonamento será "
            "feito no pré-processamento geral, onde estão a padronização e a escala de 0 a 1."
        ),
        "robusta": (
            "Subtrai a mediana e divide pela amplitude entre os quartis (Q1 a Q3). "
            "Indicada para colunas com outliers, pois eles influenciam pouco a escala."
        ),
        "log1p": (
            "Aplica log(1 + x) para reduzir assimetria à direita (valores como preços, áreas ou "
            "contagens). Exige valores não negativos e não altera a escala além da transformação; "
            "use o escalonamento geral se precisar padronizar depois."
        ),
        "yeo_johnson": (
            "Aplica uma transformação de potência que aproxima a distribuição de uma curva "
            "simétrica. Aceita zeros e valores negativos e não padroniza; use o escalonamento "
            "geral se precisar padronizar depois."
        ),
        "outliers": (
            "Limita os valores aos percentis 1 e 99 do treino (ajustáveis em Parâmetros da opção) "
            "e aplica escala robusta. Nenhuma linha é removida; só os extremos são aproximados dos limites."
        ),
        "original": (
            "Não altera nem preenche valores. Se houver ausentes, o treinamento é interrompido "
            "com uma mensagem indicando a coluna."
        ),
    },
    "categorica": {
        "onehot": (
            "Cria uma coluna binária para cada categoria do treino, sem impor ordem. "
            "Ideal para poucas categorias nominais; muitas categorias geram muitas colunas. "
            "Categorias novas no teste recebem zeros."
        ),
        "ordinal": (
            "Troca cada categoria pela posição na ordem informada (0, 1, 2...). Use somente quando "
            "a ordem é real, como baixo < médio < alto. Informe todas as categorias do treino; "
            "categorias novas recebem -1."
        ),
        "frequencia": (
            "Troca cada categoria pela proporção de vezes em que aparece no treino. Gera uma única "
            "coluna e funciona com muitas categorias, mas categorias igualmente frequentes ficam "
            "indistinguíveis. Categorias novas recebem 0."
        ),
        "agrupar_onehot": (
            "Une as categorias que aparecem em poucas linhas (abaixo da frequência mínima, 5% por "
            "padrão) em um único grupo, chamado 'Outros', e depois aplica one-hot. Reduz o número de "
            "colunas e dá mais representatividade às categorias raras, mas elimina a distinção entre "
            "elas. Categorias novas no teste também entram no grupo."
        ),
        "agrupar_frequencia": (
            "Une as categorias raras (abaixo da frequência mínima, 5% por padrão) em um único grupo e "
            "depois aplica a codificação por frequência: o grupo recebe a soma das proporções das "
            "categorias unidas. Mantém uma única coluna e reduz o ruído de categorias com poucas "
            "linhas. Categorias novas no teste também entram no grupo."
        ),
    },
    "booleana": {
        "binaria": (
            "Converte verdadeiro/falso, sim/não e 0/1 em 0 ou 1. Valores ausentes recebem "
            "o valor mais frequente do treino."
        ),
        "zero": (
            "Converte para 0 ou 1 e trata ausentes como 0. Adequado quando a falta de informação "
            "significa falso ou ausência."
        ),
        "um": (
            "Converte para 0 ou 1 e trata ausentes como 1. Adequado quando a falta de informação "
            "significa verdadeiro ou presença."
        ),
        "original": (
            "Converte para 0 ou 1 sem preencher ausentes. Se houver ausentes, o treinamento é "
            "interrompido com uma mensagem indicando a coluna."
        ),
    },
    "data": {
        "calendario": (
            "Extrai componentes como ano, mês, dia e dia da semana, sem escalonar. Captura "
            "tendência temporal, mas trata dezembro e janeiro como valores distantes."
        ),
        "ciclica": (
            "Representa mês, dia da semana e hora com seno e cosseno. Preserva a proximidade entre "
            "o fim e o início do ciclo, útil para sazonalidade."
        ),
    },
    "texto": {
        "tfidf": (
            "Transforma o texto em pesos TF-IDF para as palavras do treino: destaca termos "
            "característicos e reduz o peso de termos comuns. Palavras novas são ignoradas."
        ),
        "tfidf_bigramas": (
            "Como o TF-IDF simples, mas inclui também pares de palavras consecutivas, capturando "
            "expressões. Produz mais colunas e usa mais memória."
        ),
    },
}
DESCRICAO_EXCLUSAO = (
    "A coluna é preservada no arquivo de resultados, mas não é usada para treinar o modelo. "
    "Indicado para identificadores, textos sem valor preditivo e atributos que não existem na previsão."
)
DESCRICOES_IMPUTACAO: dict[str, str] = {
    "mediana": (
        "Substitui os valores ausentes pela mediana calculada no treino. É pouco afetada por outliers "
        "e indicada para distribuições assimétricas."
    ),
    "media": (
        "Substitui os valores ausentes pela média calculada no treino. Preserva a média da coluna, "
        "mas é sensível a outliers."
    ),
    "frequente": (
        "Substitui os valores ausentes pelo valor mais frequente (moda) do treino. Adequada para "
        "categorias e valores discretos; pode reforçar a categoria dominante."
    ),
    "erro": (
        "Não preenche nada. Se a coluna tiver valores ausentes, o treinamento é interrompido com uma "
        "mensagem indicando a coluna. Use para garantir que os dados estejam completos."
    ),
}
DESCRICOES_IMPUTACAO_CONSTANTE: dict[str, str] = {
    "numerica": (
        "Substitui os valores ausentes por um número fixo informado. Use quando a ausência tem "
        "significado, por exemplo 0 para 'não possui'."
    ),
    "categorica": (
        "Substitui os valores ausentes por um texto fixo, criando uma categoria própria, como "
        "'(ausente)'. Preserva a informação de que o dado faltava."
    ),
    "data": (
        "Substitui os valores ausentes por uma data fixa informada. Use uma data de referência "
        "coerente, pois os componentes de calendário serão extraídos dela."
    ),
    "texto": (
        "Substitui os textos ausentes por um texto fixo; o padrão é texto vazio, que não contribui "
        "com nenhum termo no TF-IDF."
    ),
}


def descricao_imputacao(tipo: TipoColuna, metodo: str) -> str:
    if metodo == "constante":
        return DESCRICOES_IMPUTACAO_CONSTANTE[tipo]
    return DESCRICOES_IMPUTACAO[metodo]


LIMITE_CATEGORIAS_GRAFICO = 20


def _valores_numericos_finitos(serie: pd.Series) -> np.ndarray:
    valores = pd.to_numeric(serie, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return valores[np.isfinite(valores)]


def resumo_central(serie: pd.Series) -> tuple[float, float] | None:
    validos = _valores_numericos_finitos(serie)
    if len(validos) == 0:
        return None
    return float(np.mean(validos)), float(np.median(validos))


def histograma_numerico(serie: pd.Series) -> tuple[pd.DataFrame, int]:
    validos = _valores_numericos_finitos(serie)
    ignorados = len(serie) - len(validos) - int(serie.isna().sum())
    if len(validos) == 0:
        return pd.DataFrame(columns=["Faixa", "Início", "Fim", "Linhas"]), max(ignorados, 0)
    faixas = int(min(50, max(5, np.ceil(np.sqrt(len(validos))))))
    contagens, limites = np.histogram(validos, bins=faixas)
    rotulos = [
        f"{indice + 1:02d}: {limites[indice]:.6g} – {limites[indice + 1]:.6g}"
        for indice in range(len(contagens))
    ]
    tabela = pd.DataFrame({
        "Faixa": rotulos, "Início": limites[:-1], "Fim": limites[1:], "Linhas": contagens,
    })
    return tabela, max(ignorados, 0)


def cardinalidade_categorica(
    serie: pd.Series, limite: int = LIMITE_CATEGORIAS_GRAFICO,
) -> tuple[pd.DataFrame, int, int]:
    contagens = serie.dropna().map(str).value_counts()
    tabela = contagens.head(limite).rename_axis("Categoria").reset_index(name="Linhas")
    return tabela, len(contagens), int(serie.isna().sum())


def detectar_tipo(serie: pd.Series) -> TipoColuna:
    if pd.api.types.is_bool_dtype(serie.dtype):
        return "booleana"
    if pd.api.types.is_numeric_dtype(serie.dtype):
        return "numerica"
    if pd.api.types.is_datetime64_any_dtype(serie.dtype):
        return "data"
    return "categorica"


def resolver_tipo(serie: pd.Series, opcoes: PreprocessamentoColuna) -> TipoColuna:
    if opcoes.tipo == "automatico":
        return detectar_tipo(serie)
    if opcoes.tipo not in {"numerica", "categorica", "booleana", "data", "texto"}:
        raise ValueError("Tipo de coluna inválido.")
    return opcoes.tipo


def _datas_em_segundos(serie: pd.Series, opcoes: PreprocessamentoColuna) -> pd.Series:
    if not pd.api.types.is_datetime64_any_dtype(serie.dtype):
        serie = serie.map(lambda valor: np.nan if pd.isna(valor) else str(valor))
    datas = pd.to_datetime(
        serie, format=opcoes.formato_data or "mixed", dayfirst=opcoes.dia_primeiro,
        utc=True, errors="raise",
    )
    return datas.map(lambda valor: np.nan if pd.isna(valor) else valor.timestamp()).astype(float)


def _booleano(valor) -> float:
    if pd.isna(valor):
        return np.nan
    if isinstance(valor, (bool, np.bool_, int, np.integer, float, np.floating)) and valor in (0, 1):
        return float(valor)
    valores = {
        "true": 1, "false": 0, "verdadeiro": 1, "falso": 0,
        "sim": 1, "nao": 0, "não": 0, "1": 1, "0": 0,
    }
    texto = str(valor).strip().casefold()
    if texto not in valores:
        raise ValueError(f"Valor booleano inválido: {valor!r}. Use verdadeiro/falso, sim/não ou 0/1.")
    return float(valores[texto])


def converter_coluna(
    serie: pd.Series, tipo: TipoColuna, opcoes: PreprocessamentoColuna, coluna: str,
) -> pd.Series:
    try:
        if tipo == "numerica":
            return pd.to_numeric(serie, errors="raise").astype(float)
        if tipo == "booleana":
            return serie.map(_booleano).astype(float)
        if tipo == "data":
            return _datas_em_segundos(serie, opcoes)
        return serie.map(lambda valor: np.nan if pd.isna(valor) else str(valor)).astype(object)
    except (ValueError, TypeError, OverflowError) as erro:
        raise ValueError(f"Coluna '{coluna}': {erro}") from erro


def imputacao_efetiva(
    tipo: TipoColuna, opcoes: PreprocessamentoColuna, global_ausentes: str,
) -> str:
    if opcoes.ausentes != "global":
        return opcoes.ausentes
    if global_ausentes == "erro":
        return "erro"
    if tipo in {"categorica", "booleana"}:
        return "frequente"
    if tipo == "texto":
        return "constante"
    return global_ausentes


class SelecionarColuna(TransformerMixin, BaseEstimator):
    def __init__(self, coluna: str):
        self.coluna = coluna

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        return X[[self.coluna]]

    def get_feature_names_out(self, input_features=None):
        return np.asarray([self.coluna], dtype=object)


class _TransformacaoNumerica(TransformerMixin, BaseEstimator):
    def __init__(self, opcoes: PreprocessamentoColuna, coluna: str):
        self.opcoes = opcoes
        self.coluna = coluna

    def fit(self, X, y=None):
        self.limites_ = (
            np.quantile(np.asarray(X, dtype=float), self.opcoes.limites_quantis, axis=0)
            if self.opcoes.limites_quantis is not None else None
        )
        return self

    def transform(self, X):
        check_is_fitted(self, "limites_")
        valores = np.asarray(X, dtype=float)
        if self.limites_ is not None:
            valores = np.clip(valores, self.limites_[0], self.limites_[1])
        if self.opcoes.transformacao == "log1p":
            if (valores < 0).any():
                raise ValueError(f"Coluna '{self.coluna}': log1p exige valores não negativos.")
            valores = np.log1p(valores)
        return valores

    def get_feature_names_out(self, input_features=None):
        return np.asarray([self.coluna], dtype=object)


class _Ordinal(TransformerMixin, BaseEstimator):
    def __init__(self, opcoes: PreprocessamentoColuna, coluna: str):
        self.opcoes = opcoes
        self.coluna = coluna

    def fit(self, X, y=None):
        conhecidos = set(np.asarray(X, dtype=object).ravel())
        ausentes = conhecidos.difference(self.opcoes.ordem)
        if ausentes:
            raise ValueError(
                f"Coluna '{self.coluna}': inclua na ordem todas as categorias do treino: "
                f"{', '.join(sorted(ausentes))}."
            )
        self.codificador_ = OrdinalEncoder(
            categories=[list(self.opcoes.ordem)], handle_unknown="use_encoded_value",
            unknown_value=-1,
        ).fit(X)
        return self

    def transform(self, X):
        check_is_fitted(self, "codificador_")
        return self.codificador_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([self.coluna], dtype=object)


class _AgruparRaras(TransformerMixin, BaseEstimator):
    def __init__(self, coluna: str, minima: float, rotulo: str):
        self.coluna = coluna
        self.minima = minima
        self.rotulo = rotulo

    def fit(self, X, y=None):
        valores = pd.Series(np.asarray(X, dtype=object).ravel())
        contagens = valores.value_counts()
        frequentes = contagens[contagens / len(valores) >= self.minima].index
        if len(frequentes) == 0:
            raise ValueError(
                f"nenhuma categoria atinge a frequência mínima de {self.minima:.1%}; reduza o limite."
            )
        raras = contagens[~contagens.index.isin(frequentes)]
        if len(raras) and self.rotulo in set(frequentes):
            raise ValueError(
                f"o nome do grupo '{self.rotulo}' já é uma categoria frequente; escolha outro nome."
            )
        self.frequentes_ = set(frequentes)
        self.contagens_raras_ = raras.to_dict()
        self.total_treino_ = len(valores)
        return self

    def transform(self, X):
        check_is_fitted(self, "frequentes_")
        valores = np.asarray(X, dtype=object).ravel()
        return np.asarray(
            [valor if valor in self.frequentes_ else self.rotulo for valor in valores], dtype=object,
        ).reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([self.coluna], dtype=object)


LIMITE_COLUNAS_CORRELACAO = 30


def valores_apos_tratamento(
    serie: pd.Series, opcoes: PreprocessamentoColuna, tipo: TipoColuna, coluna: str,
) -> pd.Series:
    original = converter_coluna(serie, tipo, opcoes, coluna)
    pipeline = criar_pipeline_coluna(coluna, tipo, opcoes, "nenhuma", "mediana", True)
    saida = np.asarray(pipeline.fit_transform(original.to_frame()), dtype=float)
    return pd.Series(saida.ravel(), index=serie.index)


def valores_numericos_tratados(
    dados: pd.DataFrame, colunas: tuple[tuple[str, PreprocessamentoColuna], ...],
) -> tuple[pd.DataFrame, dict[str, str], int]:
    """Colunas numéricas e booleanas já tratadas por coluna, para análises de associação."""
    valores: dict[str, pd.Series] = {}
    erros: dict[str, str] = {}
    for coluna, opcoes in colunas:
        try:
            tipo = resolver_tipo(dados[coluna], opcoes)
            if tipo in {"numerica", "booleana"}:
                valores[coluna] = valores_apos_tratamento(dados[coluna], opcoes, tipo, coluna)
        except (ValueError, TypeError) as erro:
            erros[coluna] = str(erro)
    selecionadas = list(valores)[:LIMITE_COLUNAS_CORRELACAO]
    return pd.DataFrame({coluna: valores[coluna] for coluna in selecionadas}), erros, len(valores)


def matriz_correlacao(
    dados: pd.DataFrame, colunas: tuple[tuple[str, PreprocessamentoColuna], ...],
) -> tuple[pd.DataFrame, dict[str, str], int]:
    """Correlação de Pearson entre colunas numéricas e booleanas já tratadas por coluna."""
    tabela, erros, total = valores_numericos_tratados(dados, colunas)
    return tabela.corr(method="pearson"), erros, total


def matriz_covariancia(
    dados: pd.DataFrame, colunas: tuple[tuple[str, PreprocessamentoColuna], ...],
) -> tuple[pd.DataFrame, dict[str, str], int]:
    """Covariância amostral (ddof=1) entre colunas numéricas e booleanas já tratadas por coluna."""
    tabela, erros, total = valores_numericos_tratados(dados, colunas)
    return tabela.cov(), erros, total


def variancias(covariancia: pd.DataFrame) -> pd.DataFrame:
    tabela = pd.DataFrame({
        "Coluna": covariancia.columns, "Variância": np.diag(covariancia.to_numpy(dtype=float)),
    })
    return tabela.sort_values("Variância", ascending=False, ignore_index=True)


def pares_correlacionados(correlacao: pd.DataFrame, limite: int = 10) -> pd.DataFrame:
    pares = [
        (correlacao.columns[i], correlacao.columns[j], float(correlacao.iloc[i, j]))
        for i in range(len(correlacao))
        for j in range(i + 1, len(correlacao))
        if pd.notna(correlacao.iloc[i, j])
    ]
    pares.sort(key=lambda par: abs(par[2]), reverse=True)
    return pd.DataFrame(pares[:limite], columns=["Coluna A", "Coluna B", "Correlação"])


def previa_numerica(
    serie: pd.Series, opcoes: PreprocessamentoColuna, coluna: str,
) -> tuple[pd.Series | None, str | None]:
    """Valores da coluna numérica após o tratamento, ou None se o tratamento não os altera."""
    try:
        original = converter_coluna(serie, "numerica", opcoes, coluna)
        pipeline = criar_pipeline_coluna(coluna, "numerica", opcoes, "nenhuma", "mediana", True)
        transformado = np.asarray(pipeline.fit_transform(original.to_frame()), dtype=float).ravel()
    except (ValueError, TypeError) as erro:
        return None, str(erro)
    valores = original.to_numpy(dtype=float)
    if transformado.shape == valores.shape and np.allclose(
        valores, transformado, rtol=1e-12, atol=1e-12, equal_nan=True,
    ):
        return None, None
    return pd.Series(transformado), None


def previa_agrupamento(serie: pd.Series, minima: float) -> tuple[int, int, int]:
    contagens = serie.dropna().map(str).value_counts()
    if contagens.empty:
        return 0, 0, 0
    raras = contagens[contagens / contagens.sum() < minima]
    return len(raras), int(raras.sum()), len(contagens)


class _Frequencia(TransformerMixin, BaseEstimator):
    def __init__(self, coluna: str):
        self.coluna = coluna

    def fit(self, X, y=None):
        valores = pd.Series(np.asarray(X, dtype=object).ravel())
        self.frequencias_ = valores.value_counts(normalize=True).to_dict()
        return self

    def transform(self, X):
        check_is_fitted(self, "frequencias_")
        valores = np.asarray(X, dtype=object).ravel()
        return np.asarray([self.frequencias_.get(valor, 0.0) for valor in valores], dtype=float).reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{self.coluna}_frequencia"], dtype=object)


class _ComponentesData(TransformerMixin, BaseEstimator):
    def __init__(self, opcoes: PreprocessamentoColuna, coluna: str):
        self.opcoes = opcoes
        self.coluna = coluna

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def _componentes(self, X):
        datas = pd.to_datetime(np.asarray(X, dtype=float).ravel(), unit="s", utc=True)
        valores = {
            "ano": datas.year, "mes": datas.month, "dia": datas.day,
            "dia_semana": datas.day_of_week, "hora": datas.hour, "minuto": datas.minute,
            "trimestre": datas.quarter, "fim_semana": (datas.day_of_week >= 5).astype(int),
        }
        periodos = {"mes": (12, 1), "dia_semana": (7, 0), "hora": (24, 0),
                    "minuto": (60, 0), "trimestre": (4, 1)}
        resultado = []
        for campo in self.opcoes.campos_data:
            vetor = np.asarray(valores[campo], dtype=float)
            if self.opcoes.datas_ciclicas and campo in periodos:
                periodo, origem = periodos[campo]
                angulo = 2 * np.pi * (vetor - origem) / periodo
                resultado.extend([np.sin(angulo), np.cos(angulo)])
            else:
                resultado.append(vetor)
        return np.column_stack(resultado)

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        return self._componentes(X)

    def get_feature_names_out(self, input_features=None):
        nomes = []
        for campo in self.opcoes.campos_data:
            if self.opcoes.datas_ciclicas and campo in {"mes", "dia_semana", "hora", "minuto", "trimestre"}:
                nomes.extend([f"{self.coluna}_{campo}_seno", f"{self.coluna}_{campo}_cosseno"])
            else:
                nomes.append(f"{self.coluna}_{campo}")
        return np.asarray(nomes, dtype=object)


class _TextoTfidf(TransformerMixin, BaseEstimator):
    def __init__(self, opcoes: PreprocessamentoColuna, coluna: str):
        self.opcoes = opcoes
        self.coluna = coluna

    def fit(self, X, y=None):
        ignoradas = [strip_accents_unicode(palavra.lower()) for palavra in self.opcoes.palavras_ignoradas]
        self.vetorizador_ = TfidfVectorizer(
            max_features=self.opcoes.max_termos, ngram_range=(1, self.opcoes.ngram_max),
            min_df=self.opcoes.min_documentos, stop_words=ignoradas or None,
            strip_accents="unicode", token_pattern=r"(?u)\b\w+\b",
        )
        try:
            self.vetorizador_.fit(np.asarray(X, dtype=object).ravel().tolist())
        except ValueError as erro:
            raise ValueError(f"Coluna '{self.coluna}': não foi possível ajustar TF-IDF: {erro}") from erro
        return self

    def transform(self, X):
        check_is_fitted(self, "vetorizador_")
        return self.vetorizador_.transform(np.asarray(X, dtype=object).ravel().tolist())

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "vetorizador_")
        return self.vetorizador_.get_feature_names_out()


def criar_pipeline_coluna(
    coluna: str, tipo: TipoColuna, opcoes: PreprocessamentoColuna,
    global_escala: str, global_ausentes: str, global_categoricas: bool,
) -> Pipeline:
    try:
        estrategias = {"mediana": "median", "media": "mean", "frequente": "most_frequent", "constante": "constant"}
        escalas = {"padrao": StandardScaler, "minmax": MinMaxScaler, "robusta": RobustScaler}
        imputacao = imputacao_efetiva(tipo, opcoes, global_ausentes)
        if imputacao not in {*estrategias, "erro"}:
            raise ValueError("Imputação inválida.")
        if tipo in {"categorica", "texto", "booleana"} and imputacao in {"mediana", "media"}:
            raise ValueError("Este tipo exige imputação por frequência, constante ou dados completos.")
        escala = global_escala if opcoes.escala == "global" else opcoes.escala
        if escala not in {*escalas, "nenhuma"}:
            raise ValueError("Escalonamento inválido.")
        if tipo not in {"numerica", "data"}:
            if opcoes.escala not in {"global", "nenhuma"}:
                raise ValueError("O escalonamento é aplicável somente a números e componentes de datas.")
            escala = "nenhuma"
        if opcoes.transformacao not in {"nenhuma", "log1p", "yeo_johnson"}:
            raise ValueError("Transformação numérica inválida.")
        if tipo != "numerica" and (opcoes.transformacao != "nenhuma" or opcoes.limites_quantis is not None):
            raise ValueError("Transformações numéricas e limites de outliers exigem uma coluna numérica.")
        if opcoes.limites_quantis is not None:
            inferior, superior = opcoes.limites_quantis
            if not np.isfinite([inferior, superior]).all() or not 0 <= inferior < superior <= 1:
                raise ValueError("Os quantis devem respeitar 0 ≤ inferior < superior ≤ 1.")
        if opcoes.codificacao not in {"global", "onehot", "ordinal", "frequencia"}:
            raise ValueError("Codificação inválida.")
        if tipo != "categorica" and opcoes.codificacao != "global":
            raise ValueError("Codificação de categorias exige uma coluna categórica.")
        if opcoes.frequencia_minima is not None:
            if tipo != "categorica":
                raise ValueError("Agrupar categorias raras exige uma coluna categórica.")
            if not (np.isfinite(opcoes.frequencia_minima) and 0 < opcoes.frequencia_minima < 1):
                raise ValueError("A frequência mínima deve estar entre 0 e 1, exclusive.")
            if not opcoes.rotulo_agrupado.strip():
                raise ValueError("Informe um nome para o grupo de categorias raras.")
            if opcoes.codificacao == "ordinal":
                raise ValueError("Agrupar categorias raras não é compatível com a codificação ordinal.")
        etapas = []
        constante: float | str = opcoes.valor_constante
        if imputacao == "constante":
            if tipo in {"numerica", "booleana"}:
                constante = float(constante)
                if not np.isfinite(constante) or (tipo == "booleana" and constante not in (0, 1)):
                    raise ValueError("A constante deve ser finita e, para booleanos, igual a 0 ou 1.")
            elif tipo == "data":
                constante = float(_datas_em_segundos(pd.Series([constante]), opcoes).iloc[0])
                if not np.isfinite(constante):
                    raise ValueError("Informe uma data constante válida.")
            elif tipo == "texto" and opcoes.ausentes == "global":
                constante = ""
            else:
                constante = str(constante)
        if imputacao != "erro":
            etapas.append(("imputacao", SimpleImputer(
                strategy=estrategias[imputacao],
                fill_value=constante if imputacao == "constante" else None,
                keep_empty_features=True,
            )))
        if tipo == "numerica":
            if opcoes.limites_quantis is not None or opcoes.transformacao == "log1p":
                etapas.append(("transformacao", _TransformacaoNumerica(opcoes, coluna)))
            if opcoes.transformacao == "yeo_johnson":
                etapas.append(("potencia", PowerTransformer(method="yeo-johnson", standardize=False)))
        elif tipo == "data":
            if not opcoes.campos_data or len(set(opcoes.campos_data)) != len(opcoes.campos_data):
                raise ValueError("Selecione componentes de data distintos.")
            if not set(opcoes.campos_data).issubset(CAMPOS_DATA):
                raise ValueError("Componente de data inválido.")
            etapas.append(("componentes", _ComponentesData(opcoes, coluna)))
        elif tipo == "categorica":
            if opcoes.codificacao == "global" and not global_categoricas:
                raise ValueError("Habilite a codificação global ou escolha uma codificação por coluna.")
            if opcoes.frequencia_minima is not None:
                etapas.append((
                    "agrupamento",
                    _AgruparRaras(coluna, opcoes.frequencia_minima, opcoes.rotulo_agrupado.strip()),
                ))
            if opcoes.codificacao == "ordinal":
                if not opcoes.ordem or len(set(opcoes.ordem)) != len(opcoes.ordem):
                    raise ValueError("Informe uma ordem com categorias distintas, do menor para o maior.")
                etapas.append(("codificacao", _Ordinal(opcoes, coluna)))
            elif opcoes.codificacao == "frequencia":
                etapas.append(("codificacao", _Frequencia(coluna)))
            else:
                etapas.append(("codificacao", OneHotEncoder(handle_unknown="ignore", sparse_output=False)))
        elif tipo == "texto":
            if type(opcoes.max_termos) is not int or opcoes.max_termos < 1:
                raise ValueError("O vocabulário deve ter um limite inteiro positivo.")
            if opcoes.ngram_max not in (1, 2) or type(opcoes.min_documentos) is not int or opcoes.min_documentos < 1:
                raise ValueError("Use unigramas/bigramas e uma frequência mínima de documentos positiva.")
            etapas.append(("tfidf", _TextoTfidf(opcoes, coluna)))
        if escala != "nenhuma":
            etapas.append(("escala", escalas[escala]()))
        if not etapas:
            etapas.append(("identidade", "passthrough"))
        return Pipeline(etapas)
    except (ValueError, TypeError, OverflowError) as erro:
        raise ValueError(f"Coluna '{coluna}': {erro}") from erro


def densificar_texto(matriz: np.ndarray | spmatrix | sparray) -> np.ndarray:
    if matriz.shape[0] * matriz.shape[1] > LIMITE_CELULAS_TEXTO:
        raise ValueError(
            "A matriz com TF-IDF ultrapassa cinco milhões de células. "
            "Reduza o limite de termos, o número de colunas de texto ou a quantidade de linhas."
        )
    if isinstance(matriz, (spmatrix, sparray)):
        return matriz.toarray()
    return np.asarray(matriz)
