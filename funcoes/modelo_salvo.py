"""Persistência explícita de modelos treinados e predição sem retreinar.

O artefato é um dicionário JSON com os hiperparâmetros, os valores aprendidos pelo
pré-processamento (imputações, quantis, escalas, categorias, vocabulário, PCA etc.) e os
parâmetros do modelo (pesos da rede ou centros do K-means). Carregá-lo não executa código: a
predição é refeita com numpy a partir desses valores.
"""
import dataclasses
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import (
    MinMaxScaler, OneHotEncoder, PowerTransformer, RobustScaler, StandardScaler,
)

from funcoes.preprocessamento_colunas import (
    LIMITE_CELULAS_TEXTO, PreprocessamentoColuna, SelecionarColuna, _AgruparRaras,
    _ComponentesData, _Frequencia, _Ordinal, _TextoTfidf, _TransformacaoNumerica, converter_coluna,
)

VERSAO_FORMATO = 1
TAREFAS = {"regressao", "classificacao", "agrupamento"}
COLUNAS_DE_SAIDA = {
    "__modelo_predicao", "__modelo_probabilidade", "__modelo_grupo", "__modelo_distancia",
    "__modelo_particao",
}
MENSAGEM_INVALIDO = "Modelo salvo inválido ou de versão incompatível."


# --------------------------------------------------------------------------- extração

def _numero(valor) -> float:
    numero = float(valor)
    if not np.isfinite(numero):
        raise ValueError("O modelo contém valores não finitos e não pode ser salvo.")
    return numero


def _lista(valores) -> list:
    matriz = np.asarray(valores, dtype=float)
    if not np.isfinite(matriz).all():
        raise ValueError("O modelo contém valores não finitos e não pode ser salvo.")
    return matriz.tolist()


def _serializar_etapa(etapa) -> dict | None:
    if isinstance(etapa, str) or isinstance(etapa, SelecionarColuna):
        return None  # "passthrough" e seleção de coluna não carregam valores aprendidos
    if isinstance(etapa, SimpleImputer):
        estatistica = etapa.statistics_[0]
        if isinstance(estatistica, (int, float, np.integer, np.floating)):
            return {"etapa": "imputacao", "valor": _numero(estatistica)}
        return {"etapa": "imputacao", "valor": str(estatistica)}
    if isinstance(etapa, _TransformacaoNumerica):
        return {
            "etapa": "transformacao",
            "limites": None if etapa.limites_ is None else _lista(np.ravel(etapa.limites_)),
            "log1p": etapa.opcoes.transformacao == "log1p",
        }
    if isinstance(etapa, PowerTransformer):
        return {"etapa": "potencia", "lambda": _numero(etapa.lambdas_[0])}
    if isinstance(etapa, _ComponentesData):
        return {"etapa": "componentes"}
    if isinstance(etapa, _AgruparRaras):
        return {
            "etapa": "agrupamento", "frequentes": sorted(str(c) for c in etapa.frequentes_),
            "rotulo": etapa.rotulo,
        }
    if isinstance(etapa, _Ordinal):
        return {"etapa": "ordinal", "ordem": [str(c) for c in etapa.opcoes.ordem]}
    if isinstance(etapa, _Frequencia):
        return {
            "etapa": "frequencia",
            "frequencias": {str(c): _numero(v) for c, v in etapa.frequencias_.items()},
        }
    if isinstance(etapa, OneHotEncoder):
        return {"etapa": "onehot", "categorias": [str(c) for c in etapa.categories_[0]]}
    if isinstance(etapa, _TextoTfidf):
        vetorizador = etapa.vetorizador_
        return {
            "etapa": "tfidf",
            "vocabulario": {str(t): int(i) for t, i in vetorizador.vocabulary_.items()},
            "idf": _lista(vetorizador.idf_),
            "ngram_max": int(vetorizador.ngram_range[1]),
            "palavras_ignoradas": [str(p) for p in (vetorizador.stop_words or [])],
        }
    escala = _serializar_escala(etapa)
    if escala is not None:
        return {"etapa": "escala", **escala}
    raise ValueError(f"Etapa de pré-processamento sem suporte para salvar: {type(etapa).__name__}.")


def _serializar_escala(escalador) -> dict | None:
    if isinstance(escalador, StandardScaler):
        return {"tipo": "padrao", "a": _lista(escalador.mean_), "b": _lista(escalador.scale_)}
    if isinstance(escalador, MinMaxScaler):
        return {"tipo": "minmax", "a": _lista(escalador.min_), "b": _lista(escalador.scale_)}
    if isinstance(escalador, RobustScaler):
        return {"tipo": "robusta", "a": _lista(escalador.center_), "b": _lista(escalador.scale_)}
    return None


def _serializar_modelo(estimador) -> dict:
    if isinstance(estimador, (MLPRegressor, MLPClassifier)):
        modelo = {
            "tipo": "mlp", "ativacao": estimador.activation, "saida": estimador.out_activation_,
            "pesos": [_lista(c) for c in estimador.coefs_],
            "vieses": [_lista(i) for i in estimador.intercepts_],
        }
        if isinstance(estimador, MLPClassifier):
            modelo["classes"] = [str(c) for c in estimador.classes_]
        return modelo
    if isinstance(estimador, KMeans):
        return {"tipo": "kmeans", "centros": _lista(estimador.cluster_centers_)}
    raise ValueError("Tipo de modelo sem suporte para salvar.")


def extrair_artefato(
    modelo, preprocessamento, atributos: list[str], tipos: dict[str, str], parametros,
    alvo: str | None, recurso: str, metricas: dict,
) -> dict:
    """Converte o pipeline treinado e as configurações em um dicionário JSON autocontido."""
    if not preprocessamento.colunas:
        raise ValueError("Só modelos treinados com pré-processamento por coluna podem ser salvos.")
    transformador = modelo.named_steps["preprocessamento"]
    pipelines = (
        [p for _, p in transformador.transformer_list] if isinstance(transformador, FeatureUnion)
        else [parte[1] for parte in transformador.transformers_]
    )
    opcoes_por_coluna = dict(preprocessamento.colunas)
    if len(pipelines) != len(atributos):
        raise ValueError("Estrutura de pré-processamento inesperada; o modelo não pode ser salvo.")
    colunas = []
    for coluna, pipeline in zip(atributos, pipelines):
        etapas = [
            serial for _, etapa in pipeline.steps if (serial := _serializar_etapa(etapa)) is not None
        ]
        colunas.append({
            "coluna": coluna, "tipo": tipos[coluna],
            "opcoes": dataclasses.asdict(opcoes_por_coluna[coluna]), "etapas": etapas,
        })
    filtros = []
    for nome in ("variancia", "correlacao"):
        if nome in modelo.named_steps:
            filtros.append({"nome": nome, "suporte": [bool(v) for v in modelo.named_steps[nome].suporte_]})
    pre_processamento: dict = {
        "colunas": colunas, "filtros": filtros, "escala_geral": None, "pca": None,
        "geral": {
            "escala_geral": preprocessamento.escala_geral,
            "variancia_minima": preprocessamento.variancia_minima,
            "correlacao_maxima": preprocessamento.correlacao_maxima,
            "componentes_pca": preprocessamento.componentes_pca,
        },
    }
    if "escala_geral" in modelo.named_steps:
        pre_processamento["escala_geral"] = _serializar_escala(modelo.named_steps["escala_geral"])
    if "pca" in modelo.named_steps:
        pca: PCA = modelo.named_steps["pca"]
        if pca.whiten:
            raise ValueError("PCA com branqueamento não é suportado para salvar.")
        pre_processamento["pca"] = {"media": _lista(pca.mean_), "componentes": _lista(pca.components_)}
    artefato = {
        "versao": VERSAO_FORMATO, "recurso": recurso, "tarefa": parametros.tarefa,
        "criado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "alvo": alvo, "atributos": list(atributos),
        "hiperparametros": dataclasses.asdict(parametros),
        "pre_processamento": pre_processamento,
        "modelo": _serializar_modelo(modelo.named_steps["modelo"]),
        "metricas": {
            nome: (None if valor is None or not np.isfinite(valor) else valor)
            for nome, valor in metricas.items()
        },
    }
    try:
        return json.loads(json.dumps(artefato, allow_nan=False, ensure_ascii=False, default=_para_json))
    except (ValueError, TypeError) as erro:
        raise ValueError(f"O modelo não pôde ser convertido para JSON: {erro}") from erro


def _para_json(objeto):
    if isinstance(objeto, np.generic):
        return objeto.item()
    if isinstance(objeto, np.ndarray):
        return objeto.tolist()
    raise TypeError(f"Objeto do tipo {type(objeto).__name__} não é serializável.")


# --------------------------------------------------------------------------- validação

def opcoes_de_dict(dados: dict) -> PreprocessamentoColuna:
    campos = {campo.name for campo in dataclasses.fields(PreprocessamentoColuna)}
    if not isinstance(dados, dict) or not set(dados) <= campos:
        raise ValueError(MENSAGEM_INVALIDO)
    dados = dict(dados)
    for campo in ("ordem", "campos_data", "palavras_ignoradas"):
        if campo in dados:
            dados[campo] = tuple(dados[campo])
    if dados.get("limites_quantis") is not None:
        dados["limites_quantis"] = tuple(dados["limites_quantis"])
    return PreprocessamentoColuna(**dados)


def validar_artefato(artefato) -> None:
    try:
        if (
            not isinstance(artefato, dict) or artefato.get("versao") != VERSAO_FORMATO
            or artefato.get("tarefa") not in TAREFAS
            or not isinstance(artefato.get("atributos"), list) or not artefato["atributos"]
            or not isinstance(artefato.get("hiperparametros"), dict)
            or not isinstance(artefato.get("pre_processamento"), dict)
            or not isinstance(artefato.get("modelo"), dict)
        ):
            raise ValueError
        colunas = artefato["pre_processamento"]["colunas"]
        if [c["coluna"] for c in colunas] != artefato["atributos"]:
            raise ValueError
        for coluna in colunas:
            opcoes_de_dict(coluna["opcoes"])
            if coluna["tipo"] not in {"numerica", "categorica", "booleana", "data", "texto"}:
                raise ValueError
            for etapa in coluna["etapas"]:
                if etapa["etapa"] not in _ETAPAS:
                    raise ValueError
        modelo = artefato["modelo"]
        if modelo["tipo"] == "mlp":
            if len(modelo["pesos"]) != len(modelo["vieses"]) or not modelo["pesos"]:
                raise ValueError
            if modelo["saida"] not in {"identity", "logistic", "softmax"}:
                raise ValueError
            if artefato["tarefa"] == "classificacao" and len(modelo.get("classes", [])) < 2:
                raise ValueError
        elif modelo["tipo"] != "kmeans" or artefato["tarefa"] != "agrupamento":
            raise ValueError
        if (artefato["tarefa"] == "agrupamento") != (modelo["tipo"] == "kmeans"):
            raise ValueError
    except (KeyError, TypeError, ValueError) as erro:
        raise ValueError(MENSAGEM_INVALIDO) from erro


# --------------------------------------------------------------------------- predição

def _imputar(valores: np.ndarray, valor) -> np.ndarray:
    ausentes = pd.isna(valores)
    if not ausentes.any():
        return valores
    if valores.dtype == object:
        preenchido = valores.copy()
        preenchido[ausentes] = valor
        return preenchido
    return np.where(ausentes, float(valor), valores)


def _yeo_johnson(x: np.ndarray, lmbda: float) -> np.ndarray:
    eps = np.spacing(np.float64(1))
    saida = np.zeros_like(x, dtype=float)
    positivos = x >= 0
    if abs(lmbda) < eps:
        saida[positivos] = np.log1p(x[positivos])
    else:
        saida[positivos] = (np.power(x[positivos] + 1, lmbda) - 1) / lmbda
    if abs(lmbda - 2) > eps:
        saida[~positivos] = -(np.power(-x[~positivos] + 1, 2 - lmbda) - 1) / (2 - lmbda)
    else:
        saida[~positivos] = -np.log1p(-x[~positivos])
    return saida


def _escalar(matriz: np.ndarray, escala: dict) -> np.ndarray:
    a, b = np.asarray(escala["a"], dtype=float), np.asarray(escala["b"], dtype=float)
    if a.shape[0] != matriz.shape[1] or b.shape[0] != matriz.shape[1]:
        raise ValueError(MENSAGEM_INVALIDO)
    if escala["tipo"] == "minmax":
        return matriz * b + a
    if escala["tipo"] in {"padrao", "robusta"}:
        return (matriz - a) / b
    raise ValueError(MENSAGEM_INVALIDO)


def _tfidf(textos: np.ndarray, etapa: dict) -> np.ndarray:
    vocabulario = etapa["vocabulario"]
    if len(textos) * len(vocabulario) > LIMITE_CELULAS_TEXTO:
        raise ValueError(
            "A matriz com TF-IDF ultrapassa cinco milhões de células. Envie menos linhas por vez."
        )
    analisador = TfidfVectorizer(
        ngram_range=(1, int(etapa["ngram_max"])), stop_words=list(etapa["palavras_ignoradas"]) or None,
        strip_accents="unicode", token_pattern=r"(?u)\b\w+\b",
    ).build_analyzer()
    idf = np.asarray(etapa["idf"], dtype=float)
    matriz = np.zeros((len(textos), len(vocabulario)))
    for linha, texto in enumerate(textos):
        for termo in analisador(str(texto)):
            indice = vocabulario.get(termo)
            if indice is not None:
                matriz[linha, indice] += 1
    matriz *= idf
    normas = np.linalg.norm(matriz, axis=1, keepdims=True)
    return np.divide(matriz, normas, out=np.zeros_like(matriz), where=normas > 0)


def _aplicar_etapa(etapa: dict, x: np.ndarray, opcoes: PreprocessamentoColuna, coluna: str) -> np.ndarray:
    tipo = etapa["etapa"]
    if tipo == "transformacao":
        valores = np.asarray(x, dtype=float)
        if etapa["limites"] is not None:
            valores = np.clip(valores, etapa["limites"][0], etapa["limites"][1])
        if etapa["log1p"]:
            if (valores < 0).any():
                raise ValueError(f"Coluna '{coluna}': log1p exige valores não negativos.")
            valores = np.log1p(valores)
        return valores
    if tipo == "potencia":
        return _yeo_johnson(np.asarray(x, dtype=float), float(etapa["lambda"]))
    if tipo == "componentes":
        return _ComponentesData(opcoes, coluna)._componentes(np.asarray(x, dtype=float).reshape(-1, 1))
    if tipo == "agrupamento":
        frequentes = set(etapa["frequentes"])
        return np.asarray([v if v in frequentes else etapa["rotulo"] for v in x], dtype=object)
    if tipo == "ordinal":
        posicoes = {categoria: i for i, categoria in enumerate(etapa["ordem"])}
        return np.asarray([posicoes.get(v, -1) for v in x], dtype=float).reshape(-1, 1)
    if tipo == "frequencia":
        return np.asarray([etapa["frequencias"].get(v, 0.0) for v in x], dtype=float).reshape(-1, 1)
    if tipo == "onehot":
        posicoes = {categoria: i for i, categoria in enumerate(etapa["categorias"])}
        matriz = np.zeros((len(x), len(posicoes)))
        for linha, valor in enumerate(x):
            if valor in posicoes:
                matriz[linha, posicoes[valor]] = 1.0
        return matriz
    if tipo == "tfidf":
        return _tfidf(x, etapa)
    if tipo == "escala":
        return _escalar(np.asarray(x, dtype=float).reshape(len(x), -1), etapa)
    raise ValueError(MENSAGEM_INVALIDO)


_ETAPAS = {
    "imputacao", "transformacao", "potencia", "componentes", "agrupamento", "ordinal",
    "frequencia", "onehot", "tfidf", "escala",
}


def _bloco_da_coluna(dados: pd.DataFrame, configuracao: dict) -> np.ndarray:
    coluna, tipo = configuracao["coluna"], configuracao["tipo"]
    opcoes = opcoes_de_dict(configuracao["opcoes"])
    x = converter_coluna(dados[coluna], tipo, opcoes, coluna).to_numpy()
    if x.dtype != object and np.isinf(x.astype(float)).any():
        raise ValueError(f"Coluna '{coluna}': os valores não podem ser infinitos.")
    verificado = False
    for etapa in configuracao["etapas"]:
        if etapa["etapa"] == "imputacao":
            x = _imputar(x, etapa["valor"])
            continue
        if not verificado:
            _exigir_sem_ausentes(x, coluna)
            verificado = True
        x = _aplicar_etapa(etapa, x, opcoes, coluna)
    _exigir_sem_ausentes(x, coluna)
    return np.asarray(x, dtype=float).reshape(len(dados), -1)


def _exigir_sem_ausentes(x: np.ndarray, coluna: str) -> None:
    if pd.isna(x).any():
        raise ValueError(
            f"Coluna '{coluna}': há valores ausentes e o modelo salvo não define imputação para ela."
        )


def _ativacao(nome: str, z: np.ndarray) -> np.ndarray:
    if nome == "relu":
        return np.maximum(z, 0)
    if nome == "tanh":
        return np.tanh(z)
    if nome == "logistic":
        return expit(z)
    if nome == "identity":
        return z
    raise ValueError(MENSAGEM_INVALIDO)


def _prever_mlp(modelo: dict, matriz: np.ndarray) -> np.ndarray:
    pesos = [np.asarray(p, dtype=float) for p in modelo["pesos"]]
    vieses = [np.asarray(v, dtype=float) for v in modelo["vieses"]]
    if pesos[0].shape[0] != matriz.shape[1]:
        raise ValueError(MENSAGEM_INVALIDO)
    saida = matriz
    for indice, (peso, vies) in enumerate(zip(pesos, vieses)):
        saida = saida @ peso + vies
        if indice < len(pesos) - 1:
            saida = _ativacao(modelo["ativacao"], saida)
    if modelo["saida"] == "logistic":
        return expit(saida)
    if modelo["saida"] == "softmax":
        return softmax(saida, axis=1)
    return saida


def prever(artefato: dict, dados: pd.DataFrame) -> pd.DataFrame:
    """Aplica o pré-processamento e o modelo salvos a novos dados, sem treinar."""
    validar_artefato(artefato)
    if dados.empty:
        raise ValueError("O arquivo de dados não contém linhas.")
    if not dados.columns.is_unique:
        raise ValueError("O arquivo possui nomes de colunas duplicados.")
    ausentes = [c for c in artefato["atributos"] if c not in dados.columns]
    if ausentes:
        raise ValueError(
            "O arquivo não contém as colunas usadas no treinamento: " + ", ".join(ausentes) + "."
        )
    if COLUNAS_DE_SAIDA.intersection(dados.columns):
        raise ValueError("Renomeie as colunas que começam com __modelo_ antes de prever.")
    pre = artefato["pre_processamento"]
    blocos = [_bloco_da_coluna(dados, configuracao) for configuracao in pre["colunas"]]
    matriz = np.hstack(blocos)
    for filtro in pre["filtros"]:
        suporte = np.asarray(filtro["suporte"], dtype=bool)
        if len(suporte) != matriz.shape[1]:
            raise ValueError(MENSAGEM_INVALIDO)
        matriz = matriz[:, suporte]
    if pre["escala_geral"] is not None:
        matriz = _escalar(matriz, pre["escala_geral"])
    if pre["pca"] is not None:
        media = np.asarray(pre["pca"]["media"], dtype=float)
        componentes = np.asarray(pre["pca"]["componentes"], dtype=float)
        if media.shape[0] != matriz.shape[1] or componentes.shape[1] != matriz.shape[1]:
            raise ValueError(MENSAGEM_INVALIDO)
        matriz = (matriz - media) @ componentes.T
    modelo = artefato["modelo"]
    saida = dados.copy()
    if modelo["tipo"] == "kmeans":
        centros = np.asarray(modelo["centros"], dtype=float)
        if centros.shape[1] != matriz.shape[1]:
            raise ValueError(MENSAGEM_INVALIDO)
        distancias = np.linalg.norm(matriz[:, None, :] - centros[None, :, :], axis=2)
        saida["__modelo_grupo"] = distancias.argmin(axis=1)
        saida["__modelo_distancia"] = distancias.min(axis=1)
        return saida
    resposta = _prever_mlp(modelo, matriz)
    if artefato["tarefa"] == "regressao":
        saida["__modelo_predicao"] = resposta.ravel()
        return saida
    classes = np.asarray(modelo["classes"], dtype=object)
    if modelo["saida"] == "logistic":
        positiva = resposta.ravel()
        indices = (positiva > 0.5).astype(int)
        probabilidade = np.where(indices == 1, positiva, 1 - positiva)
    else:
        indices = resposta.argmax(axis=1)
        probabilidade = resposta.max(axis=1)
    saida["__modelo_predicao"] = classes[indices]
    saida["__modelo_probabilidade"] = probabilidade
    return saida


def resumo_artefato(artefato: dict) -> dict:
    return {
        "tarefa": artefato["tarefa"], "alvo": artefato.get("alvo"),
        "atributos": len(artefato["atributos"]), "criado_em": artefato.get("criado_em"),
    }
