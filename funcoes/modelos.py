import threading
import warnings
from contextlib import nullcontext
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
    mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import (
    FunctionTransformer, MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler,
)

from db.db import DATABASE
from funcoes.modelo_salvo import extrair_artefato
from funcoes.preprocessamento_colunas import (
    PreprocessamentoColuna, SelecionarColuna, TipoColuna, converter_coluna, criar_pipeline_coluna,
    densificar_texto, imputacao_efetiva, resolver_tipo,
)
from funcoes.preprocessamento_geral import (
    ESCALAS_GERAIS, FiltroCorrelacao, FiltroVariancia,
)
from funcoes.recursos import exigir_recurso


@dataclass(frozen=True)
class Preprocessamento:
    escala: Literal["padrao", "minmax", "robusta", "nenhuma"] = "padrao"
    ausentes: Literal["mediana", "media", "frequente", "erro"] = "mediana"
    categoricas: bool = True
    componentes_pca: int | None = None
    colunas: tuple[tuple[str, PreprocessamentoColuna], ...] = ()
    escala_geral: Literal["nenhuma", "padrao", "minmax", "robusta"] = "nenhuma"
    variancia_minima: float | None = None
    correlacao_maxima: float | None = None


@dataclass(frozen=True)
class ParametrosModelo:
    tarefa: Literal["regressao", "classificacao", "agrupamento"]
    teste: float = 0.2
    semente: int = 42
    camadas: tuple[int, ...] = (100, 50)
    ativacao: Literal["relu", "tanh", "logistic"] = "relu"
    otimizador: Literal["adam", "sgd"] = "adam"
    iteracoes: int = 300
    taxa_aprendizado: float = 0.001
    grupos: int = 3
    classes_prioritarias: tuple[str, ...] = ()
    peso_prioritarias: float = 5.0


@dataclass
class ResultadoModelo:
    dados: pd.DataFrame
    metricas: dict[str, float | int | None]
    avisos: list[str] = field(default_factory=list)
    classificacao: pd.DataFrame = field(default_factory=pd.DataFrame)
    confusao: pd.DataFrame = field(default_factory=pd.DataFrame)
    prioritarias: pd.DataFrame = field(default_factory=pd.DataFrame)
    curva: pd.DataFrame = field(default_factory=pd.DataFrame)
    pca: pd.DataFrame = field(default_factory=pd.DataFrame)
    removidos: pd.DataFrame = field(default_factory=pd.DataFrame)
    agrupadas: pd.DataFrame = field(default_factory=pd.DataFrame)
    projecao: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Variância explicada pelos 2 eixos quando a projeção é uma PCA só para visualização.
    projecao_variancia: float | None = None
    grupos: pd.DataFrame = field(default_factory=pd.DataFrame)
    artefato: dict | None = None
    artefato_erro: str | None = None


class ProgressoTreino:
    """Estado compartilhado entre a thread de treinamento e a interface, sem depender do Streamlit."""

    def __init__(self, total: int = 0):
        self.total = total
        self.epoca = 0
        self.fase = "Preparando os dados"
        self.concluido = False

    @property
    def fracao(self) -> float:
        return min(1.0, self.epoca / self.total) if self.total else 0.0

    def texto(self) -> str:
        if self.concluido:
            return f"Treinamento concluído em {self.epoca} de até {self.total} épocas."
        if self.epoca == 0:
            return f"{self.fase}..."
        return f"Treinando: época {self.epoca} de até {self.total}."


class _MonitorEpocas:
    """Lê periodicamente o histórico de perda do MLP, que cresce a cada época durante o `fit`."""

    def __init__(self, estimador, progresso: ProgressoTreino, intervalo: float = 0.05):
        self.estimador = estimador
        self.progresso = progresso
        self.intervalo = intervalo
        self._parar = threading.Event()
        self._thread = threading.Thread(target=self._acompanhar, daemon=True)

    def _acompanhar(self) -> None:
        while not self._parar.wait(self.intervalo):
            self.atualizar()

    def atualizar(self) -> None:
        historico = getattr(self.estimador, "loss_curve_", None)
        if historico is not None:
            self.progresso.fase = "Treinando"
            self.progresso.epoca = len(historico)

    def __enter__(self):
        self.progresso.fase = "Pré-processando os dados"
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._parar.set()
        self._thread.join(timeout=1)
        self.atualizar()


def ler_dados(
    nome: str, conteudo: bytes, *, separador: str = ",", decimal: str = ".",
    codificacao: str = "utf-8-sig", aba: str | int = 0,
) -> pd.DataFrame:
    if not conteudo:
        raise ValueError("O arquivo está vazio.")
    extensao = Path(nome).suffix.lower()
    if extensao == ".csv":
        dados = pd.read_csv(
            BytesIO(conteudo), sep=separador, decimal=decimal, encoding=codificacao,
        )
    elif extensao == ".xlsx":
        dados = pd.read_excel(BytesIO(conteudo), sheet_name=aba, engine="openpyxl")
    else:
        raise ValueError("Envie um arquivo CSV ou Excel no formato .xlsx.")
    dados.columns = dados.columns.map(str)
    if dados.empty or not dados.columns.is_unique:
        raise ValueError("O arquivo deve conter dados e nomes de colunas únicos.")
    return dados


def listar_abas(conteudo: bytes) -> list[str]:
    with pd.ExcelFile(BytesIO(conteudo), engine="openpyxl") as arquivo:
        return arquivo.sheet_names


def _entrada(
    dados: pd.DataFrame, atributos: list[str], configuracao: Preprocessamento,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, TipoColuna]]:
    if not atributos or len(set(atributos)) != len(atributos):
        raise ValueError("Selecione atributos distintos para treinar o modelo.")
    if not dados.columns.is_unique or not set(atributos).issubset(dados.columns):
        raise ValueError("Há atributos ausentes ou nomes de colunas duplicados.")
    entrada = dados[atributos].copy()
    tipos: dict[str, TipoColuna] = {}
    if configuracao.colunas:
        opcoes_colunas = dict(configuracao.colunas)
        if len(opcoes_colunas) != len(configuracao.colunas) or not set(opcoes_colunas).issubset(atributos):
            raise ValueError("Configure apenas atributos selecionados, sem repetir colunas.")
        for coluna in atributos:
            opcoes = opcoes_colunas.get(coluna, PreprocessamentoColuna())
            tipos[coluna] = resolver_tipo(entrada[coluna], opcoes)
            entrada[coluna] = converter_coluna(entrada[coluna], tipos[coluna], opcoes, coluna)
    numericas = entrada.select_dtypes(include="number").columns.tolist()
    categoricas = [coluna for coluna in atributos if coluna not in numericas]
    if numericas and np.isinf(entrada[numericas].to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("Os atributos numéricos não podem conter valores infinitos.")
    for coluna in categoricas:
        entrada[coluna] = entrada[coluna].map(
            lambda valor: np.nan if pd.isna(valor) else str(valor)
        )
    return entrada, numericas, categoricas, tipos


def _preprocessador(
    numericas: list[str], categoricas: list[str], configuracao: Preprocessamento,
    tipos: dict[str, TipoColuna],
) -> ColumnTransformer | FeatureUnion:
    escalas = {"padrao": StandardScaler, "minmax": MinMaxScaler, "robusta": RobustScaler}
    estrategias = {"mediana": "median", "media": "mean", "frequente": "most_frequent"}
    if configuracao.escala not in {*escalas, "nenhuma"}:
        raise ValueError("Escalonamento inválido.")
    if configuracao.ausentes not in {*estrategias, "erro"}:
        raise ValueError("Tratamento de valores ausentes inválido.")
    if configuracao.colunas:
        opcoes_colunas = dict(configuracao.colunas)
        transformadores_colunas = [
            (
                f"coluna_{indice}",
                criar_pipeline_coluna(
                    coluna, tipo, opcoes_colunas.get(coluna, PreprocessamentoColuna()),
                    configuracao.escala, configuracao.ausentes, configuracao.categoricas,
                ),
                [coluna],
            )
            for indice, (coluna, tipo) in enumerate(tipos.items())
        ]
        if "texto" in tipos.values():
            # FeatureUnion preserva texto esparso mesmo quando a densidade chega a 100%.
            return FeatureUnion([
                (nome, Pipeline([("selecionar", SelecionarColuna(colunas[0])), *pipeline.steps]))
                for nome, pipeline, colunas in transformadores_colunas
            ], verbose_feature_names_out=False)
        return ColumnTransformer(
            transformadores_colunas, sparse_threshold=0, verbose_feature_names_out=False,
        )
    if categoricas and not configuracao.categoricas:
        raise ValueError("Habilite a codificação de categorias ou remova os atributos não numéricos.")
    transformadores = []
    if numericas:
        etapas = []
        if configuracao.ausentes != "erro":
            etapas.append(("imputacao", SimpleImputer(strategy=estrategias[configuracao.ausentes])))
        if configuracao.escala != "nenhuma":
            etapas.append(("escala", escalas[configuracao.escala]()))
        transformadores.append(("numericas", Pipeline(etapas) if etapas else "passthrough", numericas))
    if categoricas:
        etapas_categoricas = []
        if configuracao.ausentes != "erro":
            etapas_categoricas.append(("imputacao", SimpleImputer(strategy="most_frequent")))
        etapas_categoricas.append(("codificacao", OneHotEncoder(handle_unknown="ignore", sparse_output=False)))
        transformadores.append(("categoricas", Pipeline(etapas_categoricas), categoricas))
    return ColumnTransformer(transformadores, sparse_threshold=0, verbose_feature_names_out=False)


def _avaliar_prioritarias(
    resultado: ResultadoModelo, reais: np.ndarray, previstas: np.ndarray,
    pesos_classes: dict[str, float], prioritarias: tuple[str, ...], peso: float,
) -> None:
    pesos_teste = np.array([pesos_classes[classe] for classe in reais])
    resultado.metricas["Acurácia ponderada (pesos das classes)"] = float(
        accuracy_score(reais, previstas, sample_weight=pesos_teste)
    )
    linhas = []
    for classe in prioritarias:
        reais_da_classe = reais == classe
        previstas_como_classe = previstas == classe
        acertos = int((reais_da_classe & previstas_como_classe).sum())
        total_real, total_previsto = int(reais_da_classe.sum()), int(previstas_como_classe.sum())
        revocacao = acertos / total_real if total_real else None
        precisao = acertos / total_previsto if total_previsto else None
        f1 = 2 * revocacao * precisao / (revocacao + precisao) if revocacao and precisao else (
            0.0 if revocacao is not None and precisao is not None else None
        )
        linhas.append({
            "Classe": classe, "Peso": peso, "Linhas reais no teste": total_real, "Acertos": acertos,
            "Previstas como a classe": total_previsto, "Revocação": revocacao, "Precisão": precisao, "F1": f1,
        })
        if total_real == 0:
            resultado.avisos.append(
                f"A classe prioritária '{classe}' não tem linhas no conjunto de teste; a revocação é indefinida."
            )
    tabela = pd.DataFrame(linhas)
    resultado.prioritarias = tabela
    reais_prioritarias = int(tabela["Linhas reais no teste"].sum())
    previstas_prioritarias = int(tabela["Previstas como a classe"].sum())
    acertos_totais = int(tabela["Acertos"].sum())
    resultado.metricas["Revocação (classes prioritárias)"] = (
        acertos_totais / reais_prioritarias if reais_prioritarias else None
    )
    resultado.metricas["Precisão (classes prioritárias)"] = (
        acertos_totais / previstas_prioritarias if previstas_prioritarias else None
    )
    if len(prioritarias) == len(pesos_classes):
        resultado.avisos.append(
            "Todas as classes foram marcadas como prioritárias, então o peso é igual para todas e não "
            "altera o treinamento."
        )
    elif peso == 1:
        resultado.avisos.append("O peso 1 equivale a não priorizar nenhuma classe.")


def _categorias_agrupadas(preprocessador) -> pd.DataFrame:
    if isinstance(preprocessador, FeatureUnion):
        pipelines = [pipeline for _, pipeline in preprocessador.transformer_list]
    else:
        pipelines = [parte[1] for parte in preprocessador.transformers_]
    linhas = []
    for pipeline in pipelines:
        etapa = getattr(pipeline, "named_steps", {}).get("agrupamento")
        if etapa is None:
            continue
        for categoria, contagem in etapa.contagens_raras_.items():
            linhas.append((
                etapa.coluna, categoria, int(contagem), contagem / etapa.total_treino_, etapa.rotulo,
            ))
    tabela = pd.DataFrame(
        linhas, columns=["Coluna", "Categoria", "Linhas no treino", "Proporção no treino", "Grupo"],
    )
    return tabela.sort_values(
        ["Coluna", "Linhas no treino", "Categoria"], ascending=[True, False, True], ignore_index=True,
    )


def executar_modelo(
    db: DATABASE, usuario: str, dados: pd.DataFrame, atributos: list[str],
    alvo: str | None, parametros: ParametrosModelo, preprocessamento: Preprocessamento,
    progresso: ProgressoTreino | None = None,
) -> ResultadoModelo:
    if parametros.tarefa not in {"regressao", "classificacao", "agrupamento"}:
        raise ValueError("Tarefa inválida.")
    recurso = "kmeans" if parametros.tarefa == "agrupamento" else "backpropagation"
    exigir_recurso(db, usuario, recurso)
    reservadas = {"__modelo_predicao", "__modelo_particao", "__modelo_grupo", "__modelo_distancia"}
    if reservadas.intersection(dados.columns):
        raise ValueError("Renomeie as colunas que começam com __modelo_ antes de treinar.")
    entrada, numericas, categoricas, tipos = _entrada(dados, atributos, preprocessamento)
    if len(entrada) < 3 or parametros.iteracoes < 1 or parametros.semente < 0:
        raise ValueError("Informe ao menos três linhas, iterações positivas e uma semente não negativa.")
    if preprocessamento.componentes_pca is not None and preprocessamento.componentes_pca < 1:
        raise ValueError("O PCA deve ter ao menos um componente.")
    if preprocessamento.escala_geral not in ESCALAS_GERAIS:
        raise ValueError("Escalonamento geral inválido.")
    variancia = preprocessamento.variancia_minima
    if variancia is not None and not (np.isfinite(variancia) and variancia >= 0):
        raise ValueError("O limite de variância deve ser um número finito não negativo.")
    correlacao = preprocessamento.correlacao_maxima
    if correlacao is not None and not (np.isfinite(correlacao) and 0 < correlacao < 1):
        raise ValueError("O limite de correlação deve estar entre 0 e 1, exclusive.")
    indices = np.arange(len(dados))
    y = None
    prioritarias = tuple(parametros.classes_prioritarias)
    if prioritarias and parametros.tarefa != "classificacao":
        raise ValueError("Classes prioritárias só se aplicam à classificação.")
    if prioritarias and (
        not np.isfinite(parametros.peso_prioritarias) or not 1 <= parametros.peso_prioritarias <= 100
    ):
        raise ValueError("O peso das classes prioritárias deve estar entre 1 e 100.")
    if len(set(prioritarias)) != len(prioritarias):
        raise ValueError("As classes prioritárias não podem se repetir.")
    if parametros.tarefa == "agrupamento":
        if not 2 <= parametros.grupos <= len(entrada):
            raise ValueError("O número de grupos deve estar entre 2 e o número de linhas.")
        treino, teste = indices, np.array([], dtype=int)
        estimador = KMeans(
            n_clusters=parametros.grupos, n_init=10,
            max_iter=parametros.iteracoes, random_state=parametros.semente,
        )
    else:
        if alvo is None or alvo not in dados.columns or alvo in atributos:
            raise ValueError("Selecione uma coluna-alvo que não esteja entre os atributos.")
        if dados[alvo].isna().any():
            raise ValueError("A coluna-alvo contém valores ausentes; corrija-os antes de treinar.")
        if not 0 < parametros.teste < 1:
            raise ValueError("A proporção de teste deve estar entre zero e um.")
        if not parametros.camadas or any(type(n) is not int or n < 1 for n in parametros.camadas):
            raise ValueError("Informe camadas com números inteiros positivos de neurônios.")
        if parametros.ativacao not in {"relu", "tanh", "logistic"} or parametros.otimizador not in {"adam", "sgd"}:
            raise ValueError("Ativação ou otimizador inválido.")
        if not np.isfinite(parametros.taxa_aprendizado) or parametros.taxa_aprendizado <= 0:
            raise ValueError("A taxa de aprendizado deve ser positiva e finita.")
        if parametros.tarefa == "regressao":
            y = pd.to_numeric(dados[alvo], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(y).all():
                raise ValueError("O alvo da regressão deve conter somente números finitos.")
            classe_modelo = MLPRegressor
        else:
            y = dados[alvo].astype(str).to_numpy()
            contagens = pd.Series(y).value_counts()
            if len(contagens) < 2 or contagens.min() < 2:
                raise ValueError("A classificação exige ao menos duas classes e duas linhas por classe.")
            desconhecidas = sorted(set(prioritarias) - set(contagens.index))
            if desconhecidas:
                raise ValueError(
                    f"Classes prioritárias inexistentes na coluna-alvo: {', '.join(desconhecidas)}."
                )
            classe_modelo = MLPClassifier
        treino, teste = train_test_split(
            indices, test_size=parametros.teste, random_state=parametros.semente,
            stratify=y if parametros.tarefa == "classificacao" else None,
        )
        if len(treino) < 2 or len(teste) < 2:
            raise ValueError("A divisão deve reservar ao menos duas linhas para treino e duas para teste.")
        estimador = classe_modelo(
            hidden_layer_sizes=parametros.camadas, activation=parametros.ativacao,
            solver=parametros.otimizador, max_iter=parametros.iteracoes,
            learning_rate_init=parametros.taxa_aprendizado, random_state=parametros.semente,
        )
    entrada_treino = entrada.iloc[treino]
    opcoes_colunas = dict(preprocessamento.colunas)
    vazias = [
        coluna for coluna in entrada_treino.columns[entrada_treino.isna().all()]
        if not preprocessamento.colunas or imputacao_efetiva(
            tipos[coluna], opcoes_colunas.get(coluna, PreprocessamentoColuna()), preprocessamento.ausentes,
        ) != "constante"
    ]
    if vazias:
        raise ValueError(f"Atributos sem valores no conjunto de treino: {', '.join(vazias)}.")
    if preprocessamento.colunas:
        for coluna, tipo in tipos.items():
            if imputacao_efetiva(
                tipo, opcoes_colunas.get(coluna, PreprocessamentoColuna()), preprocessamento.ausentes,
            ) == "erro" and entrada[coluna].isna().any():
                raise ValueError(f"Coluna '{coluna}': há valores ausentes; escolha uma imputação.")
    elif preprocessamento.ausentes == "erro" and entrada.isna().any().any():
        raise ValueError("Há valores ausentes nos atributos. Escolha um método de imputação.")
    etapas = [("preprocessamento", _preprocessador(numericas, categoricas, preprocessamento, tipos))]
    if "texto" in tipos.values():
        etapas.append(("texto_denso", FunctionTransformer(densificar_texto, validate=False)))
    if variancia is not None:
        etapas.append(("variancia", FiltroVariancia(variancia)))
    if correlacao is not None:
        etapas.append(("correlacao", FiltroCorrelacao(correlacao)))
    if preprocessamento.escala_geral != "nenhuma":
        escalas_gerais = {"padrao": StandardScaler, "minmax": MinMaxScaler, "robusta": RobustScaler}
        etapas.append(("escala_geral", escalas_gerais[preprocessamento.escala_geral]()))
    if preprocessamento.componentes_pca is not None:
        etapas.append(("pca", PCA(n_components=preprocessamento.componentes_pca, svd_solver="full")))
    etapas.append(("modelo", estimador))
    modelo = Pipeline(etapas)
    pesos_classes: dict[str, float] = {}
    argumentos_ajuste = {}
    if prioritarias:
        todas_as_classes = set(y)
        pesos_classes = {
            classe: parametros.peso_prioritarias if classe in prioritarias else 1.0
            for classe in sorted(todas_as_classes)
        }
        argumentos_ajuste["modelo__sample_weight"] = np.array([pesos_classes[classe] for classe in y[treino]])
    monitor = (
        _MonitorEpocas(estimador, progresso)
        if progresso is not None and parametros.tarefa != "agrupamento" else nullcontext()
    )
    if progresso is not None:
        progresso.total = parametros.iteracoes
    with warnings.catch_warnings(record=True) as capturados:
        warnings.simplefilter("always")
        with monitor:
            modelo.fit(entrada_treino, y[treino] if y is not None else None, **argumentos_ajuste)
        previsoes = modelo.predict(entrada)
        resultado = ResultadoModelo(dados=dados.copy(), metricas={"Linhas": len(dados)})
        transformados = modelo[:-1].transform(entrada)
        if preprocessamento.colunas or variancia is not None or correlacao is not None:
            resultado.metricas["Atributos após pré-processamento"] = transformados.shape[1]
        if any(opcoes.frequencia_minima is not None for _, opcoes in preprocessamento.colunas):
            resultado.agrupadas = _categorias_agrupadas(modelo.named_steps["preprocessamento"])
            resultado.metricas["Categorias agrupadas"] = len(resultado.agrupadas)
        if variancia is not None or correlacao is not None:
            primeiro = modelo.named_steps["variancia" if variancia is not None else "correlacao"]
            try:
                nomes = np.asarray(modelo.named_steps["preprocessamento"].get_feature_names_out(), dtype=object)
            except (AttributeError, ValueError):
                nomes = np.asarray([f"atributo_{i + 1}" for i in range(primeiro.n_features_in_)], dtype=object)
            removidos = []
            for etapa, motivo in (("variancia", "Variância baixa"), ("correlacao", "Correlação alta")):
                if etapa in modelo.named_steps:
                    suporte = modelo.named_steps[etapa].suporte_
                    removidos.extend((nome, motivo) for nome in nomes[~suporte])
                    nomes = nomes[suporte]
            resultado.removidos = pd.DataFrame(removidos, columns=["Atributo", "Motivo"])
            resultado.metricas["Atributos removidos"] = len(removidos)
        if preprocessamento.componentes_pca is not None:
            pca = modelo.named_steps["pca"]
            resultado.pca = pd.DataFrame({
                "Componente": np.arange(1, len(pca.explained_variance_ratio_) + 1),
                "Variância explicada": pca.explained_variance_ratio_,
                "Variância acumulada": np.cumsum(pca.explained_variance_ratio_),
            })
        if parametros.tarefa == "agrupamento":
            resultado.dados["__modelo_grupo"] = previsoes
            distancias = estimador.transform(transformados)
            resultado.dados["__modelo_distancia"] = distancias.min(axis=1)
            quantidade_grupos = len(np.unique(previsoes))
            resultado.metricas.update({"Grupos": quantidade_grupos, "Inércia": float(estimador.inertia_)})
            if 1 < quantidade_grupos < len(dados):
                resultado.metricas["Silhueta"] = float(silhouette_score(transformados, previsoes))
            else:
                resultado.metricas["Silhueta"] = None
                resultado.avisos.append("A silhueta não é definida para esta quantidade de grupos distintos.")
            resultado.grupos = pd.Series(previsoes).value_counts().sort_index().rename_axis("Grupo").reset_index(name="Linhas")
        else:
            resultado.dados["__modelo_predicao"] = previsoes
            particoes = np.full(len(dados), "treino", dtype=object)
            particoes[teste] = "teste"
            resultado.dados["__modelo_particao"] = particoes
            resultado.metricas.update({"Treino": len(treino), "Teste": len(teste)})
            if parametros.tarefa == "regressao":
                resultado.metricas.update({
                    "MAE": float(mean_absolute_error(y[teste], previsoes[teste])),
                    "RMSE": float(root_mean_squared_error(y[teste], previsoes[teste])),
                    "R²": float(r2_score(y[teste], previsoes[teste])) if np.ptp(y[teste]) > 0 else None,
                })
                if resultado.metricas["R²"] is None:
                    resultado.avisos.append("R² indisponível: o alvo é constante no conjunto de teste.")
            else:
                resultado.metricas.update({
                    "Acurácia": float(accuracy_score(y[teste], previsoes[teste])),
                    "Acurácia balanceada": float(balanced_accuracy_score(y[teste], previsoes[teste])),
                })
                classes = estimador.classes_
                resultado.confusao = pd.DataFrame(
                    confusion_matrix(y[teste], previsoes[teste], labels=classes),
                    index=pd.Index(classes, name="Real"), columns=pd.Index(classes, name="Predito"),
                )
                resultado.classificacao = pd.DataFrame(
                    classification_report(y[teste], previsoes[teste], output_dict=True, zero_division=0)
                ).T
                if prioritarias:
                    _avaliar_prioritarias(resultado, y[teste], previsoes[teste], pesos_classes, prioritarias, parametros.peso_prioritarias)
            resultado.curva = pd.DataFrame({
                "Época": np.arange(1, len(estimador.loss_curve_) + 1),
                "Perda de treino": estimador.loss_curve_,
            })
        eixos = transformados
        if preprocessamento.componentes_pca is None and transformados.shape[1] > 2:
            # Sem PCA, as duas primeiras colunas seriam apenas dois atributos quaisquer.
            visual = PCA(n_components=2, svd_solver="full").fit(transformados)
            eixos = visual.transform(transformados)
            resultado.projecao_variancia = float(visual.explained_variance_ratio_.sum())
        colunas_projecao = [f"Eixo {i + 1}" for i in range(min(2, eixos.shape[1]))]
        resultado.projecao = pd.DataFrame(eixos[:, :len(colunas_projecao)], columns=colunas_projecao)
        if parametros.tarefa == "agrupamento":
            resultado.projecao["Grupo"] = previsoes.astype(str)
    resultado.avisos.extend(str(aviso.message) for aviso in capturados)
    try:
        resultado.artefato = extrair_artefato(
            modelo, preprocessamento, atributos, tipos, parametros, alvo,
            "kmeans" if parametros.tarefa == "agrupamento" else "backpropagation", resultado.metricas,
        )
    except ValueError as erro:
        resultado.artefato_erro = str(erro)
    if progresso is not None:
        progresso.concluido = True
    return resultado


def _texto_seguro(valor):
    if isinstance(valor, str) and valor.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + valor
    return valor


def confusao_rotulada(confusao: pd.DataFrame) -> pd.DataFrame:
    """Matriz de confusão com eixos nomeados (linhas = real, colunas = predito) e totais."""
    tabela = confusao.copy()
    tabela.index = pd.Index([f"Real: {classe}" for classe in confusao.index])
    tabela.columns = pd.Index([f"Predito: {classe}" for classe in confusao.columns])
    tabela["Total real"] = tabela.sum(axis=1)
    tabela.loc["Total predito"] = tabela.sum(axis=0)
    tabela.index.name = "Linhas: classe real ↓ · Colunas: classe predita →"
    return tabela


def exportar_predicoes(predicoes: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as arquivo:
        predicoes.to_excel(arquivo, sheet_name="Predicoes", index=False)
        for linha in arquivo.book["Predicoes"]:
            for celula in linha:
                celula.value = _texto_seguro(celula.value)
    return buffer.getvalue()


def exportar_resultados(resultado: ResultadoModelo) -> bytes:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as arquivo:
        resultado.dados.to_excel(arquivo, sheet_name="Resultados", index=False)
        pd.DataFrame(
            list(resultado.metricas.items()), columns=["Métrica", "Valor"]
        ).to_excel(arquivo, sheet_name="Metricas", index=False)
        for nome, tabela in (
            ("Classificacao", resultado.classificacao),
            ("Confusao", confusao_rotulada(resultado.confusao) if not resultado.confusao.empty else resultado.confusao),
            ("Treinamento", resultado.curva), ("PCA", resultado.pca), ("Grupos", resultado.grupos),
            ("Atributos removidos", resultado.removidos), ("Categorias agrupadas", resultado.agrupadas),
            ("Classes prioritarias", resultado.prioritarias),
        ):
            if not tabela.empty:
                tabela.to_excel(arquivo, sheet_name=nome, index=nome in {"Classificacao", "Confusao"})
        if resultado.avisos:
            pd.DataFrame({"Aviso": resultado.avisos}).to_excel(arquivo, sheet_name="Avisos", index=False)
        for planilha in arquivo.book.worksheets:
            for linha in planilha:
                for celula in linha:
                    celula.value = _texto_seguro(celula.value)
    return buffer.getvalue()
