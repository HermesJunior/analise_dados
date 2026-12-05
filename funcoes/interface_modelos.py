from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from hashlib import sha256
from typing import Literal
from zipfile import BadZipFile

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from funcoes.modelo_salvo import prever
from funcoes.modelos import (
    ParametrosModelo, Preprocessamento, ProgressoTreino, ResultadoModelo, executar_modelo,
    exportar_predicoes, exportar_resultados, ler_dados, listar_abas,
)
from funcoes.modelos_salvos import carregar_modelo, excluir_modelo, listar_modelos, salvar_modelo
from funcoes.preprocessamento_colunas import (
    AusentesColuna, CAMPOS_DATA, DESCRICAO_EXCLUSAO, DESCRICOES_PERFIS, LIMITE_CATEGORIAS_GRAFICO,
    PERFIS_COLUNA, PreprocessamentoColuna, TIPOS, cardinalidade_categorica, descricao_imputacao,
    detectar_tipo, histograma_numerico, pares_correlacionados, previa_agrupamento,
    previa_numerica, resumo_central, valores_numericos_tratados, variancias,
)
from funcoes.preprocessamento_geral import DESCRICOES_GERAIS, ESCALAS_GERAIS
from funcoes.recursos import RECURSOS, checar_recurso


CORES_REFERENCIA = {"Média": "#d62728", "Mediana": "#2ca02c"}
RESUMO_TAREFAS = {"regressao": "Regressão", "classificacao": "Classificação", "agrupamento": "Agrupamento (K-means)"}


def rotulo_referencia(nome: str, valor: float) -> str:
    # round() + 0.0 evita o rótulo "-0.0" para valores negativos muito pequenos.
    return f"{nome}: {round(valor, 1) + 0.0:.1f}"


def grafico_distribuicao(tabela: pd.DataFrame, media: float, mediana: float) -> alt.LayerChart:
    barras = alt.Chart(tabela).mark_bar(opacity=0.85).encode(
        x=alt.X("Início:Q", title="Valor", scale=alt.Scale(zero=False)), x2="Fim:Q",
        y=alt.Y("Linhas:Q", title="Linhas"), y2=alt.datum(0),
        tooltip=["Faixa", "Linhas"],
    )
    referencias = pd.DataFrame({"Estatística": ["Média", "Mediana"], "Valor": [media, mediana]})
    linhas = alt.Chart(referencias).mark_rule(strokeDash=[6, 4], strokeWidth=2).encode(
        x=alt.X("Valor:Q", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "Estatística:N", title=None,
            scale=alt.Scale(domain=list(CORES_REFERENCIA), range=list(CORES_REFERENCIA.values())),
        ),
        tooltip=["Estatística", alt.Tooltip("Valor:Q", format=".6g")],
    )
    inicio, fim = float(tabela["Início"].min()), float(tabela["Fim"].max())
    camadas = [barras, linhas]
    # Os rótulos ficam acima da área do gráfico, em alturas diferentes: assim as linhas tracejadas
    # não os cruzam e um rótulo não cobre o outro. Perto das bordas o texto é alinhado para dentro.
    for altura, (nome, valor) in zip((-22, -5), (("Média", media), ("Mediana", mediana))):
        posicao = (valor - inicio) / (fim - inicio) if fim > inicio else 0.5
        alinhamento = "left" if posicao < 0.15 else "right" if posicao > 0.85 else "center"
        texto = alt.Chart(pd.DataFrame({
            "Valor": [valor], "Rótulo": [rotulo_referencia(nome, valor)],
        })).mark_text(
            align=alinhamento, baseline="bottom", fontWeight="bold", color=CORES_REFERENCIA[nome],
        ).encode(
            x="Valor:Q", y=alt.value(altura), text="Rótulo:N",
            tooltip=[alt.Tooltip("Valor:Q", format=".6g", title=nome)],
        )
        camadas.append(texto)
    return alt.layer(*camadas).properties(padding={"top": 40, "left": 5, "right": 5, "bottom": 5})


def grafico_agrupamento(projecao: pd.DataFrame) -> alt.Chart:
    pontos = projecao.groupby(["Eixo 1", "Eixo 2", "Grupo"], as_index=False).size()
    pontos = pontos.rename(columns={"size": "Linhas"})
    return alt.Chart(pontos).mark_circle(opacity=0.65).encode(
        x=alt.X("Eixo 1:Q", scale=alt.Scale(zero=False)),
        y=alt.Y("Eixo 2:Q", scale=alt.Scale(zero=False)),
        color=alt.Color("Grupo:N"),
        size=alt.Size("Linhas:Q", scale=alt.Scale(type="sqrt", range=[40, 900]), legend=alt.Legend(title="Linhas no ponto")),
        tooltip=["Grupo", "Linhas", alt.Tooltip("Eixo 1:Q", format=".3f"), alt.Tooltip("Eixo 2:Q", format=".3f")],
    ).properties(height=420)


def _desenhar_histograma(serie: pd.Series, titulo: str) -> None:
    tabela, ignorados = histograma_numerico(serie)
    resumo = resumo_central(serie)
    if tabela.empty or resumo is None:
        st.caption("Distribuição indisponível: a coluna não possui valores numéricos finitos.")
        return
    media, mediana = resumo
    st.caption(titulo)
    st.altair_chart(grafico_distribuicao(tabela, media, mediana), width="stretch")
    st.caption(f"Linhas tracejadas: média = {media:.6g} (vermelha) e mediana = {mediana:.6g} (verde).")
    if ignorados:
        st.caption(f"{ignorados} valores não numéricos ou infinitos não aparecem no gráfico.")


ALTURA_MINIMA_CONFUSAO = 380
ALTURA_MAXIMA_CONFUSAO = 760
ALTURA_POR_CLASSE_CONFUSAO = 110


def grafico_confusao(confusao: pd.DataFrame) -> alt.Chart | alt.LayerChart:
    classes = [str(classe) for classe in confusao.index]
    contagens = confusao.to_numpy(dtype=float)
    totais = contagens.sum(axis=1, keepdims=True)
    proporcoes = np.divide(contagens, totais, out=np.zeros_like(contagens), where=totais > 0)
    linhas = [
        {
            "Classe real": real, "Classe predita": predita, "Linhas": int(contagens[i, j]),
            "% da classe real": float(proporcoes[i, j]), "Acerto": real == predita,
            "Rótulo": f"{int(contagens[i, j])} ({proporcoes[i, j]:.0%})",
        }
        for i, real in enumerate(classes) for j, predita in enumerate(classes)
    ]
    base = alt.Chart(pd.DataFrame(linhas)).encode(
        x=alt.X("Classe predita:N", sort=classes, title="Classe predita (colunas)", axis=alt.Axis(labelAngle=0, labelLimit=140)),
        y=alt.Y("Classe real:N", sort=classes, title="Classe real (linhas)", axis=alt.Axis(labelLimit=140)),
    )
    mapa = base.mark_rect().encode(
        color=alt.Color(
            "% da classe real:Q", title="% da classe real", scale=alt.Scale(domain=[0, 1], scheme="blues"),
            legend=alt.Legend(format="%"),
        ),
        stroke=alt.condition("datum.Acerto", alt.value("#2ca02c"), alt.value("white")),
        strokeWidth=alt.condition("datum.Acerto", alt.value(3), alt.value(1)),
        tooltip=[
            "Classe real", "Classe predita", alt.Tooltip("Linhas:Q", title="Linhas de teste"),
            alt.Tooltip("% da classe real:Q", format=".1%"),
            alt.Tooltip("Acerto:N", title="Predição correta"),
        ],
    )
    titulo = alt.TitleParams(
        text="Matriz de confusão (conjunto de teste)",
        subtitle=["Linhas: classe real · Colunas: classe predita", "Contorno verde: predições corretas (diagonal)"],
        anchor="start", fontSize=14, subtitleFontSize=12,
    )
    altura = min(
        ALTURA_MAXIMA_CONFUSAO, max(ALTURA_MINIMA_CONFUSAO, ALTURA_POR_CLASSE_CONFUSAO * len(classes)),
    )
    if len(classes) > 15:
        return mapa.properties(height=altura, title=titulo)
    texto = base.mark_text(fontSize=12, fontWeight="bold").encode(
        text="Rótulo:N",
        color=alt.condition("datum['% da classe real'] > 0.5", alt.value("white"), alt.value("black")),
    )
    return alt.layer(mapa, texto).properties(height=altura, title=titulo)


def _mostrar_distribuicao_numerica(serie: pd.Series) -> None:
    _desenhar_histograma(serie, "Distribuição da coluna (número de linhas por faixa de valores):")


def _abreviar(valor: float) -> str:
    """Rótulo curto com três algarismos significativos: 99.6M, 66.9k, -62.6, 0.141."""
    for limite, sufixo in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(valor) >= limite:
            return f"{valor / limite:.3g}{sufixo}"
    return f"{valor:.3g}"


def _mapa_de_calor(
    matriz: pd.DataFrame, valor: str, escala: alt.Scale, formato_rotulo, e_forte, formato_tooltip: str,
    legenda: alt.Legend | None = None,
) -> alt.Chart | alt.LayerChart:
    ordem = list(matriz.columns)
    longa = matriz.reset_index(names="Coluna B").melt(
        id_vars="Coluna B", var_name="Coluna A", value_name=valor,
    )
    longa["Rótulo"] = longa[valor].map(lambda v: "" if pd.isna(v) else formato_rotulo(v))
    longa["Forte"] = longa[valor].map(lambda v: False if pd.isna(v) else bool(e_forte(v)))
    destaque = alt.selection_point(
        name="destaque", fields=["Coluna B"], on="pointerover", clear="pointerout",
    )
    base = alt.Chart(longa).encode(
        x=alt.X("Coluna A:N", sort=ordem, title=None, axis=alt.Axis(labelAngle=-45, labelLimit=140)),
        y=alt.Y("Coluna B:N", sort=ordem, title=None, axis=alt.Axis(labelLimit=140)),
    )
    mapa = base.mark_rect().encode(
        color=alt.Color(
            f"{valor}:Q", title=valor, scale=escala,
            legend=legenda if legenda is not None else alt.Undefined,
        ),
        opacity=alt.condition(destaque, alt.value(1), alt.value(0.55)),
        tooltip=["Coluna A", "Coluna B", alt.Tooltip(f"{valor}:Q", format=formato_tooltip)],
    ).add_params(destaque)
    altura = min(700, max(220, 34 * len(ordem)))
    if len(ordem) > 20:
        return mapa.properties(height=altura)
    texto = base.mark_text(fontSize=11 if len(ordem) <= 12 else 9).encode(
        text="Rótulo:N", color=alt.condition("datum.Forte", alt.value("white"), alt.value("black")),
    )
    return alt.layer(mapa, texto).properties(height=altura)


def grafico_correlacao(correlacao: pd.DataFrame) -> alt.Chart | alt.LayerChart:
    return _mapa_de_calor(
        correlacao, "Correlação", alt.Scale(domain=[-1, 1], scheme="redblue", reverse=True),
        lambda v: f"{v:.2f}", lambda v: abs(v) > 0.6, ".3f",
    )


def grafico_covariancia(covariancia: pd.DataFrame) -> alt.Chart | alt.LayerChart:
    valores = covariancia.to_numpy(dtype=float)
    finitos = np.abs(valores[np.isfinite(valores)])
    maximo = float(finitos.max()) if finitos.size and finitos.max() > 0 else 1.0
    fora_da_diagonal = np.abs(valores[np.isfinite(valores) & ~np.eye(len(valores), dtype=bool)])
    fora_da_diagonal = fora_da_diagonal[fora_da_diagonal > 0]
    # A escala symlog é linear perto de zero e logarítmica longe dele: mantém visíveis covariâncias
    # de ordens de grandeza muito diferentes sem perder o sinal. A constante é o primeiro quartil
    # das covariâncias não nulas fora da diagonal.
    constante = float(np.percentile(fora_da_diagonal, 25)) if fora_da_diagonal.size else maximo
    constante = constante if constante > 0 else 1.0
    escala = alt.Scale(
        type="symlog", constant=constante, domain=[-maximo, maximo], scheme="redblue", reverse=True,
    )
    return _mapa_de_calor(
        covariancia, "Covariância", escala, _abreviar,
        lambda v: np.log1p(abs(v) / constante) / np.log1p(maximo / constante) > 0.6, ".6g",
        legenda=alt.Legend(format="~s", titleLimit=200),
    )


def _avisos_da_matriz(
    colunas_exibidas: int, erros: dict[str, str], total: int, calculo: str,
) -> bool:
    for coluna, erro in erros.items():
        st.caption(f"A coluna '{coluna}' ficou fora da matriz: {erro}")
    if colunas_exibidas < 2:
        st.caption(f"São necessárias ao menos duas colunas numéricas ou booleanas para calcular {calculo}.")
        return False
    if total > colunas_exibidas:
        st.caption(
            f"Exibindo as {colunas_exibidas} primeiras de {total} colunas. Exclua colunas "
            "para ver as demais."
        )
    return True


def _mostrar_matrizes_de_associacao(
    dados: pd.DataFrame, colunas: tuple[tuple[str, PreprocessamentoColuna], ...],
) -> None:
    tabela, erros, total = valores_numericos_tratados(dados, colunas)
    correlacao, covariancia = tabela.corr(method="pearson"), tabela.cov()
    with st.expander("Matriz de correlação entre atributos numéricos", expanded=False):
        st.caption(
            "Correlação de Pearson entre as colunas numéricas e booleanas selecionadas, depois do "
            "pré-processamento por coluna (a mesma base usada pelo filtro de correlação). Colunas "
            "categóricas, de data e de texto não aparecem. Passe o mouse sobre as células para ver "
            "os valores e destacar a linha de uma coluna. A matriz usa todas as linhas e serve só "
            "para análise; no treinamento, o filtro usa somente o treino."
        )
        if _avisos_da_matriz(len(correlacao.columns), erros, total, "correlações"):
            st.altair_chart(grafico_correlacao(correlacao), width="stretch")
            st.caption(
                "Valores próximos de 1 ou -1 indicam colunas redundantes: considere usar "
                "'Não utilizar esta coluna' em uma delas ou ative o filtro de correlação. "
                "Colunas constantes não têm correlação definida e aparecem sem cor."
            )
            st.caption("Pares com maior correlação absoluta:")
            st.dataframe(
                pares_correlacionados(correlacao), hide_index=True,
                column_config={"Correlação": st.column_config.NumberColumn(format="%.3f")},
            )
    with st.expander("Matriz de covariância entre atributos numéricos", expanded=False):
        st.caption(
            "Covariância amostral (divisor n − 1) entre as mesmas colunas, depois do pré-processamento "
            "por coluna. Positiva (vermelho): as colunas crescem juntas; negativa (azul): variam em "
            "sentidos opostos. Diferentemente da correlação, a covariância depende da escala, então "
            "colunas com valores grandes dominam; compare colunas na mesma escala ou use a correlação. "
            "A diagonal contém a variância de cada coluna. As cores usam uma escala simétrica "
            "logarítmica (symlog) centrada em zero para manter visíveis covariâncias de ordens de "
            "grandeza diferentes; os valores nas células e nos tooltips são os reais."
        )
        if _avisos_da_matriz(len(covariancia.columns), erros, total, "covariâncias"):
            st.altair_chart(grafico_covariancia(covariancia), width="stretch")
            st.caption("Variância de cada coluna (diagonal da matriz), útil para escolher o limite do filtro de variância:")
            st.dataframe(
                variancias(covariancia), hide_index=True,
                column_config={"Variância": st.column_config.NumberColumn(format="%.6g")},
            )



def _mostrar_distribuicao_transformada(serie: pd.Series, opcoes: PreprocessamentoColuna, coluna: str) -> None:
    transformada, erro = previa_numerica(serie, opcoes, coluna)
    if erro is not None:
        st.caption(f"Prévia da distribuição após o pré-processamento indisponível: {erro}")
    elif transformada is None:
        st.caption("Esta opção não altera os valores da coluna; a distribuição permanece a mesma.")
    else:
        _desenhar_histograma(
            transformada,
            "Distribuição após o pré-processamento (prévia ajustada com todas as linhas; "
            "no treinamento, o ajuste usa só o treino):",
        )


def _mostrar_cardinalidade(serie: pd.Series) -> None:
    tabela, distintas, ausentes = cardinalidade_categorica(serie)
    st.caption(
        f"Cardinalidade: {distintas} categorias distintas"
        + (f" e {ausentes} valores ausentes." if ausentes else ".")
    )
    if tabela.empty:
        return
    if distintas > LIMITE_CATEGORIAS_GRAFICO:
        st.caption(
            f"Exibindo as {LIMITE_CATEGORIAS_GRAFICO} categorias mais frequentes. Com cardinalidade alta, "
            "one-hot gera muitas colunas; considere agrupar as categorias raras ou usar a codificação por frequência."
        )
    st.bar_chart(tabela, x="Categoria", y="Linhas", sort="-Linhas", horizontal=True)


def _configurar_colunas(
    dados: pd.DataFrame, alvo: str | None, chave: str,
) -> tuple[list[str], tuple[tuple[str, PreprocessamentoColuna], ...]]:
    st.caption(
        "Selecione uma opção específica para cada coluna. Os parâmetros são independentes, sem herança global. "
        "Datas e textos no CSV podem ser lidos como categorias: ajuste o tipo quando necessário. "
        "Use 'Não utilizar' para identificadores e atributos irrelevantes."
    )
    if alvo is not None:
        st.caption(f"A coluna-alvo '{alvo}' não é utilizada como atributo nem recebe estes pré-processamentos.")
    atributos = []
    configuracoes = []
    for coluna in dados.columns:
        if coluna == alvo:
            continue
        prefixo = f"{chave}_{sha256(coluna.encode()).hexdigest()}"
        detectado = detectar_tipo(dados[coluna])
        with st.expander(f"Coluna: {coluna}", expanded=False):
            st.caption(
                f"Tipo detectado: {TIPOS[detectado]}. "
                f"Valores ausentes: {int(dados[coluna].isna().sum())}."
            )
            esquerda, direita = st.columns(2)
            with esquerda:
                tipo_configurado = st.selectbox(
                    f"Tipo de tratamento — {coluna}", list(TIPOS), format_func=TIPOS.__getitem__,
                    key=f"{prefixo}_tipo",
                )
            tipo = detectado if tipo_configurado == "automatico" else tipo_configurado
            prefixo = f"{prefixo}_{tipo}"
            perfis = PERFIS_COLUNA[tipo]
            rotulos = {codigo: nome for codigo, (nome, _) in perfis.items()}
            rotulos["excluir"] = "Não utilizar esta coluna"
            with direita:
                perfil = st.selectbox(
                    f"Pré-processamento — {coluna}", list(rotulos),
                    format_func=rotulos.__getitem__, key=f"{prefixo}_perfil",
                )
            if tipo == "numerica":
                _mostrar_distribuicao_numerica(dados[coluna])
            elif tipo == "categorica":
                _mostrar_cardinalidade(dados[coluna])
            if perfil == "excluir":
                st.caption(DESCRICAO_EXCLUSAO)
                continue
            st.caption(DESCRICOES_PERFIS[tipo][perfil])
            opcoes = perfis[perfil][1]
            prefixo = f"{prefixo}_{perfil}"
            if perfil == "ordinal":
                ordem = tuple(valor for valor in st.text_area(
                    f"Ordem das categorias — {coluna}",
                    help="Uma categoria por linha, do menor para o maior. Inclua todas as categorias do treino.",
                    key=f"{prefixo}_ordem",
                ).splitlines() if valor != "")
                opcoes = replace(opcoes, ordem=ordem)
            # Reserva o lugar do gráfico antes dos expanders: ele depende das opções definidas dentro
            # deles, mas os expanders devem ficar sempre no final do expander da coluna.
            area_transformada = st.container() if tipo == "numerica" else None
            if tipo != "booleana" and perfil != "original":
                with st.expander(f"Formas de imputação — {coluna}", expanded=False):
                    imputacoes: dict[AusentesColuna, str] = {
                        "frequente": "Valor mais frequente", "constante": "Valor constante",
                        "erro": "Exigir dados completos",
                    }
                    if tipo in {"numerica", "data"}:
                        imputacoes = {"mediana": "Mediana", "media": "Média", **imputacoes}
                    imputacao = st.selectbox(
                        f"Valores ausentes — {coluna}", list(imputacoes),
                        index=list(imputacoes).index(opcoes.ausentes),
                        format_func=imputacoes.__getitem__, key=f"{prefixo}_ausentes",
                    )
                    st.caption(descricao_imputacao(tipo, imputacao))
                    constante = opcoes.valor_constante
                    if imputacao == "constante":
                        if tipo == "numerica":
                            constante = float(st.number_input(
                                f"Valor constante — {coluna}", value=0.0, key=f"{prefixo}_constante",
                            ))
                        else:
                            constante = st.text_input(
                                f"Valor constante — {coluna}",
                                value="2000-01-01" if tipo == "data" else "(ausente)" if tipo == "categorica" else "",
                                key=f"{prefixo}_constante",
                            )
                    opcoes = replace(opcoes, ausentes=imputacao, valor_constante=constante)
                if perfil == "outliers" or tipo in {"data", "texto"} or opcoes.frequencia_minima is not None:
                    with st.expander(f"Parâmetros da opção — {coluna}", expanded=False):
                        if opcoes.frequencia_minima is not None:
                            percentual = float(st.number_input(
                                f"Frequência mínima para manter a categoria (%) — {coluna}",
                                min_value=0.1, max_value=50.0, value=5.0, step=0.5,
                                key=f"{prefixo}_frequencia_minima",
                            ))
                            rotulo = st.text_input(
                                f"Nome do grupo — {coluna}", value="Outros", key=f"{prefixo}_rotulo_grupo",
                            )
                            opcoes = replace(
                                opcoes, frequencia_minima=percentual / 100, rotulo_agrupado=rotulo,
                            )
                            raras, linhas_raras, distintas = previa_agrupamento(
                                dados[coluna], percentual / 100,
                            )
                            st.caption(
                                f"Prévia com todas as linhas (no treinamento, só o treino é usado): "
                                f"{raras} de {distintas} categorias ficam abaixo do limite e seriam unidas "
                                f"em '{rotulo.strip() or 'Outros'}', somando {linhas_raras} linhas."
                            )
                        if perfil == "outliers":
                            inferior, superior = st.slider(
                                f"Percentis inferior e superior — {coluna}", 0, 100, (1, 99),
                                key=f"{prefixo}_quantis",
                            )
                            opcoes = replace(opcoes, limites_quantis=(inferior / 100, superior / 100))
                        if tipo == "data":
                            formato = st.text_input(
                                f"Formato de data — {coluna}", placeholder="Automático ou, por exemplo, %d/%m/%Y",
                                key=f"{prefixo}_formato",
                            )
                            dia_primeiro = st.checkbox(
                                f"Interpretar dia antes do mês — {coluna}", value=True, key=f"{prefixo}_dia_primeiro",
                            )
                            campos_possiveis = [
                                campo for campo in CAMPOS_DATA
                                if not opcoes.datas_ciclicas or campo in {"mes", "dia_semana", "hora", "minuto", "trimestre"}
                            ]
                            campos = st.multiselect(
                                f"Componentes de data — {coluna}", campos_possiveis,
                                default=list(opcoes.campos_data), format_func=CAMPOS_DATA.__getitem__,
                                key=f"{prefixo}_campos",
                            )
                            st.caption("Datas são convertidas para UTC e imputadas antes da extração de componentes.")
                            opcoes = replace(
                                opcoes, formato_data=formato, dia_primeiro=dia_primeiro, campos_data=tuple(campos),
                            )
                        elif tipo == "texto":
                            max_termos = int(st.number_input(
                                f"Máximo de termos — {coluna}", min_value=1, max_value=10000,
                                value=1000, key=f"{prefixo}_termos",
                            ))
                            min_documentos = int(st.number_input(
                                f"Mínimo de documentos por termo — {coluna}",
                                min_value=1, max_value=len(dados), value=1, key=f"{prefixo}_documentos",
                            ))
                            ignoradas = tuple(valor.strip() for valor in st.text_area(
                                f"Palavras ignoradas — {coluna}", help="Uma palavra por linha; opcional.",
                                key=f"{prefixo}_ignoradas",
                            ).splitlines() if valor.strip())
                            st.caption(
                                "Vocabulário e pesos usam só o treino; palavras novas são ignoradas. "
                                "A matriz combinada com texto tem limite de cinco milhões de células."
                            )
                            opcoes = replace(
                                opcoes, max_termos=max_termos, min_documentos=min_documentos,
                                palavras_ignoradas=ignoradas,
                            )
            if area_transformada is not None:
                with area_transformada:
                    _mostrar_distribuicao_transformada(dados[coluna], opcoes, coluna)
            atributos.append(coluna)
            configuracoes.append((coluna, opcoes))
    st.caption(f"{len(atributos)} colunas serão usadas como atributos de entrada.")
    return atributos, tuple(configuracoes)


def _executar_com_progresso(
    recurso: str, db, usuario: str, dados: pd.DataFrame, atributos: list[str], alvo: str | None,
    parametros: ParametrosModelo, preprocessamento: Preprocessamento,
) -> ResultadoModelo:
    if recurso != "backpropagation":
        with st.spinner("Pré-processando os dados e executando o modelo..."):
            return executar_modelo(db, usuario, dados, atributos, alvo, parametros, preprocessamento)
    # O treinamento roda em outra thread; só a thread principal atualiza a barra (o Streamlit
    # não permite atualizar elementos de outras threads).
    progresso = ProgressoTreino(parametros.iteracoes)
    barra = st.progress(0.0, text=progresso.texto())
    with ThreadPoolExecutor(max_workers=1) as executor:
        futuro = executor.submit(
            executar_modelo, db, usuario, dados, atributos, alvo, parametros, preprocessamento, progresso,
        )
        while not futuro.done():
            wait([futuro], timeout=0.2)
            barra.progress(min(progresso.fracao, 0.99), text=progresso.texto())
        try:
            resultado = futuro.result()
        except BaseException:
            barra.empty()
            raise
    barra.progress(1.0, text=progresso.texto())
    return resultado


def _aba_treinar(recurso: Literal["backpropagation", "kmeans"], db, usuario: str) -> None:
    chave_resultado = f"resultado_{recurso}"
    arquivo = st.file_uploader(
        "Dados para o modelo (CSV ou Excel .xlsx)",
        type=["csv", "xlsx"], key=f"arquivo_{recurso}_{usuario}",
    )
    if arquivo is None:
        st.session_state.pop(chave_resultado, None)
        st.info("Envie um arquivo com uma linha por observação e uma coluna por atributo.")
        return
    conteudo = arquivo.getvalue()
    separador, decimal, codificacao, aba = ",", ".", "utf-8-sig", 0
    try:
        if arquivo.name.lower().endswith(".csv"):
            with st.expander("Leitura do CSV", expanded=False):
                separador = st.selectbox(
                    "Separador", [",", ";", "\t"],
                    format_func=lambda valor: "Tabulação" if valor == "\t" else valor,
                )
                decimal = st.selectbox("Separador decimal", [".", ","])
                codificacao = st.selectbox("Codificação", ["utf-8-sig", "latin-1"])
        else:
            aba = st.selectbox("Planilha do Excel", listar_abas(conteudo))
        dados = ler_dados(
            arquivo.name, conteudo, separador=separador, decimal=decimal,
            codificacao=codificacao, aba=aba,
        )
    except (ValueError, OSError, UnicodeError, BadZipFile, pd.errors.ParserError) as erro:
        st.error(f"Não foi possível ler o arquivo: {erro}")
        return
    if len(dados) < 3:
        st.error("O arquivo deve conter ao menos três linhas de dados.")
        return
    st.caption(f"{len(dados)} linhas e {len(dados.columns)} colunas. Prévia das primeiras 20 linhas:")
    st.dataframe(dados.head(20), hide_index=True)
    tarefas: dict[Literal["regressao", "classificacao"], str] = {
        "regressao": "Regressão", "classificacao": "Classificação",
    }
    tarefa: Literal["regressao", "classificacao", "agrupamento"] = "agrupamento"
    alvo = None
    if recurso == "backpropagation":
        tarefa = st.selectbox("Tarefa", list(tarefas), format_func=tarefas.__getitem__)
        alvo = st.selectbox("Coluna-alvo", list(dados.columns), index=len(dados.columns) - 1)
    else:
        st.info("K-means faz agrupamento não supervisionado: os grupos não são classes conhecidas.")
    with st.expander("Pré-processamento", expanded=False):
        st.subheader("1. Por coluna")
        atributos, colunas = _configurar_colunas(
            dados, alvo, f"colunas_{recurso}_{usuario}_{sha256(conteudo).hexdigest()}",
        )
        if not atributos:
            st.error("Escolha uma opção de pré-processamento em pelo menos uma coluna, sem excluí-la.")
        st.subheader("2. Geral, depois dos tratamentos por coluna")
        _mostrar_matrizes_de_associacao(dados, colunas)
        st.caption(
            "Estas etapas são opcionais, começam desativadas e valem para todos os atributos finais, "
            "na ordem exibida: variância, correlação, escalonamento geral e PCA."
        )
        variancia = correlacao = None
        if st.checkbox("Remover atributos constantes ou de baixa variância"):
            variancia = float(st.number_input(
                "Variância mínima exigida (remove atributos com variância menor ou igual)",
                min_value=0.0, value=0.0, step=0.01, format="%.4f",
            ))
            st.caption(DESCRICOES_GERAIS["variancia"])
        if st.checkbox("Remover atributos altamente correlacionados"):
            correlacao = float(st.slider("Correlação absoluta máxima permitida", 0.5, 0.99, 0.95, 0.01))
            st.caption(DESCRICOES_GERAIS["correlacao"])
        escala_geral = st.selectbox(
            "Escalonamento geral de todas as colunas finais", list(ESCALAS_GERAIS),
            format_func=ESCALAS_GERAIS.__getitem__,
        )
        if escala_geral != "nenhuma":
            st.caption(DESCRICOES_GERAIS["escala"])
        usar_pca = st.checkbox("Usar PCA")
        componentes = (
            int(st.number_input(
                "Número de componentes PCA", min_value=1,
                value=max(1, min(2, len(atributos))), step=1,
            )) if usar_pca else None
        )
        if usar_pca:
            st.caption(DESCRICOES_GERAIS["pca"])
        st.caption(
            "Em tarefas supervisionadas, todos os ajustes são feitos apenas no treino, inclusive "
            "quantis, transformações, TF-IDF, filtros e escalonamento geral. Em K-means, usam todas as linhas."
        )
    with st.expander("Parâmetros do modelo", expanded=False):
        semente = int(st.number_input("Semente aleatória", min_value=0, value=42, step=1))
        iteracoes = int(st.number_input("Máximo de iterações", min_value=1, value=300, step=1))
        if recurso == "backpropagation":
            teste = st.slider("Percentual reservado para teste", 5, 50, 20, 5) / 100
            texto_camadas = st.text_input("Neurônios nas camadas ocultas", value="100,50")
            st.caption("Separe as camadas por vírgulas. Exemplo: 100,50.")
            ativacoes: list[Literal["relu", "tanh", "logistic"]] = ["relu", "tanh", "logistic"]
            otimizadores: list[Literal["adam", "sgd"]] = ["adam", "sgd"]
            ativacao = st.selectbox("Função de ativação", ativacoes)
            otimizador = st.selectbox("Otimizador", otimizadores)
            taxa = float(st.number_input(
                "Taxa de aprendizado", min_value=0.000001, value=0.001, format="%.6f",
            ))
            prioritarias: tuple[str, ...] = ()
            peso_prioritarias = 5.0
            if tarefa == "classificacao":
                classes_do_alvo = sorted(dados[alvo].dropna().astype(str).unique())
                prioritarias = tuple(st.multiselect(
                    "Classes prioritárias (mais importantes de acertar)", classes_do_alvo,
                    key=f"prioritarias_{recurso}_{usuario}_{sha256(conteudo).hexdigest()}_{alvo}",
                    help="Opcional. Deixe vazio para tratar todas as classes igualmente.",
                ))
                if prioritarias:
                    peso_prioritarias = float(st.number_input(
                        "Peso das classes prioritárias", min_value=1.0, max_value=100.0, value=5.0, step=0.5,
                        help="1 equivale a não priorizar; as demais classes têm peso 1.",
                    ))
                st.caption(
                    "Marque as classes em que errar custa mais (por exemplo, a classe de um diagnóstico "
                    "grave). O peso multiplica a importância de cada linha dessas classes no treinamento, "
                    "o que tende a reduzir os erros nelas, e os resultados passam a medir e destacar o "
                    "desempenho nelas. Em troca, o modelo pode errar mais nas demais classes, e pesos muito "
                    "altos podem fazer o modelo prever quase sempre a classe prioritária. Peso 1 equivale "
                    "a não priorizar. Os pesos afetam apenas o treino; o conjunto de teste não é alterado."
                )
            try:
                camadas = tuple(int(valor.strip()) for valor in texto_camadas.split(","))
                if not camadas or any(valor < 1 for valor in camadas):
                    raise ValueError("As camadas devem ter números inteiros positivos.")
            except ValueError as erro:
                st.error(f"Configuração das camadas inválida: {erro}")
                return
            parametros = ParametrosModelo(
                tarefa=tarefa, teste=teste, semente=semente, camadas=camadas,
                ativacao=ativacao, otimizador=otimizador, iteracoes=iteracoes,
                taxa_aprendizado=taxa, classes_prioritarias=prioritarias,
                peso_prioritarias=peso_prioritarias,
            )
        else:
            grupos = int(st.number_input(
                "Número de grupos (k)", min_value=2, max_value=len(dados), value=min(3, len(dados)),
            ))
            parametros = ParametrosModelo(
                tarefa="agrupamento", semente=semente, grupos=grupos, iteracoes=iteracoes,
            )
    preprocessamento = Preprocessamento(
        componentes_pca=componentes, colunas=colunas, escala_geral=escala_geral,
        variancia_minima=variancia, correlacao_maxima=correlacao,
    )
    assinatura = (
        usuario, sha256(conteudo).hexdigest(), separador, decimal, codificacao, aba,
        tuple(atributos), alvo, parametros, preprocessamento,
    )
    anterior = st.session_state.get(chave_resultado)
    if anterior is not None and anterior["assinatura"] != assinatura:
        st.session_state.pop(chave_resultado, None)
    if st.button("Rodar modelo", type="primary", disabled=not atributos):
        st.session_state.pop(chave_resultado, None)
        try:
            resultado = _executar_com_progresso(
                recurso, db, usuario, dados, atributos, alvo, parametros, preprocessamento,
            )
            excel = exportar_resultados(resultado)
        except (ValueError, PermissionError, SQLAlchemyError, OSError) as erro:
            st.error(f"Não foi possível executar o modelo: {erro}")
        else:
            st.session_state[chave_resultado] = {
                "assinatura": assinatura, "resultado": resultado, "excel": excel,
            }
            st.success("Modelo executado. Os resultados estão disponíveis abaixo.")
    armazenado = st.session_state.get(chave_resultado)
    if armazenado is None:
        return
    checar_recurso(recurso)
    resultado = armazenado["resultado"]
    for aviso in resultado.avisos:
        st.warning(aviso)
    st.subheader("Resultados")
    st.caption(
        "As métricas supervisionadas usam apenas as linhas de teste. "
        "O arquivo de resultados identifica as linhas de treino e teste."
        if recurso == "backpropagation" else "As métricas de agrupamento usam todos os dados."
    )
    st.dataframe(pd.DataFrame(
        list(resultado.metricas.items()), columns=["Métrica", "Valor"],
    ), hide_index=True)
    if not resultado.confusao.empty:
        st.subheader("Matriz de confusão")
        st.caption(
            "Cada **linha** é a classe **real** e cada **coluna** é a classe **predita**. A diagonal "
            "(contorno verde) mostra os acertos; fora dela estão os erros, por exemplo a célula na linha "
            "A e coluna B conta linhas reais A previstas como B. As células mostram a contagem de linhas "
            "de teste e o percentual da classe real, e a cor segue esse percentual."
        )
        st.altair_chart(grafico_confusao(resultado.confusao), width="stretch")
        st.subheader("Relatório por classe")
        st.caption(
            "Precisão: das linhas previstas como a classe, quantas eram dela. Revocação (recall): das "
            "linhas reais da classe, quantas foram encontradas. F1: média harmônica das duas. "
            "Suporte: linhas reais da classe no teste."
        )
        st.dataframe(resultado.classificacao)
        if not resultado.prioritarias.empty:
            st.subheader("Desempenho nas classes prioritárias")
            st.caption(
                "Medido no conjunto de teste. Revocação: das linhas reais da classe, quantas foram acertadas. "
                "Precisão: das linhas previstas como a classe, quantas eram dela. A acurácia ponderada "
                "usa o peso de cada classe real."
            )
            st.dataframe(
                resultado.prioritarias, hide_index=True,
                column_config={
                    coluna: st.column_config.NumberColumn(format="percent")
                    for coluna in ("Revocação", "Precisão", "F1")
                },
            )
    if not resultado.curva.empty:
        st.line_chart(resultado.curva, x="Época", y="Perda de treino")
    if not resultado.agrupadas.empty:
        st.subheader("Categorias agrupadas")
        st.caption("Categorias raras unidas em um grupo pelo pré-processamento por coluna, segundo o treino.")
        st.dataframe(
            resultado.agrupadas, hide_index=True,
            column_config={"Proporção no treino": st.column_config.NumberColumn(format="percent")},
        )
    if not resultado.removidos.empty:
        st.subheader("Atributos removidos pelos filtros gerais")
        st.dataframe(resultado.removidos, hide_index=True)
    if not resultado.pca.empty:
        st.subheader("Variância explicada pelo PCA")
        st.dataframe(resultado.pca, hide_index=True)
    if not resultado.grupos.empty:
        st.dataframe(resultado.grupos, hide_index=True)
        if "Eixo 2" in resultado.projecao:
            st.altair_chart(grafico_agrupamento(resultado.projecao), width="stretch")
            if resultado.projecao_variancia is not None:
                st.caption(
                    "Os eixos são os 2 primeiros componentes principais do espaço pré-processado, "
                    f"calculados só para o gráfico (explicam {resultado.projecao_variancia:.0%} da variância). "
                    "O agrupamento usa todos os atributos."
                )
            else:
                st.caption("Eixos: componentes principais do PCA ativado no pré-processamento geral.")
            st.caption(
                "Pontos idênticos se sobrepõem, então o tamanho do círculo indica quantas linhas "
                "ocupam a mesma posição (veja a contagem na dica ao passar o mouse)."
            )
    st.dataframe(resultado.dados, hide_index=True)
    st.download_button(
        "Baixar resultados e métricas Excel", armazenado["excel"],
        file_name=f"{recurso}_resultados.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        on_click="ignore",
    )
    _secao_salvar_modelo(recurso, db, usuario, resultado)


def _secao_salvar_modelo(recurso: str, db, usuario: str, resultado: ResultadoModelo) -> None:
    st.subheader("Salvar modelo para usar depois")
    if resultado.artefato is None:
        st.info(
            "Este modelo não pode ser salvo: "
            + (resultado.artefato_erro or "o pré-processamento por coluna é necessário.")
        )
        return
    st.caption(
        "Guarda os hiperparâmetros, os pesos e todos os valores do pré-processamento (imputação, "
        "limites, categorias, escalonamento, filtros e PCA) em formato JSON no seu cadastro. Na aba "
        "\"Usar um modelo salvo\" você faz predições em novos dados sem treinar de novo. "
        "Os dados de treino não são guardados."
    )
    nome = st.text_input(
        "Nome do modelo", max_chars=80, key=f"nome_modelo_{recurso}_{usuario}",
    )
    if st.button("Salvar modelo", key=f"salvar_modelo_{recurso}_{usuario}"):
        try:
            salvar_modelo(db, usuario, recurso, nome, resultado.artefato)
        except (ValueError, PermissionError, SQLAlchemyError) as erro:
            st.error(f"Não foi possível salvar o modelo: {erro}")
        else:
            st.success(f"Modelo '{' '.join(nome.split())}' salvo. Use-o na aba \"Usar um modelo salvo\".")


def _ler_novos_dados(recurso: str, usuario: str) -> tuple[str, pd.DataFrame] | None:
    arquivo = st.file_uploader(
        "Novos dados para predição (CSV ou Excel .xlsx)", type=["csv", "xlsx"],
        key=f"arquivo_predicao_{recurso}_{usuario}",
    )
    if arquivo is None:
        return None
    conteudo = arquivo.getvalue()
    separador, decimal, codificacao, aba = ",", ".", "utf-8-sig", 0
    try:
        if arquivo.name.lower().endswith(".csv"):
            with st.expander("Leitura do CSV de predição", expanded=False):
                separador = st.selectbox(
                    "Separador do CSV de predição", [",", ";", "\t"],
                    format_func=lambda valor: "Tabulação" if valor == "\t" else valor,
                    key=f"sep_predicao_{recurso}_{usuario}",
                )
                decimal = st.selectbox(
                    "Separador decimal do CSV de predição", [".", ","],
                    key=f"dec_predicao_{recurso}_{usuario}",
                )
                codificacao = st.selectbox(
                    "Codificação do CSV de predição", ["utf-8-sig", "latin-1"],
                    key=f"cod_predicao_{recurso}_{usuario}",
                )
        else:
            aba = st.selectbox(
                "Planilha do Excel de predição", listar_abas(conteudo),
                key=f"aba_predicao_{recurso}_{usuario}",
            )
        dados = ler_dados(
            arquivo.name, conteudo, separador=separador, decimal=decimal,
            codificacao=codificacao, aba=aba,
        )
    except (ValueError, OSError, UnicodeError, BadZipFile, pd.errors.ParserError) as erro:
        st.error(f"Não foi possível ler o arquivo: {erro}")
        return None
    return sha256(conteudo).hexdigest() + f"|{separador}|{decimal}|{codificacao}|{aba}", dados


def _aba_usar_modelo(recurso: Literal["backpropagation", "kmeans"], db, usuario: str) -> None:
    chave_predicao = f"predicao_{recurso}"
    excluido = st.session_state.pop(f"modelo_excluido_{recurso}", None)
    if excluido:
        st.success(f"Modelo '{excluido}' excluído.")
    try:
        modelos = listar_modelos(db, usuario, recurso)
    except (PermissionError, SQLAlchemyError) as erro:
        st.error(f"Não foi possível listar os modelos salvos: {erro}")
        return
    if not modelos:
        st.session_state.pop(chave_predicao, None)
        st.info("Você ainda não tem modelos salvos. Treine um modelo e use \"Salvar modelo\" nos resultados.")
        return
    escolhido = st.selectbox(
        "Modelo salvo", modelos, key=f"modelo_salvo_{recurso}_{usuario}",
        format_func=lambda modelo: f"{modelo['nome']} ({modelo['criado_em']:%d/%m/%Y %H:%M})",
    )
    resumo = escolhido["resumo"]
    with st.expander("Detalhes do modelo salvo", expanded=False):
        st.write(f"**Tarefa:** {RESUMO_TAREFAS.get(resumo['tarefa'], resumo['tarefa'])}")
        if resumo.get("alvo"):
            st.write(f"**Coluna-alvo:** {resumo['alvo']}")
        st.write(f"**Colunas de entrada exigidas:** {resumo['atributos']}")
        if resumo.get("metricas"):
            st.dataframe(pd.DataFrame(
                list(resumo["metricas"].items()), columns=["Métrica (no teste, ao treinar)", "Valor"],
            ), hide_index=True)
    try:
        artefato = carregar_modelo(db, usuario, recurso, escolhido["id"])
    except (ValueError, LookupError, PermissionError, SQLAlchemyError) as erro:
        st.error(f"Não foi possível carregar o modelo: {erro}")
        return
    with st.expander("Colunas exigidas nos novos dados", expanded=False):
        st.write(", ".join(f"`{coluna}`" for coluna in artefato["atributos"]))
        if artefato.get("alvo"):
            st.caption("A coluna-alvo não é necessária nos novos dados.")
    confirmar = st.checkbox(
        "Confirmo a exclusão deste modelo", key=f"confirmar_exclusao_{recurso}_{usuario}_{escolhido['id']}",
    )
    if st.button("Excluir modelo salvo", disabled=not confirmar, key=f"excluir_modelo_{recurso}_{usuario}"):
        try:
            excluir_modelo(db, usuario, recurso, escolhido["id"])
        except (LookupError, PermissionError, SQLAlchemyError) as erro:
            st.error(f"Não foi possível excluir o modelo: {erro}")
        else:
            st.session_state.pop(chave_predicao, None)
            st.session_state[f"modelo_excluido_{recurso}"] = escolhido["nome"]
            st.rerun()
    lido = _ler_novos_dados(recurso, usuario)
    if lido is None:
        st.session_state.pop(chave_predicao, None)
        st.info("Envie um arquivo com as colunas de entrada do modelo para obter as predições.")
        return
    assinatura, novos = lido
    assinatura = (usuario, escolhido["id"], assinatura)
    anterior = st.session_state.get(chave_predicao)
    if anterior is not None and anterior["assinatura"] != assinatura:
        st.session_state.pop(chave_predicao, None)
    st.caption(f"{len(novos)} linhas e {len(novos.columns)} colunas.")
    if st.button("Prever", type="primary", key=f"prever_{recurso}_{usuario}"):
        st.session_state.pop(chave_predicao, None)
        try:
            with st.spinner("Aplicando o modelo salvo..."):
                predicoes = prever(artefato, novos)
                excel = exportar_predicoes(predicoes)
        except (ValueError, PermissionError) as erro:
            st.error(f"Não foi possível prever: {erro}")
        else:
            st.session_state[chave_predicao] = {
                "assinatura": assinatura, "predicoes": predicoes, "excel": excel,
            }
    armazenado = st.session_state.get(chave_predicao)
    if armazenado is None:
        return
    checar_recurso(recurso)
    st.success("Predições geradas sem treinar novamente.")
    st.dataframe(armazenado["predicoes"], hide_index=True)
    st.download_button(
        "Baixar predições Excel", armazenado["excel"], file_name=f"{recurso}_predicoes.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        on_click="ignore", key=f"baixar_predicoes_{recurso}_{usuario}",
    )


def mostrar_pagina_modelo(recurso: Literal["backpropagation", "kmeans"]) -> None:
    db, usuario = checar_recurso(recurso)
    st.title(RECURSOS[recurso])
    st.caption(
        "Treinamento local com scikit-learn. Os dados não são enviados a serviços de IA."
    )
    aba_treino, aba_uso = st.tabs(["Treinar um modelo", "Usar um modelo salvo"])
    with aba_treino:
        _aba_treinar(recurso, db, usuario)
    with aba_uso:
        _aba_usar_modelo(recurso, db, usuario)
