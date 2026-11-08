import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from db.db import DATABASE
from funcoes.benford import calcular_benford, plotar_benford, qui_quadrado


from funcoes.ia import CONFIG_IA, MODELO, criar_cliente, gerar_sql
from funcoes.notas import consulta_notas, criar_zip_notas, selecionar_notas


@st.cache_resource
def conectar_ia():
    return criar_cliente()

def limpar_download_notas():
    st.session_state.pop("download_notas", None)

def atualizar_segregacoes_notas():
    st.session_state.pop("digitos_notas", None)
    limpar_download_notas()


# Conexão com o banco de dados
db: DATABASE = st.session_state["db"]

st.title("Análise de Benford")
st.caption("Descreva quais gastos dos deputados você quer comparar " \
"com a Lei de Benford.")

with st.sidebar:
    with st.expander("Parâmetros da IA"):
        modelos_disponiveis = [MODELO, 
                               "gemini-2.5-flash", 
                               "gemini-2.5-pro"]

        modelo = st.selectbox(
            "Modelo",
            options=modelos_disponiveis,
            index=modelos_disponiveis.index(MODELO)
        )
        configuracao_ia = {
            "temperature": st.slider(
                "Temperatura",
                min_value=0.0,
                max_value=2.0,
                value=float(CONFIG_IA["temperature"]),
                step=0.1,
            ),
            "top_p": st.slider(
                "Top-p",
                min_value=0.0,
                max_value=1.0,
                value=float(CONFIG_IA["top_p"]),
                step=0.05,
            ),
            "top_k": st.number_input(
                "Top-k",
                min_value=1,
                value=int(CONFIG_IA["top_k"]),
                step=1,
            ),

            "max_output_tokens": st.number_input(
                "Máximo de tokens de saída",
                min_value=1,
                value=int(CONFIG_IA["max_output_tokens"]),
                step=1,
            ),
        }

with st.form("form_prompt"):
    prompt_usuario = st.text_area(
        "O que você quer analisar?",
        placeholder="Ex.: Quero ver a análise de Benford dos gastos de "
        "2025 do PL e do PT, com um gráfico para cada partido.",
        height=100,
    )
    analisar = st.form_submit_button("Analisar", 
                                     type="primary", 
                                     icon=":material/search:")

if analisar and not prompt_usuario.strip():
    st.warning(":warning: Digite o que você quer analisar.")
    st.stop()

elif analisar:
    st.session_state.pop("resultado_analise", None)
    st.session_state.pop("download_notas", None)
    st.session_state.pop("segregacoes_notas", None)
    st.session_state.pop("digitos_notas", None)
    try:
        with st.spinner("Gerando a consulta e calculando os resultados..."):
            sql = gerar_sql(
                cliente=conectar_ia(),
                prompt_usuario=prompt_usuario,
                modelo=modelo,
                configuracao=configuracao_ia,
            )
            df_dados = db.select_query(sql)
            df_benford = calcular_benford(df_dados)
            df_resumo = qui_quadrado(df_benford)
            consulta_notas(sql, [1])
            figuras = plotar_benford(df_benford)
    except Exception as erro:
        st.error(f"Não foi possível fazer a análise: {erro}")
        st.stop()

    for figura in figuras:
        plt.close(figura)
    st.session_state["resultado_analise"] = {
        "sql": sql, 
        "dados": df_dados, 
        "benford": df_benford, 
        "resumo": df_resumo,
    }

if "resultado_analise" in st.session_state:
    resultado = st.session_state["resultado_analise"]
    sql = resultado["sql"]
    df_dados = resultado["dados"]
    df_benford = resultado["benford"]
    df_resumo = resultado["resumo"]

    st.subheader("Resumo do teste qui-quadrado")
    st.caption("Se o QQ for maior que o valor crítico (15,50), "
               "os dados não seguem a Lei de Benford.")
    st.dataframe(df_resumo.round(2), hide_index=True)

    aba_graficos, aba_tabela, aba_dados, aba_sql, aba_notas = \
        st.tabs(
        ["Gráficos", "Tabela de Benford", 
         "Dados da consulta", "SQL gerado", "Notas fiscais"]
    )

    with aba_graficos:
        colunas = st.columns(2)
        for i, figura in enumerate(plotar_benford(df_benford)):
            with colunas[i % 2]:
                st.pyplot(figura)
            plt.close(figura)

    with aba_tabela:
        st.dataframe(df_benford.round(2), 
                     hide_index=True)

    with aba_dados:
        st.dataframe(df_dados, hide_index=True)

    with aba_sql:
        st.code(sql, language="sql")

    with aba_notas:
        st.subheader("Baixar notas fiscais dos dígitos críticos")
        chaves = [
            c for c in df_dados.columns
            if c not in {"primeiro_digito", "total_ocorrencias", "percentual_observado"}
        ]
        dados_selecionados = df_dados
        benford_selecionado = df_benford
        segregacoes_selecionadas = []
        if chaves:
            segregacoes = df_dados[chaves].drop_duplicates().reset_index(drop=True)
            rotulos = [
                ", ".join(
                    f"{coluna} = {'Sem informação' if pd.isna(valor) else valor}"
                    for coluna, valor in zip(chaves, valores)
                )
                for valores in segregacoes.itertuples(index=False, name=None)
            ]
            segregacoes_selecionadas = st.multiselect(
                "Quais segregações você quer baixar?",
                options=list(range(len(segregacoes))),
                default=list(range(len(segregacoes))),
                format_func=lambda indice: rotulos[indice],
                key="segregacoes_notas",
                on_change=atualizar_segregacoes_notas,
            )
            grupos = segregacoes.iloc[segregacoes_selecionadas]
            dados_selecionados = df_dados.merge(grupos, on=chaves, how="inner")
            benford_selecionado = df_benford.merge(grupos, on=chaves, how="inner")
        st.caption(
            "Dígitos ordenados pela contribuição ao qui-quadrado (QQ), somada entre "
            "os grupos selecionados. Um desvio não comprova irregularidade."
        )
        ranking = benford_selecionado.groupby("primeiro_digito", as_index=False).agg(
            QQ=("QQ", "sum"), Ocorrências=("Observado", "sum")
        ).sort_values("QQ", ascending=False)
        st.dataframe(ranking.round(2), hide_index=True)
        opcoes = [int(d) for d in ranking.loc[ranking["Ocorrências"] > 0, "primeiro_digito"]]
        digitos = st.multiselect(
            "Quais dígitos você quer baixar?", options=opcoes, default=opcoes[:3],
            key="digitos_notas", on_change=limpar_download_notas,
        )
        percentual = st.slider(
            "Qual percentual das notas você quer baixar?",
            min_value=1, max_value=100, value=10, format="%d%%",
            on_change=limpar_download_notas,
        )
        metodo = st.radio(
            "Como selecionar as notas?", ["Aleatória", "Maior valor"], horizontal=True,
            on_change=limpar_download_notas,
        )
        st.caption(
            "O percentual é aplicado às notas com link, sem repetir a mesma URL "
            "por dígito e grupo. A quantidade é arredondada para cima. "
            "A amostra aleatória é reproduzível; maior valor usa vlrdocumento."
        )
        notas = None
        if digitos and (not chaves or segregacoes_selecionadas):
            try:
                if "notas" not in resultado:
                    with st.spinner("Carregando notas disponíveis para a prévia..."):
                        resultado["notas"] = db.select_query(consulta_notas(sql, list(range(1, 10))))
                dados_notas = resultado["notas"].merge(
                    dados_selecionados[[*chaves, "primeiro_digito"]].drop_duplicates(),
                    on=[*chaves, "primeiro_digito"], how="inner",
                )
                notas = selecionar_notas(dados_notas, digitos, percentual, metodo, chaves)
            except Exception as erro:
                st.error(f"Não foi possível calcular a quantidade de notas: {erro}")
        else:
            notas = pd.DataFrame()
        if notas is not None:
            quantidade_pdfs = 0 if notas.empty else notas["urldocumento"].nunique()
            st.caption(
                f"Download previsto: {len(notas)} notas selecionadas "
                f"({quantidade_pdfs} PDFs distintos), com {percentual}% por dígito e grupo. "
                "Links indisponíveis podem falhar."
            )
        preparar = st.button("Preparar ZIP", type="primary", disabled=notas is None)

        if preparar:
            st.session_state.pop("download_notas", None)
            if chaves and not segregacoes_selecionadas:
                st.warning("Selecione ao menos uma segregação.")
            elif not digitos:
                st.warning("Selecione ao menos um dígito.")
            elif notas is not None:
                try:
                    with st.spinner("Baixando as notas fiscais..."):
                        if notas.empty:
                            st.warning("Não há notas com link para os dígitos e grupos selecionados.")
                        else:
                            barra = st.progress(0.0, text=f"Notas processadas: 0/{len(notas)}")

                            def atualizar_progresso(concluidas: int, total: int) -> None:
                                barra.progress(
                                    concluidas / total,
                                    text=f"Notas processadas: {concluidas}/{total}",
                                )

                            conteudo, manifesto = criar_zip_notas(notas, progresso=atualizar_progresso)
                            st.session_state["download_notas"] = (conteudo, manifesto)
                except Exception as erro:
                    st.error(f"Não foi possível preparar as notas: {erro}")

        if "download_notas" in st.session_state:
            conteudo, manifesto = st.session_state["download_notas"]
            falhas = manifesto["erro"].ne("")
            sucesso = manifesto.loc[~falhas, "arquivo"].nunique()
            st.info(f"{sucesso} PDFs preparados de {len(manifesto)} notas selecionadas.")
            if falhas.any():
                st.warning(
                    f"{int(falhas.sum())} notas não puderam ser baixadas. "
                    "Os motivos e links estão abaixo e no notas.csv do ZIP."
                )
                st.dataframe(manifesto.loc[falhas, ["urldocumento", "erro"]], hide_index=True)
            if sucesso:
                st.download_button(
                    "Baixar ZIP das notas fiscais", data=conteudo,
                    file_name="notas_fiscais.zip", mime="application/zip", on_click="ignore",
                )