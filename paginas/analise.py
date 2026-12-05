import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from functools import partial
from db.db import DATABASE
from funcoes.benford import calcular_benford, plotar_benford, qui_quadrado


from funcoes.ia import CONFIG_IA, MODELO, criar_cliente, gerar_sql
from funcoes.notas import consulta_notas, criar_zip_notas, selecionar_notas
from funcoes.notas_usuario import (
    CAMPOS_PADRAO, CampoNota, ProcessamentoNotas, criar_tabela,
    ler_nota_local, listar_campos, listar_tabelas, preparar_notas_locais, schema_notas,
)

processamento: ProcessamentoNotas | None = st.session_state.get("processamento_notas")
processando_notas = processamento is not None and processamento.ativo


@st.cache_resource
def conectar_ia():
    return criar_cliente()

def limpar_download_notas():
    st.session_state.pop("download_notas", None)

def limpar_arquivos_notas():
    st.session_state["versao_arquivos_notas"] = (
        st.session_state.get("versao_arquivos_notas", 0) + 1
    )

def atualizar_segregacoes_notas():
    st.session_state.pop("digitos_notas", None)
    limpar_download_notas()


@st.fragment(run_every="500ms" if processando_notas else None)
def mostrar_processamento_notas():
    processamento: ProcessamentoNotas = st.session_state["processamento_notas"]
    if processamento.ativo:
        if st.button("Cancelar processamento", icon=":material/cancel:"):
            processamento.cancelar()
            st.rerun()
        st.caption(
            "Ao cancelar, as notas já adicionadas são mantidas. "
            "Uma requisição já enviada ao Gemini pode continuar e gerar custos, "
            "mas seu resultado será descartado."
        )
        sucessos_anteriores = processamento.sucessos
        processamento.atualizar(db)
        if processamento.sucessos > sucessos_anteriores:
            st.session_state.pop("resultado_analise", None)
        if not processamento.ativo:
            if processamento.sucessos == processamento.total:
                st.session_state["versao_formulario_notas"] = (
                    st.session_state.get("versao_formulario_notas", 0) + 1
                )
            st.rerun()
    st.progress(
        processamento.processados / processamento.total,
        text=f"Processados: {processamento.processados}/{processamento.total}",
    )
    for nome, erro in processamento.erros:
        st.error(f"Não foi possível processar {nome}: {erro}")
    if processamento.cancelado:
        st.info("Processamento cancelado. Nenhum documento pendente será adicionado.")
        st.caption(
            f"{processamento.total - processamento.sucessos} documento(s) disponíveis no ZIP: "
            "os pendentes e os que falharam. Notas já adicionadas não são incluídas."
        )
        try:
            zip_pendentes = processamento.criar_zip_pendentes()
        except (OSError, ValueError, RuntimeError) as erro:
            st.error(f"Não foi possível preparar o ZIP dos documentos não processados: {erro}")
        else:
            st.download_button(
                "Baixar ZIP dos documentos não processados",
                data=zip_pendentes,
                file_name="documentos_nao_processados.zip",
                mime="application/zip",
                on_click="ignore",
            )
    if not processamento.ativo and processamento.sucessos:
        if not processamento.cancelado and processamento.sucessos == processamento.total:
            st.success(
                "Processamento concluído com sucesso! "
                f"{processamento.sucessos} documento(s) inseridos na tabela do PostgreSQL, "
                f"com {processamento.linhas_inseridas} linha(s)."
            )
        else:
            st.success(
                f"{processamento.sucessos} documento(s) adicionados à tabela, "
                f"com {processamento.linhas_inseridas} linha(s)."
            )


# Conexão com o banco de dados
db: DATABASE = st.session_state["db"]

st.title("Análise de Benford")
st.caption("Analise os gastos dos deputados ou notas fiscais de suas tabelas.")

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

usuario = st.session_state["usuario"]["usuario"]
try:
    tabelas_usuario = listar_tabelas(db, usuario)
except Exception as erro:
    st.error(f"Não foi possível carregar suas tabelas de notas: {erro}")
    tabelas_usuario = []

with st.expander("Criar tabela e enviar notas"):
    with st.form("criar_tabela_notas"):
        nome_nova_tabela = st.text_input("Nome da nova tabela")
        st.caption(
            "Informe abaixo o nome e a descrição de cada coluna a extrair. "
            "O valor para Benford é extraído separadamente: o total da nota "
            "ou o total de cada item, conforme a opção no envio. O nome e o "
            "caminho do arquivo são registrados automaticamente. Para extrair "
            "itens, inclua colunas como descrição do item e quantidade."
        )
        colunas_personalizadas = st.data_editor(
            pd.DataFrame(columns=["nome", "descricao"]),
            num_rows="dynamic",
            hide_index=True,
            column_config={
                "nome": st.column_config.TextColumn("Nome da coluna"),
                "descricao": st.column_config.TextColumn("O que extrair"),
            },
            key="novas_colunas_notas",
        )
        st.caption(
            "A coluna chamada data é do tipo data; as demais são textos. "
            "Use nomes iniciados por letra minúscula, com letras minúsculas, "
            "números e sublinhado."
        )
        criar = st.form_submit_button("Criar tabela")
    if criar:
        try:
            campos_novos: list[CampoNota] = []
            for linha in colunas_personalizadas.to_dict("records"):
                nome = "" if pd.isna(linha["nome"]) else str(linha["nome"]).strip()
                descricao = "" if pd.isna(linha["descricao"]) else str(linha["descricao"]).strip()
                if not nome and not descricao:
                    continue
                campo_padrao = CAMPOS_PADRAO.get(nome)
                tipo = campo_padrao["tipo"] if campo_padrao else "texto"
                campos_novos.append({"nome": nome, "descricao": descricao, "tipo": tipo})
            criar_tabela(db, usuario, nome_nova_tabela, campos_novos)
        except Exception as erro:
            st.error(f"Não foi possível criar a tabela: {erro}")
        else:
            st.success("Tabela criada. Selecione-a abaixo para enviar notas.")
            st.rerun()

    if tabelas_usuario:
        tabelas_por_id = {tabela["id"]: tabela for tabela in tabelas_usuario}
        destino = st.selectbox(
            "Tabela para receber as notas", options=list(tabelas_por_id),
            format_func=lambda identificador: tabelas_por_id[identificador]["nome"],
        )
        try:
            campos_destino = listar_campos(db, usuario, destino)
        except Exception as erro:
            st.error(f"Não foi possível carregar as colunas da tabela: {erro}")
            campos_destino = None
        if campos_destino is not None:
            st.caption(
                "Colunas fixas desta tabela: "
                + ", ".join([campo["nome"] for campo in campos_destino] + ["valor total"])
            )
        versao_formulario = st.session_state.get("versao_formulario_notas", 0)
        versao_arquivos = st.session_state.get("versao_arquivos_notas", 0)
        with st.form(f"enviar_notas_usuario_{versao_formulario}"):
            documentos = st.file_uploader(
                "Notas fiscais (PDF ou imagem)",
                type=["pdf", "png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                help="Até 14 MiB por arquivo. O processamento pode gerar custos.",
                key=f"documentos_notas_{versao_formulario}_{versao_arquivos}",
            )
            consentimento = st.checkbox(
                "Tenho autorização para enviar estes documentos ao Google Gemini."
            )
            por_item = st.checkbox(
                "Extrair uma linha por item da nota",
                disabled=processando_notas,
                help="Usa o valor total de cada item para Benford e repete os dados "
                "gerais da nota. Desmarcado: uma linha com o total da nota. "
                "Prefira tabelas separadas para não misturar itens e notas completas.",
            )
            coluna_enviar, coluna_limpar = st.columns(2)
            with coluna_enviar:
                enviar = st.form_submit_button(
                    "Extrair e adicionar notas",
                    disabled=campos_destino is None or processando_notas,
                )
            with coluna_limpar:
                st.form_submit_button(
                    "Limpar arquivos selecionados",
                    icon=":material/delete_sweep:",
                    disabled=processando_notas,
                    on_click=limpar_arquivos_notas,
                )
        if enviar:
            if not documentos or not consentimento or campos_destino is None:
                st.warning("Selecione documentos e confirme a autorização para envio.")
            else:
                try:
                    st.session_state["processamento_notas"] = ProcessamentoNotas(
                        conectar_ia(), usuario, destino,
                        [(documento.name, documento.getvalue()) for documento in documentos],
                        modelo, campos_destino,
                        por_item=por_item,
                    )
                except Exception as erro:
                    st.error(f"Não foi possível iniciar o processamento: {erro}")
                else:
                    st.rerun()
    else:
        st.info("Crie uma tabela para enviar documentos.")

    if "processamento_notas" in st.session_state:
        mostrar_processamento_notas()

tabelas_por_id = {tabela["id"]: tabela for tabela in tabelas_usuario}
origem = st.selectbox(
    "Tabela para análise",
    options=[None, *tabelas_por_id],
    format_func=lambda identificador: (
        "Gastos dos deputados (base pública)"
        if identificador is None else tabelas_por_id[identificador]["nome"]
    ),
)
identidade_analise = (usuario, origem)
resultado_anterior = st.session_state.get("resultado_analise")
if resultado_anterior and resultado_anterior.get("identidade") != identidade_analise:
    for chave in ("resultado_analise", "download_notas", "segregacoes_notas", "digitos_notas"):
        st.session_state.pop(chave, None)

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
            argumentos = {}
            if origem is not None:
                campos_analise = listar_campos(db, usuario, origem)
                argumentos["schema_tabela"] = schema_notas(
                    tabelas_por_id[origem], campos_analise,
                )
            sql = gerar_sql(
                cliente=conectar_ia(),
                prompt_usuario=prompt_usuario,
                modelo=modelo,
                configuracao=configuracao_ia,
                **argumentos,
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
        "identidade": identidade_analise,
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
        coluna_arquivo = "urldocumento" if origem is None else "caminho_local"
        pastas_notas = []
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
            "O percentual é aplicado às notas com "
            + ("link" if origem is None else "arquivo local")
            + ", sem repetir o mesmo documento por dígito e grupo. "
            "A quantidade é arredondada para cima. A amostra aleatória é "
            "reproduzível; maior valor usa vlrdocumento."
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
                if origem is not None:
                    dados_notas, pastas_notas = preparar_notas_locais(
                        db, usuario, origem, dados_notas,
                    )
                notas = selecionar_notas(
                    dados_notas, digitos, percentual, metodo, chaves,
                    coluna_arquivo=coluna_arquivo,
                )
            except Exception as erro:
                st.error(f"Não foi possível calcular a quantidade de notas: {erro}")
        else:
            notas = pd.DataFrame()
        if notas is not None:
            quantidade_arquivos = 0 if notas.empty else notas[coluna_arquivo].nunique()
            st.caption(
                f"Download previsto: {len(notas)} notas selecionadas "
                f"({quantidade_arquivos} arquivos distintos), com {percentual}% por dígito e grupo. "
                "Documentos indisponíveis podem falhar."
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
                    with st.spinner("Preparando as notas fiscais..."):
                        if notas.empty:
                            st.warning("Não há notas com documento para os dígitos e grupos selecionados.")
                        else:
                            barra = st.progress(0.0, text=f"Notas processadas: 0/{len(notas)}")

                            def atualizar_progresso(concluidas: int, total: int) -> None:
                                barra.progress(
                                    concluidas / total,
                                    text=f"Notas processadas: {concluidas}/{total}",
                                )

                            leitor = (
                                partial(ler_nota_local, pastas=pastas_notas)
                                if origem is not None else None
                            )
                            conteudo, manifesto = criar_zip_notas(
                                notas, progresso=atualizar_progresso,
                                coluna_arquivo=coluna_arquivo, ler_arquivo=leitor,
                            )
                            st.session_state["download_notas"] = (conteudo, manifesto)
                except Exception as erro:
                    st.error(f"Não foi possível preparar as notas: {erro}")

        if "download_notas" in st.session_state:
            conteudo, manifesto = st.session_state["download_notas"]
            falhas = manifesto["erro"].ne("")
            sucesso = manifesto.loc[~falhas, "arquivo"].nunique()
            st.info(f"{sucesso} arquivos preparados de {len(manifesto)} notas selecionadas.")
            if falhas.any():
                st.warning(
                    f"{int(falhas.sum())} notas não puderam ser baixadas. "
                    "Os motivos e referências estão abaixo e no notas.csv do ZIP."
                )
                st.dataframe(manifesto.loc[falhas, [coluna_arquivo, "erro"]], hide_index=True)
            if sucesso:
                st.download_button(
                    "Baixar ZIP das notas fiscais", data=conteudo,
                    file_name="notas_fiscais.zip", mime="application/zip", on_click="ignore",
                )