import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data


ESCALAS_GERAIS = {
    "nenhuma": "Sem escalonamento geral",
    "padrao": "Padronização (StandardScaler)",
    "minmax": "Escala de 0 a 1 (MinMaxScaler)",
    "robusta": "Escala robusta (RobustScaler)",
}
DESCRICOES_GERAIS = {
    "variancia": (
        "Remove atributos cuja variância no treino é menor ou igual ao limite. Com limite 0, "
        "elimina somente colunas constantes. A variância é medida depois dos tratamentos por coluna, "
        "então considere usar escalas comparáveis antes de adotar limites maiores que 0."
    ),
    "correlacao": (
        "Remove atributos redundantes: quando dois atributos têm correlação absoluta de Pearson "
        "acima do limite no treino, mantém o primeiro na ordem das colunas e remove o seguinte. "
        "Detecta apenas relações lineares e pode descartar informação útil se o limite for baixo."
    ),
    "escala": (
        "Escalona todas as colunas finais, inclusive as geradas por one-hot, datas e TF-IDF. "
        "A padronização (StandardScaler) e a escala de 0 a 1 (MinMaxScaler) só estão disponíveis "
        "aqui; por coluna resta a escala robusta."
    ),
    "pca": (
        "Resume os atributos em componentes principais ortogonais. Reduz redundância e dimensão, "
        "mas os componentes são mais difíceis de interpretar. Aplica-se depois dos filtros e da escala geral."
    ),
}


class FiltroVariancia(TransformerMixin, BaseEstimator):
    def __init__(self, limite: float = 0.0):
        self.limite = limite

    def fit(self, X, y=None):
        X = validate_data(self, X, dtype=float, ensure_all_finite=True, reset=True)
        self.suporte_ = np.var(X, axis=0) > self.limite
        if not self.suporte_.any():
            raise ValueError(
                "Nenhum atributo restou após remover variância baixa. Reduza o limite de variância."
            )
        return self

    def transform(self, X):
        check_is_fitted(self, "suporte_")
        X = validate_data(self, X, dtype=float, ensure_all_finite=True, reset=False)
        return X[:, self.suporte_]


class FiltroCorrelacao(TransformerMixin, BaseEstimator):
    def __init__(self, limite: float = 0.95):
        self.limite = limite

    def fit(self, X, y=None):
        X = validate_data(self, X, dtype=float, ensure_all_finite=True, reset=True)
        suporte = np.ones(X.shape[1], dtype=bool)
        if X.shape[1] > 1 and X.shape[0] > 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                correlacoes = np.abs(np.corrcoef(X, rowvar=False))
            # Colunas constantes não têm correlação definida; o filtro de variância cuida delas.
            correlacoes = np.nan_to_num(correlacoes, nan=0.0)
            for coluna in range(1, X.shape[1]):
                suporte[coluna] = not (correlacoes[coluna, :coluna][suporte[:coluna]] > self.limite).any()
        self.suporte_ = suporte
        return self

    def transform(self, X):
        check_is_fitted(self, "suporte_")
        X = validate_data(self, X, dtype=float, ensure_all_finite=True, reset=False)
        return X[:, self.suporte_]
