#!/usr/bin/env python3
"""Experimento de clasificación de grafos GraphHD + GSA sobre TUDataset.

Implementa el flujo solicitado, que consiste en:
  1) Descargar un conjunto de datos de TUDataset elegido manualmente.
  2) Codificar la topología de los grafos mediante GraphHD.
  3) Entrenar y evaluar GSA, optimizando k únicamente con los datos de
     entrenamiento mientras beta se especifica manualmente.

Fuentes del método
------------------
Artículo de GraphHD:
  https://arxiv.org/abs/2205.07826
Interfaz de TUDataset en PyTorch Geometric:
  https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.datasets.TUDataset.html

El archivo adjunto GSA_guia.pdf es la fuente del clasificador GSA usado aquí.

Mapa general de ejecución
-------------------------
Este archivo está comentado de forma didáctica. El flujo completo es:

  A. ``main()`` lee y valida los argumentos de línea de comandos.
  B. ``evaluate()`` descarga/carga el dataset y organiza la validación cruzada.
  C. ``GraphHDEncoder`` transforma cada grafo en un hipervector bipolar:
       1. elimina aristas duplicadas por tratar el grafo como no dirigido;
       2. calcula una centralidad por nodo;
       3. convierte la centralidad en un ranking;
       4. asigna a cada posición del ranking un hipervector bipolar aleatorio;
       5. codifica cada arista mediante binding (producto elemento a elemento);
       6. hace bundling de todas las aristas por voto mayoritario.
  D. En cada fold externo, ``select_k_by_inner_cv()`` busca el mejor k
     usando únicamente el conjunto de entrenamiento. Beta queda fijo.
  E. ``GSAClassifier`` agrupa los hipervectores de cada clase, crea k
     prototipos por clase y clasifica con atención softmax sobre similitudes.
  F. Se calculan F1-macro, accuracy y tiempos, y se guardan CSV/JSON.

Notas sobre la fidelidad al método
----------------------------------
* El identificador de nodos predeterminado y fiel a GraphHD es el rango de
  centralidad PageRank.
* Las etiquetas y los atributos de nodos y aristas se ignoran deliberadamente,
  de acuerdo con la versión base de GraphHD descrita en el artículo.
* El binding consiste en la multiplicación elemento a elemento de los
  hipervectores bipolares de los nodos.
* El bundling de un conjunto de aristas se realiza mediante voto mayoritario
  bipolar (signo de la suma; en caso de empate se elige +1).
* GSA normaliza los hipervectores de los grafos, agrupa dentro de cada clase,
  construye cada prototipo a partir de la suma normalizada de los miembros del
  grupo y puntúa las clases mediante similitud coseno ponderada por softmax.
* Las métricas de nodo opcionales distintas de PageRank son alternativas
  experimentales solicitadas para que la métrica de codificación de nodos pueda
  configurarse manualmente; no forman parte de la versión base original de
  GraphHD.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.random_projection import SparseRandomProjection


# ============================================================================
# 1. FUNCIONES AUXILIARES DE NORMALIZACIÓN Y PREPARACIÓN DEL GRAFO
# ============================================================================


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normaliza las filas con norma L2 sin producir NaN en filas nulas."""
    # Paso 1: aseguramos un tipo numérico homogéneo.
    x = np.asarray(x, dtype=np.float32)

    # Paso 2: calculamos la norma Euclídea de cada fila. ``keepdims=True``
    # conserva la forma [N, 1] para que NumPy pueda dividir fila a fila.
    norms = np.linalg.norm(x, axis=1, keepdims=True)

    # Paso 3: evitamos dividir entre cero. Si una fila tuviera norma 0,
    # usamos ``eps`` como denominador mínimo.
    norms = np.maximum(norms, eps)

    # Paso 4: después de esta división, cada fila tiene norma cercana a 1.
    return x / norms


def l2_normalize_vector(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normaliza un vector con norma L2 sin producir NaN."""
    # Es la versión para un solo vector de la función anterior.
    x = np.asarray(x, dtype=np.float32)
    norm = float(np.linalg.norm(x))

    # Un vector nulo no puede normalizarse; lo devolvemos sin modificar.
    if norm < eps:
        return x.copy()

    return x / norm


def _unique_undirected_edges(edge_index: np.ndarray, num_nodes: int) -> np.ndarray:
    """Devuelve las aristas no dirigidas únicas con forma [m, 2].

    Los grafos de TUDataset suelen representar cada arista en ambas direcciones
    dentro de ``edge_index``. GraphHD se aplica al grafo subyacente, por lo que
    aquí se eliminan las duplicaciones por dirección inversa. Los bucles sobre
    un mismo nodo, si existen, se conservan una sola vez.
    """
    if edge_index.size == 0:
        return np.empty((0, 2), dtype=np.int64)

    # PyTorch Geometric representa las aristas como dos filas:
    # edge_index[0, e] = origen y edge_index[1, e] = destino.
    edges = np.asarray(edge_index, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError(f"edge_index must have shape [2, E], got {edges.shape}")

    u = edges[0]
    v = edges[1]
    if np.any(u < 0) or np.any(v < 0) or np.any(u >= num_nodes) or np.any(v >= num_nodes):
        raise ValueError("edge_index contains a node id outside [0, num_nodes).")

    # Para ignorar la orientación, escribimos cada arista siempre como
    # (nodo_menor, nodo_mayor). Así (2, 5) y (5, 2) quedan idénticas.
    a = np.minimum(u, v)
    b = np.maximum(u, v)
    undirected = np.stack([a, b], axis=1)

    # ``np.unique`` elimina las dos direcciones duplicadas y cualquier otra
    # repetición de la misma arista.
    return np.unique(undirected, axis=0)


# ============================================================================
# 2. CÁLCULO DE CENTRALIDAD Y RANKING DE NODOS
# ============================================================================


def _fixed_iteration_pagerank(
    num_nodes: int,
    edges: np.ndarray,
    iterations: int,
    alpha: float,
) -> np.ndarray:
    """Calcula PageRank con exactamente ``iterations`` iteraciones de potencia.

    El artículo de GraphHD fija el número de iteraciones de PageRank (10 en sus
    experimentos). Esta implementación usa deliberadamente una cantidad fija
    de iteraciones, en lugar de detenerse según un criterio de convergencia.
    """
    if num_nodes <= 0:
        return np.empty(0, dtype=np.float64)
    if iterations < 1:
        raise ValueError("pagerank_iterations must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("pagerank_alpha must be in (0, 1)")

    # Construimos una lista de adyacencia simple y no dirigida. Un bucle sobre
    # un mismo nodo contribuye una sola vez a la masa de probabilidad saliente.
    neighbors: List[List[int]] = [[] for _ in range(num_nodes)]
    for uu, vv in edges:
        u = int(uu)
        v = int(vv)
        neighbors[u].append(v)
        if v != u:
            neighbors[v].append(u)

    # Grado de salida: en un grafo no dirigido coincide con el número de
    # vecinos que hemos guardado para cada nodo.
    out_degree = np.array([len(nbrs) for nbrs in neighbors], dtype=np.float64)

    # PageRank comienza repartiendo la masa de probabilidad uniformemente.
    rank = np.full(num_nodes, 1.0 / num_nodes, dtype=np.float64)

    # Parte de la probabilidad que corresponde al salto aleatorio
    # (teleportación) en cada iteración.
    teleport = (1.0 - alpha) / num_nodes

    # El artículo fija un número de iteraciones; por eso no comprobamos
    # convergencia y repetimos exactamente ``iterations`` veces.
    for _ in range(iterations):
        # Cada nodo recibe primero la parte correspondiente a teleportación.
        new_rank = np.full(num_nodes, teleport, dtype=np.float64)

        # Los nodos aislados (grado 0) no pueden repartir su masa a vecinos.
        # Esa masa se redistribuye uniformemente entre todos los nodos.
        dangling_mass = rank[out_degree == 0.0].sum()
        if dangling_mass:
            new_rank += alpha * dangling_mass / num_nodes

        for u, nbrs in enumerate(neighbors):
            deg = out_degree[u]
            if deg == 0.0:
                continue
            # La parte ``alpha`` del PageRank del nodo u se reparte por igual
            # entre todos sus vecinos.
            contribution = alpha * rank[u] / deg
            # Este bucle explícito es razonable porque los grafos de referencia
            # de TU suelen ser relativamente pequeños; el trabajo costoso de HDC
            # se vectoriza más adelante.
            for v in nbrs:
                new_rank[v] += contribution
        rank = new_rank

    return rank


def _networkx_centrality(num_nodes: int, edges: np.ndarray, metric: str) -> np.ndarray:
    """Calcula métricas experimentales alternativas de centralidad de nodos."""
    g = nx.Graph()
    g.add_nodes_from(range(num_nodes))
    g.add_edges_from((int(u), int(v)) for u, v in edges)

    if metric == "degree":
        values = dict(g.degree())
    elif metric == "closeness":
        values = nx.closeness_centrality(g)
    elif metric == "betweenness":
        values = nx.betweenness_centrality(g, normalized=True)
    elif metric == "eigenvector":
        # La variante basada en NumPy es determinista. Los grafos desconectados
        # son válidos; aun así, la función puede fallar en entradas patológicas.
        # En ese caso se informa el error en lugar de cambiar silenciosamente
        # el método.
        values = nx.eigenvector_centrality_numpy(g)
    else:
        raise ValueError(f"Unsupported node metric: {metric}")

    return np.array([float(values[i]) for i in range(num_nodes)], dtype=np.float64)


def centrality_ranks(
    num_nodes: int,
    edges: np.ndarray,
    metric: str,
    pagerank_iterations: int,
    pagerank_alpha: float,
) -> np.ndarray:
    """Devuelve rangos 0..n-1, asignando 0 a la mayor centralidad.

    Los empates de centralidad se resuelven de forma determinista mediante el
    identificador del nodo. El artículo especifica el *rango* de centralidad
    como identificador, pero no prescribe una regla especial para los empates.
    """
    if num_nodes == 0:
        return np.empty(0, dtype=np.int64)

    # 1) Calculamos una puntuación de centralidad para cada nodo.
    # PageRank reproduce el método del artículo; las demás métricas son
    # alternativas experimentales configurables desde la línea de comandos.
    if metric == "pagerank":
        scores = _fixed_iteration_pagerank(
            num_nodes=num_nodes,
            edges=edges,
            iterations=pagerank_iterations,
            alpha=pagerank_alpha,
        )
    else:
        scores = _networkx_centrality(num_nodes, edges, metric)

    # 2) Convertimos esas puntuaciones en un ranking discreto.
    # Esto es esencial en GraphHD: el identificador de un nodo NO es su id
    # original, sino su posición en el ranking de centralidad del grafo.
    node_ids = np.arange(num_nodes, dtype=np.int64)

    # Clave principal: centralidad descendente. Si dos nodos empatan, usamos
    # el id del nodo como desempate para que el procedimiento sea reproducible.
    order = np.lexsort((node_ids, -scores))

    # ranks[i] = posición del nodo i en el orden de centralidad.
    # El nodo más central obtiene rango 0, el siguiente rango 1, etc.
    ranks = np.empty(num_nodes, dtype=np.int64)
    ranks[order] = np.arange(num_nodes, dtype=np.int64)
    return ranks


# ============================================================================
# 3. ENCODER GRAPHHD: GRAFO -> HIPERVECTOR
# ============================================================================


class GraphHDEncoder:
    """Codificador GraphHD basado solo en topología y en hipervectores bipolares."""

    def __init__(
        self,
        dimension: int = 10_000,
        node_metric: str = "pagerank",
        pagerank_iterations: int = 10,
        pagerank_alpha: float = 0.85,
        seed: int = 42,
        edge_chunk_size: int = 256,
    ) -> None:
        if dimension < 1:
            raise ValueError("dimension must be >= 1")
        if edge_chunk_size < 1:
            raise ValueError("edge_chunk_size must be >= 1")
        self.dimension = int(dimension)
        self.node_metric = str(node_metric)
        self.pagerank_iterations = int(pagerank_iterations)
        self.pagerank_alpha = float(pagerank_alpha)
        self.seed = int(seed)
        self.edge_chunk_size = int(edge_chunk_size)
        # Generador aleatorio local: usar una semilla fija permite repetir
        # exactamente la misma base de hipervectores en un experimento.
        self._rng = np.random.default_rng(self.seed)

        # ``_basis[r]`` será el hipervector bipolar asociado al rango r.
        # Al principio no sabemos cuántos nodos tendrá el grafo más grande,
        # por eso la base crece dinámicamente en ``_ensure_basis``.
        self._basis = np.empty((0, self.dimension), dtype=np.int8)

    def _ensure_basis(self, n_ranks: int) -> None:
        """Crea un hipervector bipolar aleatorio fijo por cada rango de centralidad."""
        missing = int(n_ranks) - self._basis.shape[0]
        if missing <= 0:
            return
        # Generamos bits 0/1 y los transformamos a bipolar -1/+1.
        new = self._rng.integers(0, 2, size=(missing, self.dimension), dtype=np.int8)
        new = new * 2 - 1

        # Una vez creado un hipervector para un rango, no vuelve a cambiar.
        # De este modo, por ejemplo, el rango 0 usa el mismo hipervector en
        # todos los grafos de una repetición experimental.
        self._basis = np.concatenate([self._basis, new], axis=0)

    @staticmethod
    def _data_to_numpy_graph(data) -> Tuple[int, np.ndarray]:
        num_nodes = int(data.num_nodes)
        edge_index = data.edge_index.detach().cpu().numpy()
        edges = _unique_undirected_edges(edge_index, num_nodes)
        return num_nodes, edges

    def encode_graph(self, data) -> np.ndarray:
        # ------------------------------------------------------------------
        # Paso 1. Convertir el objeto PyG en la representación mínima que
        # necesita GraphHD: número de nodos + aristas no dirigidas únicas.
        # ------------------------------------------------------------------
        num_nodes, edges = self._data_to_numpy_graph(data)

        # ------------------------------------------------------------------
        # Paso 2. Garantizar que existe un hipervector base para cada posible
        # posición del ranking: 0, 1, ..., num_nodes-1.
        # ------------------------------------------------------------------
        self._ensure_basis(num_nodes)

        # ------------------------------------------------------------------
        # Paso 3. Calcular el ranking de centralidad de los nodos.
        # ``ranks[v]`` indica qué hipervector base representa al nodo v.
        # ------------------------------------------------------------------
        ranks = centrality_ranks(
            num_nodes=num_nodes,
            edges=edges,
            metric=self.node_metric,
            pagerank_iterations=self.pagerank_iterations,
            pagerank_alpha=self.pagerank_alpha,
        )

        # Codificación de aristas en GraphHD:
        #   Ence((vi, vj)) = Encv(vi) * Encv(vj)
        # Después se agrupan todos los hipervectores de arista mediante voto
        # mayoritario elemento a elemento.
        accumulator = np.zeros(self.dimension, dtype=np.int32)
        # Procesamos las aristas por bloques para no crear de una sola vez una
        # matriz enorme de tamaño [n_aristas, D]. ``edge_chunk_size`` permite
        # ajustar el equilibrio entre velocidad y memoria.
        for start in range(0, len(edges), self.edge_chunk_size):
            chunk = edges[start : start + self.edge_chunk_size]
            if len(chunk) == 0:
                continue
            # Hipervector del extremo izquierdo y derecho de cada arista,
            # seleccionado por RANGO de centralidad, no por id del nodo.
            left = self._basis[ranks[chunk[:, 0]]]
            right = self._basis[ranks[chunk[:, 1]]]

            # Binding: asociación de los dos extremos de cada arista.
            bound = left * right

            # Agrupamiento parcial: sumamos todos los hipervectores de arista del bloque.
            accumulator += bound.sum(axis=0, dtype=np.int32)

        # ------------------------------------------------------------------
        # Paso 6. Voto mayoritario bipolar.
        # Si en una dimensión predominan los +1, guardamos +1; si predominan
        # los -1, guardamos -1. En un empate exacto elegimos +1 de forma fija.
        # Este es el hipervector final que representa la estructura del grafo.
        # ------------------------------------------------------------------
        graph_hv = np.where(accumulator >= 0, 1.0, -1.0).astype(np.float32)
        return graph_hv

    def transform(self, graphs: Iterable) -> np.ndarray:
        # Aplicamos exactamente el mismo encoder a todos los grafos. La base
        # aleatoria queda fija dentro de esta instancia del encoder.
        vectors = [self.encode_graph(g) for g in graphs]
        if not vectors:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.stack(vectors, axis=0)


# ============================================================================
# 4. CLASIFICADOR GSA: HIPERVECTORES -> PROTOTIPOS -> CLASE
# ============================================================================


class GSAClassifier:
    """Clasificador Graph Simple Attention descrito en GSA_guia.pdf."""

    def __init__(
        self,
        k: int,
        beta: float,
        projection_dim: Optional[int] = 256,
        random_state: int = 42,
        kmeans_n_init: int = 10,
    ) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        if beta < 0:
            raise ValueError("beta must be >= 0")
        if projection_dim is not None and projection_dim < 1:
            raise ValueError("projection_dim must be None or >= 1")
        self.k = int(k)
        self.beta = float(beta)
        self.projection_dim = projection_dim
        self.random_state = int(random_state)
        self.kmeans_n_init = int(kmeans_n_init)

        self.classes_: Optional[np.ndarray] = None
        self.prototypes_: Dict[int, np.ndarray] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GSAClassifier":
        # ------------------------------------------------------------------
        # Paso 1. Normalizar todos los hipervectores de entrenamiento.
        # Así, el producto interno posterior equivale a similitud coseno.
        # ------------------------------------------------------------------
        X = l2_normalize_rows(X)
        y = np.asarray(y)

        # Detectamos las clases presentes y reiniciamos los prototipos.
        self.classes_ = np.unique(y)
        self.prototypes_ = {}

        # ------------------------------------------------------------------
        # Paso 2. Trabajar CLASE POR CLASE. GSA no mezcla ejemplos de clases
        # distintas al construir prototipos.
        # ------------------------------------------------------------------
        for class_pos, c in enumerate(self.classes_):
            Xc = X[y == c]
            if len(Xc) < self.k:
                raise ValueError(
                    f"Class {c!r} has {len(Xc)} samples, fewer than k={self.k}."
                )

            # ----------------------------------------------------------------
            # Paso 3. Formar k grupos dentro de la clase.
            # Si k=1, todos los ejemplos pertenecen al mismo grupo y no hace
            # falta ejecutar KMeans.
            # ----------------------------------------------------------------
            if self.k == 1:
                groups = np.zeros(len(Xc), dtype=np.int64)
            else:
                Zc = Xc
                # La guía GSA permite una proyección aleatoria opcional cuando
                # D es grande. IMPORTANTE: solo se usa para decidir los grupos;
                # los prototipos se calculan luego en el espacio original D.
                if self.projection_dim is not None and self.projection_dim < Xc.shape[1]:
                    projector = SparseRandomProjection(
                        n_components=self.projection_dim,
                        dense_output=True,
                        random_state=self.random_state + 1009 * class_pos,
                    )
                    Zc = projector.fit_transform(Xc)

                # KMeans asigna cada ejemplo de esta clase a uno de los k
                # grupos. La semilla depende de la clase para reproducibilidad.
                kmeans = KMeans(
                    n_clusters=self.k,
                    random_state=self.random_state + 7919 * class_pos,
                    n_init=self.kmeans_n_init,
                )
                groups = kmeans.fit_predict(Zc)

            # ----------------------------------------------------------------
            # Paso 4. Construir un prototipo por grupo.
            # p_cj = normalize(sum(x_i)) para los x_i del grupo j de la clase c.
            # ----------------------------------------------------------------
            prototypes = []
            for j in range(self.k):
                members = Xc[groups == j]
                if len(members) == 0:
                    raise RuntimeError(
                        f"KMeans returned an empty group for class {c!r}, cluster {j}."
                    )
                # Según la guía GSA: p_cj = normalize(sum_i x_i) dentro de cada grupo.
                p = l2_normalize_vector(members.sum(axis=0, dtype=np.float32))
                prototypes.append(p)

            # Matriz [k, D] con los k prototipos de esta clase.
            P = np.stack(prototypes, axis=0).astype(np.float32)
            self.prototypes_[int(c)] = P

        return self

    def _check_fitted(self) -> None:
        if self.classes_ is None or not self.prototypes_:
            raise RuntimeError("GSAClassifier is not fitted.")

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()

        # ------------------------------------------------------------------
        # Clasificación, paso 1. Normalizar cada grafo de consulta.
        # ------------------------------------------------------------------
        X = l2_normalize_rows(X)

        # scores[i, c] guardará el puntaje de la clase c para el ejemplo i.
        scores = np.empty((X.shape[0], len(self.classes_)), dtype=np.float32)

        for class_pos, c in enumerate(self.classes_):
            # --------------------------------------------------------------
            # Clasificación, paso 2. Comparar cada ejemplo con los k
            # prototipos de esta clase. P tiene forma [k, D].
            # --------------------------------------------------------------
            P = self.prototypes_[int(c)]

            # Como X y P están normalizados, X @ P.T es similitud coseno.
            # ``sims`` tiene forma [n_ejemplos, k].
            sims = X @ P.T

            # --------------------------------------------------------------
            # Clasificación, paso 3. Atención softmax dentro de la clase.
            # Restar el máximo evita desbordamiento numérico cuando beta es grande.
            #
            #   a_j = exp(beta * (delta_j - m)) / sum_l exp(...)
            # --------------------------------------------------------------
            z = self.beta * (sims - sims.max(axis=1, keepdims=True))
            weights = np.exp(z).astype(np.float32)
            weights /= weights.sum(axis=1, keepdims=True)

            # --------------------------------------------------------------
            # Clasificación, paso 4. Puntaje de clase = promedio ponderado
            # de las similitudes con sus prototipos. Los prototipos más
            # parecidos reciben mayor peso cuando beta > 0.
            # --------------------------------------------------------------
            scores[:, class_pos] = (weights * sims).sum(axis=1)

        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        # Calculamos un puntaje por clase y elegimos el mayor.
        scores = self.decision_function(X)
        best = np.argmax(scores, axis=1)
        return self.classes_[best]

    def validate_invariants(self) -> Dict[str, float]:
        """Devuelve las comprobaciones numéricas sugeridas por la guía GSA."""
        self._check_fitted()
        max_norm_error = 0.0
        for P in self.prototypes_.values():
            norms = np.linalg.norm(P, axis=1)
            max_norm_error = max(max_norm_error, float(np.max(np.abs(norms - 1.0))))
        return {"max_prototype_norm_error": max_norm_error}


# ============================================================================
# 5. SELECCIÓN DE HIPERPARÁMETROS Y ESTRUCTURA DE RESULTADOS
# ============================================================================


@dataclass
class FoldResult:
    repetition: int
    fold: int
    selected_k: int
    beta: float
    macro_f1: float
    accuracy: float
    selection_time_s: float
    fit_time_s: float
    inference_time_s: float
    train_total_time_s: float


def _resolved_splits(y: np.ndarray, requested: int, context: str) -> int:
    counts = Counter(np.asarray(y).tolist())
    if not counts:
        raise ValueError(f"No samples available for {context}.")
    min_count = min(counts.values())
    n_splits = min(int(requested), int(min_count))
    if n_splits < 2:
        raise ValueError(
            f"{context} needs at least 2 samples in every class; smallest class has {min_count}."
        )
    return n_splits


def select_k_by_inner_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k_values: Sequence[int],
    beta: float,
    inner_folds: int,
    projection_dim: Optional[int],
    random_state: int,
    kmeans_n_init: int,
) -> Tuple[int, Dict[int, float]]:
    """Optimiza k con validación cruzada estratificada solo sobre entrenamiento y F1-macro.

    beta se mantiene intencionalmente fijo y manual, como se solicitó. Los
    empates se resuelven eligiendo el menor k, de acuerdo con la guía GSA.
    """
    y_train = np.asarray(y_train)

    # Paso 1: determinar cuántos folds internos son posibles sin dejar una
    # clase sin ejemplos. Si se pidieron 3 pero una clase solo tiene 2 casos,
    # se reducen automáticamente a 2.
    n_splits = _resolved_splits(y_train, inner_folds, "inner cross-validation")

    # Estratificación = cada fold intenta conservar la proporción de clases.
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    k_values = sorted(set(int(k) for k in k_values if int(k) >= 1))
    if not k_values:
        raise ValueError("k_values must contain at least one positive integer.")

    # Paso 2: evaluar cada k candidato. Beta NO se busca aquí: permanece fijo
    # al valor que el usuario indicó con --beta.
    scores_by_k: Dict[int, float] = {}
    for k in k_values:
        fold_scores: List[float] = []
        valid = True

        # Paso 3: para este k, entrenar/validar en cada fold interno.
        for inner_idx, (fit_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
            y_fit = y_train[fit_idx]
            if min(Counter(y_fit.tolist()).values()) < k:
                valid = False
                break

            model = GSAClassifier(
                k=k,
                beta=beta,
                projection_dim=projection_dim,
                random_state=random_state + 10_000 * k + inner_idx,
                kmeans_n_init=kmeans_n_init,
            )
            try:
                model.fit(X_train[fit_idx], y_fit)
            except (ValueError, RuntimeError):
                # Un candidato también puede ser inviable si KMeans encuentra
                # menos puntos codificados distintos que grupos solicitados. La
                # guía exige k grupos por clase, por lo que ese candidato se
                # descarta en vez de reducir k silenciosamente. k=1 sigue siendo
                # una alternativa segura.
                valid = False
                break
            # La métrica de selección recomendada por la guía es F1-macro,
            # que da el mismo peso a cada clase.
            pred = model.predict(X_train[val_idx])
            fold_scores.append(
                float(f1_score(y_train[val_idx], pred, average="macro", zero_division=0))
            )

        # Paso 4: si k fue viable en TODOS los folds internos, guardamos su
        # F1-macro media. Un k inviable queda fuera de la comparación.
        if valid and fold_scores:
            scores_by_k[k] = float(np.mean(fold_scores))

    if not scores_by_k:
        raise ValueError(
            "No k candidate is feasible in every inner training fold. "
            "Include a smaller value such as k=1."
        )

    # Paso 5: seleccionar el k con mayor F1-macro media.
    best_score = max(scores_by_k.values())

    # Si hay empate, la guía GSA indica escoger el k menor para conservar un
    # modelo más simple.
    best_candidates = [k for k, s in scores_by_k.items() if math.isclose(s, best_score, abs_tol=1e-12)]
    best_k = min(best_candidates)
    return best_k, scores_by_k


# ============================================================================
# 6. CARGA DE TUDATASET Y EVALUACIÓN EXPERIMENTAL
# ============================================================================


def load_tudataset(root: str, name: str, cleaned: bool = False):
    """Descarga o carga un TUDataset por nombre mediante PyTorch Geometric."""
    try:
        from torch_geometric.datasets import TUDataset
    except ImportError as exc:
        raise SystemExit(
            "torch_geometric is required. Install dependencies from requirements.txt."
        ) from exc

    # ``TUDataset`` descarga automáticamente el conjunto de datos si no está en ``root``
    # y después reutiliza la copia local en ejecuciones posteriores.
    #
    # ``use_node_attr`` y ``use_edge_attr`` quedan en False deliberadamente:
    # el GraphHD base del artículo usa solo la TOPOLOGÍA del grafo.
    return TUDataset(
        root=root,
        name=name,
        use_node_attr=False,
        use_edge_attr=False,
        cleaned=cleaned,
    )


def extract_labels(dataset) -> np.ndarray:
    """Extrae una única etiqueta de clase por grafo."""
    labels: List[int] = []
    for data in dataset:
        if data.y is None:
            raise ValueError("A graph has no class label (data.y is None).")
        y = data.y.detach().cpu().numpy().reshape(-1)
        if y.size != 1:
            raise ValueError(
                "This script expects graph-level classification with exactly one label per graph."
            )
        labels.append(int(y[0]))
    return np.asarray(labels, dtype=np.int64)


def write_fold_csv(path: Path, rows: Sequence[FoldResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(rows[0]).keys()) if rows else list(FoldResult.__annotations__.keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def evaluate(args: argparse.Namespace) -> Dict:
    """Ejecuta el experimento completo GraphHD + GSA."""

    # ======================================================================
    # ETAPA A. Cargar/descargar los grafos y sus etiquetas.
    # ======================================================================
    dataset = load_tudataset(args.root, args.dataset, cleaned=args.cleaned)
    graphs = [dataset[i] for i in range(len(dataset))]
    y = extract_labels(graphs)

    # La validación cruzada EXTERNA estima el rendimiento final. Los datos de prueba de cada
    # partición externa nunca participan en la selección de k.
    outer_splits = _resolved_splits(y, args.outer_folds, "outer cross-validation")

    # Acumuladores para resultados de todas las particiones y repeticiones.
    all_rows: List[FoldResult] = []
    encoding_times: List[float] = []
    selected_k_counter: Counter = Counter()

    print(f"Dataset: {args.dataset}")
    print(f"Graphs: {len(graphs)} | classes: {len(np.unique(y))}")
    print(
        f"GraphHD: D={args.dimension}, node_metric={args.node_metric}, "
        f"pagerank_iters={args.pagerank_iters}, repetitions={args.repetitions}"
    )
    print(f"GSA: beta={args.beta}, k candidates={args.k_values}")

    # ======================================================================
    # ETAPA B. Repeticiones independientes del experimento.
    # Cada repetición usa una nueva base aleatoria de GraphHD.
    # ======================================================================
    for rep in range(args.repetitions):
        rep_seed = args.seed + rep * 1_000_003

        # Construimos un encoder con los hiperparámetros elegidos por usuario.
        encoder = GraphHDEncoder(
            dimension=args.dimension,
            node_metric=args.node_metric,
            pagerank_iterations=args.pagerank_iters,
            pagerank_alpha=args.pagerank_alpha,
            seed=rep_seed,
            edge_chunk_size=args.edge_chunk_size,
        )

        # Codificamos TODO el conjunto de datos. Esta operación no utiliza etiquetas ni
        # aprende parámetros a partir de los folds; la base aleatoria está
        # determinada únicamente por la semilla de la repetición.
        t0 = time.perf_counter()
        X = encoder.transform(graphs)
        encoding_time = time.perf_counter() - t0
        encoding_times.append(encoding_time)

        # Parámetros de GSA trabaja con vectores normalizados para usar producto interno como
        # similitud coseno. ``fit`` vuelve a normalizar por seguridad.
        X = l2_normalize_rows(X)
        print(f"Repetition {rep + 1}/{args.repetitions}: encoded in {encoding_time:.3f}s")

        # Creamos las particiones de evaluación final de esta repetición.
        outer_cv = StratifiedKFold(
            n_splits=outer_splits,
            shuffle=True,
            random_state=rep_seed,
        )

        # ==================================================================
        # ETAPA C. Partición externa: separar entrenamiento y prueba.
        # ==================================================================
        for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # --------------------------------------------------------------
            # C1. Selección de k: SOLO usa X_train/y_train mediante CV interna.
            # El conjunto X_test/y_test permanece completamente oculto.
            # --------------------------------------------------------------
            selection_start = time.perf_counter()
            best_k, inner_scores = select_k_by_inner_cv(
                X_train=X_train,
                y_train=y_train,
                k_values=args.k_values,
                beta=args.beta,
                inner_folds=args.inner_folds,
                projection_dim=args.projection_dim,
                random_state=rep_seed + fold * 10_007,
                kmeans_n_init=args.kmeans_n_init,
            )
            selection_time = time.perf_counter() - selection_start
            selected_k_counter[best_k] += 1

            # --------------------------------------------------------------
            # C2. Reentrenar GSA con TODO el entrenamiento externo y el k que
            # ganó la validación interna. Beta sigue siendo el valor manual.
            # --------------------------------------------------------------
            fit_start = time.perf_counter()
            model = GSAClassifier(
                k=best_k,
                beta=args.beta,
                projection_dim=args.projection_dim,
                random_state=rep_seed + fold * 65_537,
                kmeans_n_init=args.kmeans_n_init,
            )
            model.fit(X_train, y_train)
            fit_time = time.perf_counter() - fit_start

            # Comprobación mínima sugerida por la guía: cada prototipo debe
            # tener norma aproximadamente 1.
            check = model.validate_invariants()
            if check["max_prototype_norm_error"] > 1e-4:
                raise RuntimeError(
                    "Prototype normalization check failed: "
                    f"max error={check['max_prototype_norm_error']:.3e}"
                )

            # --------------------------------------------------------------
            # C3. Evaluación FINAL de la partición: ahora sí examinamos X_test.
            # Cronometramos únicamente la predicción, separada del entrenamiento.
            # --------------------------------------------------------------
            infer_start = time.perf_counter()
            pred = model.predict(X_test)
            inference_time = time.perf_counter() - infer_start

            # F1-macro es la métrica principal de GSA; accuracy se guarda como
            # medida complementaria.
            macro_f1 = float(f1_score(y_test, pred, average="macro", zero_division=0))
            acc = float(accuracy_score(y_test, pred))

            row = FoldResult(
                repetition=rep + 1,
                fold=fold,
                selected_k=best_k,
                beta=args.beta,
                macro_f1=macro_f1,
                accuracy=acc,
                selection_time_s=selection_time,
                fit_time_s=fit_time,
                inference_time_s=inference_time,
                train_total_time_s=selection_time + fit_time,
            )
            all_rows.append(row)

            inner_str = ", ".join(f"k={k}:{s:.4f}" for k, s in sorted(inner_scores.items()))
            print(
                f"  fold {fold:02d}: k={best_k}, F1-macro={macro_f1:.4f}, "
                f"acc={acc:.4f} | inner [{inner_str}]"
            )

    # ======================================================================
    # ETAPA D. Resumen estadístico de todas las particiones y repeticiones.
    # ======================================================================
    macro_values = np.array([r.macro_f1 for r in all_rows], dtype=np.float64)
    acc_values = np.array([r.accuracy for r in all_rows], dtype=np.float64)
    train_values = np.array([r.train_total_time_s for r in all_rows], dtype=np.float64)
    infer_values = np.array([r.inference_time_s for r in all_rows], dtype=np.float64)

    summary = {
        "dataset_info": {
            "name": args.dataset,
            "n_graphs": len(graphs),
            "n_classes": int(len(np.unique(y))),
        },
        "parameters": {
            "dimension": args.dimension,
            "repetitions": args.repetitions,
            "node_metric": args.node_metric,
            "pagerank_iterations": args.pagerank_iters,
            "pagerank_alpha": args.pagerank_alpha,
            "beta": args.beta,
            "k_values": args.k_values,
            "outer_folds": outer_splits,
            "inner_folds_requested": args.inner_folds,
            "projection_dim": args.projection_dim,
            "seed": args.seed,
        },
        "result_metrics": {
            "macro_f1_mean": float(macro_values.mean()),
            "macro_f1_std": float(macro_values.std(ddof=1)) if len(macro_values) > 1 else 0.0,
            "accuracy_mean": float(acc_values.mean()),
            "accuracy_std": float(acc_values.std(ddof=1)) if len(acc_values) > 1 else 0.0,
            "training_time_mean_s": float(train_values.mean()),
            "inference_time_mean_s": float(infer_values.mean()),
            "encoding_time_mean_s_per_repetition": float(np.mean(encoding_times)),
            "selected_k_counts": {str(k): int(v) for k, v in sorted(selected_k_counter.items())},
        },
    }

    # ======================================================================
    # ETAPA E. Persistencia: resultados detallados en CSV y resumen en JSON.
    # ======================================================================
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_fold_csv(out_dir / "fold_results.csv", all_rows)
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\nSummary")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved: {out_dir / 'fold_results.csv'}")
    print(f"Saved: {out_dir / 'summary.json'}")
    return summary


# ============================================================================
# 7. INTERFAZ DE LÍNEA DE COMANDOS
# ============================================================================


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Download TUDataset, encode with GraphHD, optimize k and evaluate GSA."
    )

    # Conjunto de datos
    p.add_argument("--dataset", default="MUTAG", help="TUDataset name, e.g. MUTAG, PROTEINS, DD, NCI1.")
    p.add_argument("--root", default="./data/TUDataset", help="Directory used by TUDataset for download/cache.")
    p.add_argument("--cleaned", action="store_true", help="Use TUDataset's cleaned variant when available.")

    # Parámetros de GraphHD
    p.add_argument("--dimension", type=int, default=10_000, help="GraphHD hypervector dimension D.")
    p.add_argument(
        "--repetitions",
        type=int,
        default=3,
        help="Independent experiment repetitions; each uses a fresh random GraphHD basis.",
    )
    p.add_argument(
        "--node-metric",
        choices=["pagerank", "degree", "closeness", "betweenness", "eigenvector"],
        default="pagerank",
        help="Node metric used to induce the rank identifier. pagerank is the GraphHD paper method; others are experimental.",
    )
    p.add_argument("--pagerank-iters", type=int, default=10, help="Fixed PageRank iterations (paper uses 10).")
    p.add_argument("--pagerank-alpha", type=float, default=0.85, help="PageRank damping factor.")
    p.add_argument("--edge-chunk-size", type=int, default=256, help="Edges processed together during HDC binding.")

    # Parámetros de GSA
    p.add_argument("--beta", type=float, default=16.0, help="Manual GSA beta; must be >= 0.")
    p.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16],
        help="Candidate k values optimized by inner CV.",
    )
    p.add_argument("--inner-folds", type=int, default=3, help="Training-only folds for k selection.")
    p.add_argument("--outer-folds", type=int, default=10, help="Outer stratified folds for final evaluation.")
    p.add_argument(
        "--projection-dim",
        type=int,
        default=256,
        help="Random-projection dimension used ONLY for KMeans grouping. Set 0 to disable.",
    )
    p.add_argument("--kmeans-n-init", type=int, default=10, help="Number of KMeans restarts.")

    # Reproducibilidad y archivos de salida
    p.add_argument("--seed", type=int, default=42, help="Base random seed.")
    p.add_argument("--output-dir", default="./results/graphhd_gsa", help="Output directory for CSV/JSON results.")
    return p


def main() -> None:
    # 1) Definir y leer los argumentos enviados por línea de comandos.
    parser = build_parser()
    args = parser.parse_args()

    # 2) Validaciones simples antes de iniciar una ejecución que puede ser
    # costosa. ``parser.error`` muestra el mensaje y termina el programa.
    if args.repetitions < 1:
        parser.error("--repetitions must be >= 1")
    if args.beta < 0:
        parser.error("--beta must be >= 0")
    if args.inner_folds < 2 or args.outer_folds < 2:
        parser.error("--inner-folds and --outer-folds must be >= 2")
    # Convención de la CLI: --projection-dim 0 significa desactivar por
    # completo la proyección aleatoria antes de KMeans.
    if args.projection_dim == 0:
        args.projection_dim = None
    elif args.projection_dim < 0:
        parser.error("--projection-dim must be >= 0")

    # 3) Lanzar el experimento completo.
    evaluate(args)


if __name__ == "__main__":
    main()
