# GraphHD + GSA sobre TUDataset

Este programa descarga un dataset de TUDataset, codifica cada grafo con GraphHD y evalúa un clasificador GSA. El valor de **k** se selecciona exclusivamente con los datos de entrenamiento mediante validación cruzada interna y **F1-macro**; **β** se fija manualmente.

## Fuentes

- GraphHD: Igor Nunes et al., *GraphHD: Efficient graph classification using hyperdimensional computing*: https://arxiv.org/abs/2205.07826
- TUDataset en PyTorch Geometric: https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.datasets.TUDataset.html
- KMeans de scikit-learn: https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
- StratifiedKFold: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html
- F1 score: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Ejemplo de ejecución

```bash
python graphhd_gsa.py \
  --dataset MUTAG \
  --dimension 10000 \
  --repetitions 3 \
  --node-metric pagerank \
  --pagerank-iters 10 \
  --beta 16 \
  --k-values 1 2 4 8 16 \
  --inner-folds 3 \
  --outer-folds 10 \
  --projection-dim 256 \
  --output-dir results/MUTAG
```

El primer uso descarga el dataset en `--root` (por defecto `./data/TUDataset`).

## Parámetros del programa

### Parámetros del dataset

- `--dataset`: nombre del dataset de TUDataset (por defecto `MUTAG`).
- `--root`: ruta al directorio donde se almacenarán los datasets de TUDataset (por defecto `./data/TUDataset`).
- `--cleaned`: opción booleana que determina si se usa la variante depurada (o *cleaned*) del dataset.

### Parámetros de GraphHD

- `--dimension`: dimensión de los hipervectores de GraphHD (por defecto `10000`).
- `--repetitions`: repeticiones independientes del experimento (por defecto `3`); cada repetición genera una nueva base aleatoria de GraphHD.
- `--node-metric`: métrica usada para ordenar los nodos. `pagerank` (el valor por defecto) reproduce la elección metodológica de GraphHD. Se ofrecen `degree`, `closeness`, `betweenness` y `eigenvector` como extensiones experimentales, no como parte del baseline original.
- `--edge-chunk-size`: cantidad de aristas que se codifican a la vez durante GraphHD (por defecto `256`); permite establecer un trade-off entre velocidad y memoria.

### Parámetros de PageRank

- `--pagerank-iters`: número fijo de iteraciones de PageRank; GraphHD usa 10 en sus experimentos.
- `--pagerank-alpha`: número entre 0 y 1 que afecta la influencia de cada nodo sobre sus vecinos en PageRank (por defecto `0.85`).

### Parámetros de GSA

- `--beta`: **β** de GSA definido manualmente (por defecto `16`).
- `--k-values`: candidatos de **k** (por defecto `[1, 2, 4, 8, 16]`); el programa elige el mejor por CV interna con F1-macro. En empate, elige el menor k.
- `--inner-folds`: cantidad de *folds* hechos durante el *cross-validation* que optimiza **k** (por defecto `3`).
- `--projection-dim`: dimensión de las proyecciones aleatorias utilizadas para optimizar el proceso de *KMeans* (por defecto `256`); fijar a `0` para desactivarlo.
- `--kmeans-n-init`: cantidad de iteraciones realizadas en *KMeans* (por defecto `10`).

### Otros parámetros

- `--seed`: semilla aleatoria base, para establecer reproducibilidad (por defecto `42`).
- `--outer-folds`: cantidad de *folds* hechos durante el *cross-validation* aplicado sobre el modelo en sí (por defecto `10`).
- `--output-dir`: ruta al directorio donde se almacenarán los resultados de la ejecución del modelo (por defecto `./results/graphhd_gsa`).

## Qué implementa GraphHD

1. Calcula una medida de centralidad por nodo y transforma esa medida en un **ranking**.
2. Al rango `r` le corresponde siempre el mismo hipervector bipolar aleatorio de dimensión D.
3. Para una arista `(u,v)`, aplica *binding* mediante multiplicación elemento a elemento de los hipervectores de `u` y `v`.
4. Agrupa (*bundling*) todas las aristas por voto mayoritario elemento a elemento para obtener un hipervector bipolar por grafo.

Los atributos y etiquetas de nodos/aristas se ignoran, porque el baseline de GraphHD del documento trabaja solo con la estructura del grafo.

## Qué implementa GSA

1. Normaliza los hipervectores de los grafos.
2. Para cada clase, aplica KMeans con `k` grupos. Si D es grande, puede usar una proyección aleatoria **solo para formar los grupos** (`--projection-dim`; 0 la desactiva).
3. Cada prototipo es la suma normalizada de los hipervectores del grupo.
4. Para un grafo nuevo, calcula similitud coseno con los prototipos de cada clase.
5. Aplica softmax estable con β dentro de cada clase y obtiene el puntaje como promedio ponderado de las similitudes.
6. Predice la clase con mayor puntaje.

## Evaluación y ausencia de fuga de información

En cada fold externo, `k` se selecciona únicamente dentro del conjunto de entrenamiento mediante CV estratificada interna. El fold de prueba externo se usa una sola vez después de seleccionar `k`. Se guardan:

- `fold_results.csv`: F1-macro, accuracy, k elegido, β y tiempos por fold.
- `summary.json`: medias/desvíos, configuración y frecuencia de los k seleccionados.

## Observación sobre `k = 1`

Con `k=1`, GSA queda con un único prototipo normalizado por clase y el softmax asigna peso 1 a ese prototipo, es decir, es equivalente a GraphHD.

