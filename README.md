# FinResearch AI

**Système RAG multi-agent pour l'analyse de documents financiers et la réponse aux questions en langage naturel.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C) ![Qdrant](https://img.shields.io/badge/Qdrant-DC244C) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

## Présentation

FinResearch AI permet d'interroger les rapports financiers des entreprises en langage naturel. Le système combine une recherche documentaire hybride optimisée et une architecture multi-agent orchestrée par LangGraph pour extraire des informations financières, effectuer des calculs déterministes et générer des réponses accompagnées de leurs sources.

### Fonctionnalités principales

- Analyse financière et comparaison entre entreprises et exercices fiscaux.
- Recherche sémantique et lexicale avec reformulation des requêtes financières.
- Calcul automatique des indicateurs financiers et vérification de leur cohérence.
- Citation des sources et nouvelles tentatives de recherche lorsque les preuves sont insuffisantes.
- Interface Streamlit et API FastAPI.

## Architecture du système

```mermaid
flowchart TD
    U[Question utilisateur] --> P[Planner]
    P --> E[Extractor]
    E --> R[Recherche hybride et reranking]
    R --> E
    E --> C[Calculator]
    C --> V[Verifier]
    V -->|Nouvelle tentative si nécessaire| E
    V -->|Finalisation| W[Writer]
    W --> O[Réponse et sources]
```

| Composant | Rôle |
|---|---|
| **Planner** | Identifie les entreprises, les années, les indicateurs et les opérations nécessaires. |
| **Extractor** | Recherche les passages pertinents et extrait les valeurs financières justifiées par les sources. |
| **Calculator** | Effectue les calculs financiers à l'aide de fonctions Python déterministes. |
| **Verifier** | Vérifie la cohérence des résultats et déclenche une recherche corrective si nécessaire. |
| **Writer** | Génère la réponse finale accompagnée des sources documentaires. |

LangGraph orchestre les différentes étapes. GPT-OSS-120B est utilisé pour les tâches nécessitant un modèle de langage, tandis que les calculs et les vérifications numériques sont assurés par des composants Python.

## Pipeline de recherche documentaire

La stratégie finale, **R2b**, améliore la recherche hybride de référence grâce à une reformulation des requêtes qui élimine les instructions superflues tout en préservant les indices relatifs aux états financiers.

```mermaid
flowchart TD
    Q[Requête financière] --> A[Génération et reformulation de plusieurs requêtes]
    A --> D[Dense : BGE-M3 + Qdrant]
    A --> B[Sparse : BM25]
    D --> F[RRF + Table Boost]
    B --> F
    F --> M[Fusion des résultats multi-requêtes]
    M --> R[BGE-Reranker-v2-m3]
    R --> T[Top-K passages pertinents]
```

Le filtrage par métadonnées limite la recherche à l'entreprise et à l'exercice fiscal concernés lorsque ces informations sont disponibles. La fusion RRF (Reciprocal Rank Fusion) combine les classements sémantique et lexical. Le Table Boost favorise les tableaux financiers pour les questions numériques. Enfin, un cross-encoder reclasse les passages candidats selon leur pertinence.

## Corpus et benchmarks

Le corpus expérimental contient **153 rapports financiers et 96 481 fragments (chunks)** : 75 rapports HTML provenant de SEC EDGAR et 78 rapports PDF provenant de FinanceBench.

| Benchmark | Questions | Objectif |
|---|---:|---|
| FinanceBench | 150 | Recherche de documents et de pages de référence. |
| SEC XBRL | 362 | Recherche de valeurs financières de référence. |
| FinMultiHopQA | 100 | Recherche de preuves nécessitant plusieurs étapes ou documents. |

### Comparaison des architectures de recherche

| Méthode | Document Hit@5 | Page Hit@5 |
|---|---:|---:|
| BM25 | 56,00 % | 14,39 % |
| Dense | 92,00 % | 51,08 % |
| Hybrid RRF | 88,67 % | 41,73 % |
| **Hybrid + Table Boost + Reranking** | **93,33 %** | **58,27 %** |

### Comparaison des optimisations

| Configuration | FinanceBench Page Hit@5 | XBRL Value Hit@5 |
|---|---:|---:|
| Recherche hybride de référence (V3) | 58,27 % | 76,52 % |
| **Reformulation financière optimisée (R2b / V4)** | **66,91 %** | **82,87 %** |
| Routage, déduplication et reranking sur vues (V5) | 58,99 % | 79,56 % |
| V5 avec fusion pondérée Dense/BM25 (2:1) | 56,12 % | 80,94 % |

V5 utilise un routage dérivé de la question et un reranking sur des représentations condensées des passages, sans Table Boost. Sa variante pondérée augmente la contribution de la recherche dense. R2b est la configuration stable retenue pour ce dépôt.

Ces résultats mesurent les performances de recherche documentaire, et non l'exactitude des réponses finales. Les questions utilisées dans cette comparaison ne constituent pas un jeu de test indépendant.

**Notebooks d'évaluation :** [Comparaison des architectures](eval/scripts/evaluation-retrieval_4_config.ipynb) · [Comparaison des optimisations](eval/scripts/evaluation_retrieval_choix_r2b.ipynb)

## Technologies utilisées

Python · LangGraph · GPT-OSS-120B · Qdrant · BGE-M3 · BM25 · BGE-Reranker-v2-m3 · Streamlit · FastAPI · Jupyter / Kaggle · pytest

## Installation et utilisation

```bash
git clone https://github.com/ahmed10420/finresearch-ai.git
cd finresearch-ai
python -m venv .venv
```

Activer l'environnement virtuel (`source .venv/bin/activate` sous Linux/macOS ou `.\.venv\Scripts\Activate.ps1` sous Windows PowerShell), puis installer les dépendances :

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Créer un fichier `.env` à partir de `.env.example` et configurer le fournisseur du modèle de langage ainsi que les clés API conformément à `src/finresearch/config.py`. Restaurer ou construire le corpus documentaire et l'index vectoriel avant d'interroger le système. Ne jamais publier les véritables clés API.

Lancer l'interface :

```bash
streamlit run app/streamlit_app.py
```

Exemple de question : *What were Apple's capital expenditures in fiscal year 2024?*

Exécuter les tests : `python -m pytest -q tests`.

## Structure du projet

```text
app/                       Interface Streamlit
src/finresearch/agents/     Composants du workflow multi-agent
src/finresearch/retrieval/  Recherche hybride
src/finresearch/api/        Points d'accès API
src/finresearch/evaluation/ Outils d'évaluation
eval/scripts/              Notebooks d'évaluation
scripts/                   Scripts de maintenance
tests/                     Tests automatisés
```

## Limites et perspectives

Les métriques de recherche ne garantissent pas l'exactitude des réponses générées. L'alignement des pages, l'extraction numérique et le raisonnement multi-hop de bout en bout nécessitent des évaluations complémentaires. FinResearch AI est un outil d'analyse documentaire, et non un service de conseil en investissement.

## Ressources

[SEC EDGAR](https://www.sec.gov/edgar/search/) · [FinanceBench](https://github.com/patronus-ai/financebench) · [BGE-M3](https://huggingface.co/BAAI/bge-m3) · [BGE Reranker](https://huggingface.co/BAAI/bge-reranker-v2-m3) · [LangGraph](https://github.com/langchain-ai/langgraph)

## Authors
- Ahmed Gaabi ([@ahmed10420](https://github.com/ahmed10420))
- Mouaffak Yassine Haddar ([@MouaffakYassineHaddar](https://github.com/MouaffakYassineHaddar))
- Younes Abdelkefi ([@younes440](https://github.com/younes440))