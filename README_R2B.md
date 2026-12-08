# FinResearch AI — intégration R2b

R2b est le mode de recherche par défaut. Le mode legacy est conservé uniquement comme référence pour les expériences existantes. La recherche expérimentale V7 reste séparée de cette version.

## Contributions et provenance

La reformulation R2b provient du travail du collègue du projet. Le moteur hybride (BGE-M3, BM25, RRF, boost des tableaux, reranker) et les agents proviennent du projet original. L’intégration multi-requête et la préparation de cette version ont bénéficié d’une assistance ChatGPT. Les travaux expérimentaux séparés V7 ont également bénéficié de propositions de Claude. Les résultats historiques et leurs appellations doivent être conservés. Compléter les noms des contributeurs et la déclaration d’utilisation de l’IA selon les règles de l’établissement.

## Fonctionnement

Chaque requête est nettoyée en préservant les indices de sections financières. Recherche dense et BM25 (50 candidats par bras), fusion RRF et boost numérique 0,004. Les listes des différentes formulations sont fusionnées avant un reranking unique de 20 candidats au maximum. Le nombre de résultats et les filtres demandés par l’appelant sont conservés. Les modèles et l’index ne changent pas.

## Configuration

Définir `RETRIEVER_MODE=r2b` dans le fichier `.env` local. Ne jamais publier ce fichier ni les clés API. Configurer le corpus et les modèles conformément à l’environnement existant. Les configurations A et B conservent leurs baselines.

## Validation

`python -m pytest -q tests/test_r2b_integration.py` puis `python -m pytest -q tests`. Vérifier aussi le fonctionnement réel avec le corpus et le fournisseur LLM. Les tests simulés ne prouvent pas la performance de bout en bout.
