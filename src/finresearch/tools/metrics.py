"""Catalogue des indicateurs canoniques, synonymes (requetes de recherche) et unites."""
from __future__ import annotations

METRICS: dict[str, dict] = {
    "revenue": dict(kind="amount", syn=["total revenues", "net sales", "net revenues", "revenue"],
                    hint="consolidated statements of income"),
    "cogs": dict(kind="amount", syn=["cost of sales", "cost of goods sold", "cost of revenue"],
                 hint="consolidated statements of income"),
    "gross_profit": dict(kind="amount", syn=["gross profit", "gross margin"], hint="consolidated statements of income"),
    "operating_income": dict(kind="amount", syn=["operating income", "income from operations"],
                             hint="consolidated statements of income"),
    "net_income": dict(kind="amount", syn=["net income", "net earnings", "net income attributable to"],
                       hint="consolidated statements of income"),
    "interest_expense": dict(kind="amount", syn=["interest expense"], hint="consolidated statements of income"),
    "diluted_eps": dict(kind="per_share", syn=["diluted earnings per share", "diluted EPS"],
                        hint="consolidated statements of income"),
    "operating_cash_flow": dict(kind="amount", syn=["net cash provided by operating activities"],
                                hint="consolidated statements of cash flows"),
    "capex": dict(kind="amount", syn=["purchases of property, plant and equipment", "capital expenditures"],
                  hint="consolidated statements of cash flows"),
    "total_assets": dict(kind="amount", syn=["total assets"], hint="consolidated balance sheets"),
    "total_liabilities": dict(kind="amount", syn=["total liabilities"], hint="consolidated balance sheets"),
    "total_equity": dict(kind="amount", syn=["total shareholders' equity", "total stockholders' equity", "total equity"],
                         hint="consolidated balance sheets"),
    "total_debt": dict(kind="amount", syn=["total debt", "long-term debt", "short-term borrowings"],
                       hint="consolidated balance sheets debt note"),
    "current_assets": dict(kind="amount", syn=["total current assets"], hint="consolidated balance sheets"),
    "current_liabilities": dict(kind="amount", syn=["total current liabilities"], hint="consolidated balance sheets"),
    "cash": dict(kind="amount", syn=["cash and cash equivalents"], hint="consolidated balance sheets"),
    "inventory": dict(kind="amount", syn=["inventories", "inventory"], hint="consolidated balance sheets"),
    "accounts_receivable": dict(kind="amount", syn=["accounts receivable", "trade receivables"],
                                hint="consolidated balance sheets"),
}

NUMERIC_INTENT_WORDS = (
    "revenue", "sales", "income", "profit", "margin", "assets", "liabilities", "equity", "debt", "cash",
    "capex", "capital expenditure", "ratio", "eps", "earnings", "expense", "how much", "what is the", "amount",
)


def is_amount(metric: str) -> bool:
    return METRICS.get(metric, {}).get("kind", "amount") == "amount"


def retrieval_queries(entity: str, year: int | None, metric: str, description: str | None = None) -> list[str]:
    """Requetes deterministes pour un (entite, exercice, indicateur) : plusieurs formulations complementaires."""
    ytxt = f"fiscal year {year}" if year else ""
    if metric in METRICS:
        m = METRICS[metric]
        qs = [f"{entity} {m['syn'][0]} {ytxt} {m['hint']}"]
        qs += [f"{entity} {s} {ytxt}" for s in m["syn"][1:2]]
        return qs
    text = description or metric.replace("_", " ")
    return [f"{entity} {text} {ytxt}"]
