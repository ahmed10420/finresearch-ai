"""Scenario de bout en bout generique (societe fictive Zeta) : table produits / services / total, texte MD&A, LLM scripte."""
import re
from types import SimpleNamespace

from finresearch.agents.common import AgentContext
from finresearch.agents.retrieval_grader import GRADER_SYSTEM
from finresearch.schemas import Chunk

from conftest import FakeRetriever

CTX_TEXT = "CONSOLIDATED STATEMENTS OF OPERATIONS\n(In millions)"
PREV = Chunk(chunk_id="Zeta_2024_10K::p0::c10", doc_name="Zeta_2024_10K", company="Zeta", fiscal_year=2024, page=0, kind="text", text=CTX_TEXT)
TABLE = Chunk(chunk_id="Zeta_2024_10K::p0::c11", doc_name="Zeta_2024_10K", company="Zeta", fiscal_year=2024, page=0, kind="table",
              section="income statement",
              text="| Years ended | 2024 | 2023 |\n| Products | $ | 294,866 | $ | 298,085 |\n| Services | 96,169 | 85,200 |\n| Total net sales | 391,035 | 383,285 |")
MDNA = Chunk(chunk_id="Zeta_2024_10K::p0::c12", doc_name="Zeta_2024_10K", company="Zeta", fiscal_year=2024, page=1, kind="text",
             text="Total net sales increased during 2024 compared to 2023, driven primarily by higher Services net sales.")
VALUES = {(2024, "product_sales"): 294866, (2023, "product_sales"): 298085, (2024, "service_sales"): 96169, (2023, "service_sales"): 85200,
          (2024, "revenue"): 391035, (2023, "revenue"): 383285}
Q = ("According to Zeta's FY2024 annual report, what were the main factors behind the increase in total net sales from FY2023 to FY2024? "
     "Explain the contribution of product and service sales and cite the annual report.")


class PipelineLLM:
    def __init__(self, plan, writer=None):
        self.plan, self.writer, self.roles, self.writer_users = plan, writer, [], []

    def complete_json(self, system, user, **kw):
        if system == GRADER_SYSTEM:
            self.roles.append("grader")
            n_topics = len(re.findall(r"^\d+\. ", user.split("Excerpts:")[0], re.M))
            idx = [int(m.group(1)) for m in re.finditer(r"^\[(\d+)\] ", user, re.M) if "Products |" in user.split(f"[{m.group(1)}] ", 1)[1][:400]]
            return {"topics": {str(i): idx for i in range(1, n_topics + 1)}, "reason": "table lists products, services and totals"}
        if "PLANNER" in system:
            self.roles.append("planner")
            return self.plan
        if "extract figures" in system:
            self.roles.append("extractor")
            year = int(re.search(r"Fiscal year: (\d+)", user).group(1))
            blocks = re.split(r"(?m)^\[S(\d+)\]", user.split("Excerpts:")[1])
            src = next((int(blocks[i]) for i in range(1, len(blocks), 2) if "Products |" in blocks[i + 1]), 1)
            out = [{"metric": m, "value": VALUES[(year, m)], "scale": "millions", "period": year, "source": f"S{src}", "quote": f"{m} {VALUES[(year, m)]:,}"}
                   for (y, m) in VALUES if y == year and f"- {m}:" in user]
            return {"values": out, "not_found": []}
        if "WRITER" in system:
            self.roles.append("writer")
            self.writer_users.append(user)
            sid = re.search(r"cite ((?:\[S\d+\])+)", user).group(1)
            return {"answer": self.writer(sid, len(self.writer_users)), "analysis": "", "limitations": []}
        raise AssertionError("role inconnu")


def make_ctx(llm, **kw):
    fake = FakeRetriever([MDNA, TABLE])
    fake.corpus = SimpleNamespace(by_id={c.chunk_id: c for c in (PREV, TABLE, MDNA)}, chunks=[PREV, TABLE, MDNA],
                                  resolve_company=fake.resolve_company, latest_year=fake.latest_year, docs=lambda: {})
    return AgentContext(llm=llm, retriever=fake, **kw)


GOOD = lambda sid, n: (f"Zeta's total net sales increased by 7,750 million USD from FY2023 to FY2024 {sid}. Product sales declined by "
                       f"3,219 million USD {sid} while service sales rose by 10,969 million USD {sid}.")
PLAN_QUAL = {"entities": ["Zeta"], "fiscal_years": [2024], "metrics": [], "computations": [], "question_type": "qualitative",
             "qualitative_queries": ["factors behind increase in total net sales", "contribution of product sales to net sales growth",
                                     "contribution of service sales to net sales growth"]}
PLAN_NUM = {"entities": ["Zeta"], "fiscal_years": [2023, 2024], "metrics": ["revenue", "product_sales", "service_sales"], "computations": [],
            "question_type": "comparison",
            "qualitative_queries": ["factors behind increase in total net sales", "contribution of product sales to net sales growth",
                                    "contribution of service sales to net sales growth"]}
