import pytest
from finresearch.retrieval.r2b import R2bRetriever, make_retriever, N, RERANK_N
from finresearch.retrieval.query_rewrite import rewrite_financial_query
from finresearch.retrieval.hybrid import rrf, has_numeric_intent, Retriever
from finresearch.schemas import Chunk
from finresearch.config import settings

class FakeCorpus:
    def __init__(self):
        self.chunks = [Chunk(chunk_id=f'{co}_{yr}::p0::c{i}', doc_name=f'{co}_{yr}', company=co,
                       fiscal_year=yr, page=0, kind='table' if i%2==0 else 'text',
                       section='cash flow statement' if i%2==0 else 'risks',
                       text=f'Example {co} {yr} value {i} table or narrative')
                       for co, yr, count in [('Apple',2024,25),('Apple',2023,5),('Microsoft',2024,5)] for i in range(count)]
        self.by_id = {c.chunk_id:c for c in self.chunks}
        self.calls=[]
    def companies(self): return sorted({c.company for c in self.chunks})
    def years_for(self, company): return sorted({c.fiscal_year for c in self.chunks if c.company==company})
    def resolve_company(self, name): return name if name in self.companies() else None
    def latest_year(self, company): return max(self.years_for(company),default=None)
    def _search(self,q,n,filters,arm):
        self.calls.append((arm,q,n,dict(filters or {})))
        def match(c):
            for key,val in (filters or {}).items():
                if getattr(c,key) not in (val if isinstance(val,list) else [val]): return False
            return True
        items=[c for c in self.chunks if match(c)]
        if arm=='bm': items=items[::-1]
        return [(c,1.) for c in items[:n]]
    def dense_search(self,q,n,filters=None): return self._search(q,n,filters,'dense')
    def bm25_search(self,q,n,filters=None): return self._search(q,n,filters,'bm')

class FakeReranker:
    def __init__(self): self.calls=[]
    def rerank(self,q,chunks,k): self.calls.append((q,len(chunks))); return chunks[:k]

@pytest.fixture
def setup_retriever(monkeypatch):
    monkeypatch.setattr(settings,'use_reranker',True)
    corpus=FakeCorpus(); reranker=FakeReranker()
    return corpus,reranker,R2bRetriever(corpus,reranker=reranker)

@pytest.mark.parametrize('q',['What was Apple CAPEX in 2024?', 'What was Apple total revenue in 2024?', 'Explain the risks'])
def test_retrieval_bounds(q,setup_retriever):
    corpus,reranker,r=setup_retriever
    out=r.search(q,k=10)
    assert r.last_branch=='R2b' and len(out)<=10
    assert len({c.chunk_id for c in out})==len(out)
    assert all(c is corpus.by_id[c.chunk_id] for c in out)
    assert all(call[2]==N for call in corpus.calls)
    assert all(n<=RERANK_N for _,n in reranker.calls)

def test_r2b_exact_single_query_reference(setup_retriever):
    corpus,reranker,r=setup_retriever
    q='Explain the risks in 2024. Please answer using the income statement.'
    clean=rewrite_financial_query(q)
    d=[c for c,_ in corpus.dense_search(clean,N,None)]
    b=[c for c,_ in corpus.bm25_search(clean,N,None)]
    boosts={c.chunk_id:.004 for c in d+b if c.kind=='table' or c.section in {'income statement','balance sheet','cash flow statement'}} if has_numeric_intent(clean) else None
    expected=rrf([d,b],boosts=boosts)[:RERANK_N][:10]
    assert r.search(q,10)==expected and reranker.calls[-1][0]==clean

def test_scope_is_preserved(setup_retriever):
    corpus,reranker,r=setup_retriever
    for q in ['What was Apple CAPEX in 2024?', 'What was Apple total revenue in 2024?', 'Explain the risks']:
        scope={'company':'Microsoft','fiscal_year':2024,'doc_name':'Microsoft_2024'}
        out=r.search(q,10,scope)
        assert out and all(c.company=='Microsoft' and c.fiscal_year==2024 and c.doc_name=='Microsoft_2024' for c in out)
    # Conflicting document-year must not silently relax explicit filters.
    assert r.search('What was Apple CAPEX in 2024?',10,{'company':'Apple','fiscal_year':2023,'doc_name':'Apple_2024'})==[]

@pytest.mark.parametrize('metrics', [['revenue'],['capex'],['net_income','capex'],['custom']])
def test_planned_multiquery(metrics,setup_retriever):
    corpus,reranker,r=setup_retriever
    queries=['Apple financial item fiscal year 2024','Apple alternative item fiscal year 2024']
    out=r.search_planned(queries,metrics=metrics,k=6,filters={'company':'Apple'},rerank_query='Apple 2024 financial item')
    assert r.last_branch=='R2b' and len(out)<=6 and out
    assert all(c.company=='Apple' for c in out)
    assert all(any(q==call[1] for call in corpus.calls) for q in queries)

def test_switch_and_empty(setup_retriever):
    corpus,_,r=setup_retriever
    assert isinstance(make_retriever(corpus,mode='legacy'),Retriever)
    assert make_retriever(corpus,mode='r2b').retriever_mode=='r2b'
    with pytest.raises(ValueError): make_retriever(corpus,mode='unknown')
    assert r.search_multi([])==[] and r.search('test',0)==[]

def test_original_graph_with_new_adapter(monkeypatch):
    pytest.importorskip('langgraph')
    from conftest import FakeLLM, make_chunk
    from finresearch.agents.common import AgentContext
    from finresearch.graph import run_graph
    monkeypatch.setattr(settings,'use_reranker',True)
    corpus=FakeCorpus(); corpus.chunks=[make_chunk()]
    corpus.by_id={c.chunk_id:c for c in corpus.chunks}
    r=R2bRetriever(corpus,reranker=FakeReranker())
    state=run_graph(AgentContext(llm=FakeLLM(),retriever=r), 'Compare ACME revenue growth and net margin in 2022')
    assert state['report'].sources and sum(r.route_counts.values())>0
    calcs={c.name:c.value for c in state['calcs']}
    assert calcs['yoy_growth:revenue']==pytest.approx(20.05,abs=1e-3)
    assert calcs['net_margin']==pytest.approx(12.511,abs=1e-3)
