from finresearch.agents.writer import _relevant_source_excerpt, build_sources, _passages_block, write_node
from finresearch.schemas import Chunk, Plan
from finresearch.agents.common import AgentContext


def test_qualitative_quote_prefers_actual_revenue_drivers_over_accounting_header():
    text = 'Accounting policy and non-GAAP measures. ' * 35 + ' Services revenue grew, driven by advertising, App Store, and cloud services. '
    chunk = Chunk(chunk_id='a',doc_name='AAPL_2024_10K',company='Apple',fiscal_year=2024,page=0,kind='text',text=text)
    state = {'chunks':{'a':chunk},'passages':[chunk], 'values':{},'qualitative_evidence':[{'company':'Apple','year':2024,'topic':'Services revenue growth drivers','chunk_ids':['a'],'status':'accepted'}]}
    sources,sids=build_sources(state)
    assert len(sources)==1 and 'advertising' in sources[0].quote and 'cloud services' in sources[0].quote
    passage = _passages_block(state,sids)
    assert 'advertising' in passage


def test_excerpt_never_invents_text_and_numeric_default_is_prefix():
    text='Y'*900
    assert _relevant_source_excerpt(text,[]) == text[:700]


def test_retry_contains_previous_draft_and_feedback():
    from test_writer_v2 import ScriptedWriter, run, SALES, Q
    llm = ScriptedWriter('Product sales increased by 3,219 million USD [S1].', 'Product sales declined by 3,219 million USD [S1].')
    report=run(llm, calcs=list(SALES), question=Q)
    assert len(llm.users)==2
    assert 'PREVIOUS DRAFT' in llm.users[1]
    assert 'Product sales increased' in llm.users[1]
    assert 'VALIDATION FEEDBACK' in llm.users[1]
    assert 'declined' in report.answer
