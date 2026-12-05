
import argparse, json, re, hashlib, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINANCE = re.compile(r'\b(revenue|net sales|sales|income|assets|liabilit\w*|cash flows?|operating|margin|expenses?|debt|segments?|growth|taxes?|dividends?|equity|earnings|liquidity|working capital|risks?|investments?|cash equivalents|accounts receivable|business operations|cost of|research and development|market|customer|competition|supply chain|credit)\b', re.I)
NUMERIC = re.compile(r'(?:\$\s*\d[\d,.]*|\b\d[\d,]*\s*(?:%|percent|million|billion|trillion)\b)',re.I)
NOISE = re.compile(r'\b(table of contents|securities and exchange commission|washington,? d\.?c\.?|signature|index to|exhibit index|forward-looking statements)\b',re.I)
TOPICS = [
 ('revenue',r'\b(revenue|net sales|sales growth)\b', 'revenue and sales performance'),
 ('profitability',r'\b(operating income|gross profit|net income|operating margin|earnings)\b', 'profitability or earnings'),
 ('cashflow',r'\b(operating cash flow|cash flows|liquidity|cash equivalents|free cash flow)\b', 'cash generation and liquidity'),
 ('segment',r'\b(segment|geographic|business unit|subscription|product lines)\b', 'business segments or product lines'),
 ('risk',r'\b(risk factors?|competition|supply chain|uncertaint|cybersecurity|regulatory)\b', 'operational and business risks'),
 ('investment',r'\b(capital expenditures|research and development|investments|debt|financing)\b', 'investment and financing'),
]


def read_jsonl(path):
 with Path(path).open(encoding='utf-8') as f:
  for line in f:
   if line.strip(): yield json.loads(line)


def normalized(s): return re.sub(r'\s+',' ',s).strip()


def sentence_candidates(text):
 text=normalized(text)
 # Split on full stops/newlines, with a fallback to leading 300 words.
 sentences=re.split(r'(?<=[.!?;])\s+(?=[A-Z(])',text)
 out=[]
 for s in sentences:
  if 90<=len(s)<=540 and FINANCE.search(s) and not NOISE.search(s[:120]):out.append(s)
 return out[:15]


def candidates_for_doc(chunks):
 candidates=[]
 for ch in chunks:
  txt=ch.get('text') or ''
  if not 140<=len(txt)<=8500: continue
  if len(txt.split())<30:continue
  for sentence in sentence_candidates(txt):
   topics=[(name,label) for name,pattern,label in TOPICS if re.search(pattern,sentence,re.I)]
   if not topics:continue
   # Downrank long lists and boilerplate; prefer explanatory prose.
   list_ratio=(sentence.count('|')+sentence.count('•')) / max(1,len(sentence))
   score=(22 if NUMERIC.search(sentence) else 0)+min(45,len(sentence)//12)+len(topics)*7-(70 if list_ratio>.02 else 0)
   score+= 6 if ch.get('kind')=='text' else -5
   candidates.append((score, ch, sentence, topics))
 candidates.sort(key=lambda r:(-r[0],r[1]['chunk_id']))
 return candidates


def make_question(ch, sentence, topics, slot):
 doc=ch['doc_name']; year=ch.get('fiscal_year') or doc.split('_')[1];company=ch.get('company') or doc.split('_')[0]
 chosen=topics[slot % len(topics)]; topic, label=chosen
 # Distinct wording based on topical content, not copying the source sentence.
 if slot==0:
  if NUMERIC.search(sentence):
   q=f'In {company}\'s {year} annual report, what quantitative figures or changes are disclosed regarding {label}?'
   kind='quantitative_evidence'
  else:
   q=f'According to {company}\'s {year} 10-K, what does the company disclose about {label}?'
   kind='qualitative'
 else:
  if topic in ('risk','investment','segment'):
   q=f'What explanation does {company} provide in its {year} annual filing concerning {label}, and what supporting disclosure can be found?'
   kind='semantic_qualitative'
  elif NUMERIC.search(sentence):
   q=f'Identify the reported financial information that characterizes {label} for {company} in fiscal {year}.'
   kind='semantic_quantitative'
  else:
   q=f'How does {company} describe {label} in the FY{year} Form 10-K?'
   kind='semantic_qualitative'
 return q,kind


def build(chunks_path,official_path,out_dir):
 by_doc=collections.defaultdict(list); all_ids=set()
 for ch in read_jsonl(chunks_path):
  if ch.get('chunk_id') and ch.get('doc_name'):
   by_doc[ch['doc_name']].append(ch);all_ids.add(ch['chunk_id'])
 if len(by_doc)!=80:raise ValueError(f'Expected 80 reports, found {len(by_doc)}; check chunks.jsonl file!')
 official=list(read_jsonl(official_path))
 if len(official)!=41:raise ValueError(f'Expected exactly 41 official FinanceBench items, found {len(official)}')
 result=[]
 for i,r in enumerate(official,1):
  align=r.get('evidence_alignment') or {}
  gold=[x for x in align.get('gold_chunk_ids',[]) if x in all_ids]
  item={'id':f'FB{i:03d}','question':r['question'],'doc_name':r['finresearch_doc_name'],
        'source':'FinanceBench_official','category':'financebench_'+str(r.get('question_type') or 'mixed'),
        'answer':r.get('answer'),'gold_chunk_ids':gold,
        'gold_status':'aligned_evidence' if gold and align.get('complete') else 'metadata_only_not_scored',
        'split':r.get('eval_split','test'),'financebench_id':r.get('financebench_id'),
        'evidence_text':(r.get('evidence') or [{}])[0].get('evidence_text',''),
        'original_document':r.get('doc_name')}
  result.append(item)
 all_docs=sorted(by_doc)
 used=set()
 custom=[]
 for idx,doc in enumerate(all_docs):
  want=1 if idx==len(all_docs)-1 else 2  # 79*2+1=159
  ranked=candidates_for_doc(by_doc[doc]); picked=[]
  # Diversity: try distinct topical groups, chunks, and category types.
  for slot in range(want):
   eligible=[r for r in ranked if r[1]['chunk_id'] not in used and not any(r[3][0][0]==p[3][0][0] for p in picked)]
   if not eligible: eligible=[r for r in ranked if r[1]['chunk_id'] not in used]
   if not eligible:raise ValueError(f'No more grounded candidates for {doc}; manually author this report')
   rec=eligible[0];picked.append(rec);used.add(rec[1]['chunk_id'])
   _,ch,sentence,topics=rec
   q,kind=make_question(ch,sentence,topics,slot)
   custom.append({'id':f'CUSTOM_{doc}_{slot+1:02d}', 'question':q, 'doc_name':doc,
                  'source':'SEC_EDGAR_or_FinanceBench_indexed', 'category':kind,
                  'gold_chunk_ids':[ch['chunk_id']], 'gold_evidence_text':sentence,
                  'gold_status':'auto_anchored_retrieval_proxy_requires_review',
                  'answer':None,'split':'test' if idx%5 else 'dev',
                  'source_section':ch.get('section'),'source_page':ch.get('page')})
 result.extend(custom)
 assert len(result)==200,(len(result),len(custom))
 out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
 def save(path, rows):
  with path.open('w',encoding='utf8') as f:
   for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 save(out_dir/'questions_200_all.jsonl',result)
 save(out_dir/'questions_200_scored_proxy.jsonl',[r for r in result if r['gold_chunk_ids']])
 save(out_dir/'questions_financebench_41.jsonl',result[:41])
 save(out_dir/'questions_custom_159.jsonl',custom)
 cnt=collections.Counter(r['category'] for r in result)
 stat={'total':len(result),'official_FinanceBench':41,'auto_grounded_custom':len(custom),
       'distinct_docs_custom':len({r['doc_name'] for r in custom}),
       'official_aligned':sum(r['gold_status']=='aligned_evidence' for r in result),
       'official_metadata_only':sum(r['gold_status']=='metadata_only_not_scored' for r in result),
       'categories':dict(cnt), 'warning':'Auto-generated passage relevance is NOT verified financial QA ground truth; review each custom question before reporting scientific benchmark metrics.'}
 (out_dir/'dataset_manifest.json').write_text(json.dumps(stat,indent=2,ensure_ascii=False),encoding='utf8')
 print(json.dumps(stat,indent=2,ensure_ascii=False))
 return result

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--chunks',required=True);ap.add_argument('--official',default=str(ROOT/'datasets'/'financebench_original_41.jsonl'));ap.add_argument('--out',default=str(ROOT/'datasets'/'generated'))
 a=ap.parse_args();build(a.chunks,a.official,a.out)
