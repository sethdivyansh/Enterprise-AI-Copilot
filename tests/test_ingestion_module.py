import importlib.util
from pathlib import Path
import os
import re
import tempfile
from types import SimpleNamespace
import unittest
import fitz
import numpy as np
from services.chunking import TokenChunker, digest
from services.ingestion import parse_pdf, build_chunks, plan_sync, sync_pdf, unique_texts

POLICIES = Path(os.getenv('COPILOT_TEST_POLICIES', str(Path(__file__).resolve().parents[1] / 'data' / 'policies')))


class FakeTokenizer:
    """Whitespace approximation for deterministic offline tests, NOT MiniLM."""
    is_fast = True
    def num_special_tokens_to_add(self, pair=False): return 2
    def __call__(self, text, add_special_tokens=False, **kwargs):
        offsets = [m.span() for m in re.finditer(r'\S+', text)]
        return {'offset_mapping': offsets, 'input_ids': list(range(len(offsets) + (2 if add_special_tokens else 0)))}


class FakeStore:
    def __init__(self):
        self.embedder = SimpleNamespace(model_name='fake')
        self.points, self.fail = {}, False
    def document_payloads(self, document):
        return {k:v for k,v in self.points.items() if v['document'] == document}
    def upsert_payloads(self, changed):
        if self.fail: raise RuntimeError('simulated write error')
        self.points.update(changed)
    def delete_ids(self, ids):
        for pid in ids: del self.points[pid]


def write_pdf(path, texts):
    with fitz.open() as pdf:
        for text in texts:
            p = pdf.new_page()
            if text: p.insert_text((60,60), text)
        pdf.save(str(path))


class IngestionTests(unittest.TestCase):
    def setUp(self):
        self.c = TokenChunker(FakeTokenizer(), 12, size=8, overlap=2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'Test.pdf'

    def test_limits(self):
        for size, overlap in [(0,0),(8,8),(11,2),(8,-1)]:
            with self.assertRaises(ValueError): TokenChunker(FakeTokenizer(), 12, size, overlap)

    def test_window_overlap_and_offsets(self):
        text = ' '.join('word'+str(i) for i in range(23))
        chunks = self.c.split('X.pdf',1,text)
        self.assertEqual([c.token_count for c in chunks], [8,8,8,5])
        for a,b in zip(chunks,chunks[1:]): self.assertEqual(a.text.split()[-2:], b.text.split()[:2])
        for c in chunks: self.assertEqual(c.text,text[c.start:c.end])
        self.assertEqual(set(text.split()),set(w for c in chunks for w in c.text.split()))

    def test_boundary_preference(self):
        c = self.c.split('X.pdf',1,'one two three four five six. seven eight nine ten eleven')
        self.assertEqual(c[0].token_count,6)
        self.assertTrue(c[0].text.endswith('.'))

    def test_short_page(self):
        self.assertEqual(len(self.c.split('X.pdf',1,'short text')),1)

    def test_stable_ids_and_hashes(self):
        a = self.c.split('X.pdf',1,'old text')[0]
        b = self.c.split('X.pdf',1,'new text')[0]
        self.assertEqual(a.id,b.id)
        self.assertNotEqual(digest(a.text),digest(b.text))
        self.assertNotEqual(a.id,self.c.split('X.pdf',2,'old text')[0].id)

    def test_dedup_preserves_case(self):
        self.assertEqual(unique_texts([{'text':'a'},{'text':'a'},{'text':'A'}]),['a','A'])

    def test_plan(self):
        self.assertEqual(plan_sync({'a':1,'b':2,'c':3},{'a':1,'b':4,'d':5}),({'b':4,'d':5},['c'],1))

    def test_pdf_fixtures(self):
        parsed = [parse_pdf(p) for p in sorted(POLICIES.glob('*.pdf'))]
        self.assertEqual(len(parsed),3)
        self.assertEqual(sum(len(p.pages) for p in parsed),5)
        travel = next(p for p in parsed if p.document == 'Travel_Policy.pdf')
        self.assertIn('25,000',travel.pages[2])
        for pdf in parsed:
            for chunk in build_chunks(pdf,self.c):
                self.assertEqual(chunk.text,pdf.pages[chunk.page-1][chunk.start:chunk.end])
                self.assertLessEqual(chunk.token_count,8)

    def test_unchanged_run(self):
        write_pdf(self.path,['one two three four five six seven eight nine ten'])
        store = FakeStore()
        first = sync_pdf(self.path,self.c,store)
        second = sync_pdf(self.path,self.c,store)
        self.assertEqual(first['upserted'],2)
        self.assertEqual(second['upserted'],0)
        self.assertEqual(second['unchanged'],2)

    def test_update_and_shorten(self):
        write_pdf(self.path,['one two three four five six seven eight nine ten','second page'])
        store = FakeStore(); sync_pdf(self.path,self.c,store)
        self.path.unlink(); write_pdf(self.path,['changed first page'])
        r = sync_pdf(self.path,self.c,store)
        self.assertEqual((r['upserted'],r['deleted'],len(store.points)),(1,2,1))

    def test_blank_or_bad_pdf_preserves_existing(self):
        write_pdf(self.path,['valid first page'])
        store = FakeStore(); sync_pdf(self.path,self.c,store); old = dict(store.points)
        self.path.unlink(); write_pdf(self.path,[''])
        with self.assertRaises(ValueError): sync_pdf(self.path,self.c,store)
        self.assertEqual(store.points,old)
        self.path.write_bytes(b'not a pdf')
        with self.assertRaises(Exception): sync_pdf(self.path,self.c,store)
        self.assertEqual(store.points,old)

    def test_failed_upsert_does_not_delete(self):
        write_pdf(self.path,['one two three four five six seven eight nine ten'])
        store=FakeStore(); sync_pdf(self.path,self.c,store); old=dict(store.points)
        self.path.unlink(); write_pdf(self.path,['new text'])
        store.fail=True
        with self.assertRaises(RuntimeError): sync_pdf(self.path,self.c,store)
        self.assertEqual(store.points,old)

    @unittest.skipUnless(importlib.util.find_spec('qdrant_client'), 'qdrant-client unavailable')
    def test_real_qdrant_with_fake_embeddings(self):
        from qdrant_client import QdrantClient
        from services.chunk_store import ChunkQdrantStore
        class Embedder:
            model_name='fake'
            dimension=2
            def embed_documents(self,texts): return np.array([[1.,.2] for _ in texts])
            def embed_query(self,text): return np.array([1.,.2])
        store=ChunkQdrantStore(Embedder(),self.c,client=QdrantClient(':memory:'),remote=False)
        self.addCleanup(store.close); store.ensure_collection()
        write_pdf(self.path,['one two three four five six seven eight nine ten'])
        sync_pdf(self.path,self.c,store)
        self.assertEqual(store.count(),2)
        self.assertEqual(sync_pdf(self.path,self.c,store)['unchanged'],2)
        self.assertTrue(store.search('test',document='Test.pdf'))
        self.path.unlink(); write_pdf(self.path,['changed'])
        sync_pdf(self.path,self.c,store)
        self.assertEqual(store.count(),1)
        self.assertEqual(store.search('test')[0].text,'changed')

    @unittest.skipUnless(importlib.util.find_spec('sentence_transformers') and os.getenv('COPILOT_TEST_MINILM')=='1', 'real MiniLM opt-in; dependencies/model required')
    def test_real_minilm_budget(self):
        from services.embeddings import EmbeddingService
        e=EmbeddingService(); c=TokenChunker(e.model.tokenizer,e.model.max_seq_length)
        chunks=build_chunks(parse_pdf(POLICIES/'Travel_Policy.pdf'),c)
        vectors=e.embed_documents([x.text for x in chunks])
        self.assertEqual(vectors.shape,(len(chunks),e.dimension))
        self.assertTrue(all(x.token_count <= 160 for x in chunks))

if __name__ == '__main__': unittest.main()
