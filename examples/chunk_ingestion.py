import argparse
import json
from data_config import POLICY_DIR
from services.embeddings import EmbeddingService
from services.chunking import TokenChunker
from services.chunk_store import ChunkQdrantStore
from services.ingestion import sync_pdf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', action='store_true')
    parser.add_argument('--query')
    parser.add_argument('--document')
    parser.add_argument('--delete-document')
    parser.add_argument('--size', type=int, default=160)
    parser.add_argument('--overlap', type=int, default=32)
    parser.add_argument('--revision-tag', default='default')
    args = parser.parse_args()
    if not (args.index or args.query or args.delete_document):
        parser.error('Specify --index, --query or --delete-document')
    embedder = EmbeddingService()
    chunker = TokenChunker(embedder.model.tokenizer, embedder.model.max_seq_length,
                           size=args.size, overlap=args.overlap)
    store = ChunkQdrantStore(embedder, chunker, revision_tag=args.revision_tag)
    try:
        store.ensure_collection()
        print('Collection:', store.collection)
        if args.index:
            paths = sorted(POLICY_DIR.glob('*.pdf'))
            if not paths:
                raise RuntimeError('No policy PDFs found')
            for path in paths:
                print(json.dumps(sync_pdf(path, chunker, store)))
        if args.delete_document:
            store.delete_document(args.delete_document)
        print('Stored chunks:', store.count())
        if args.query:
            for hit in store.search(args.query, document=args.document):
                print(f'\n{hit.document}, p. {hit.page} | {hit.score:.4f}\n{hit.text}')
    finally:
        store.close()


if __name__ == '__main__':
    main()
