"""Module 8 — Applied Lab: Vector Retrieval.

Implement BM25, dense, and hybrid retrievers against a Weaviate index of the
CQADupStack + Stack Exchange technical-Q&A corpus, then evaluate all three on
the bundled 60-pair labeled set.

Methodology (canonical — autograder enforces):
- recall@k: gold_doc_id in top_k_returned_ids; mean over all queries.
- MRR: 1-indexed position of gold_doc_id in returned list of length 10;
  1/rank if found, 0 if not; mean over all queries.
- Hybrid alpha: 0.5 for the base assignment.
- Top-k for retrieval calls during evaluation: k=10; recall@5 is the top-5
  slice of those 10. One retrieval call per query.
"""

import json
from typing import Callable
import numpy as np
import weaviate

CLASS_NAME = "Post"


def create_schema(client: weaviate.Client) -> None:
    """Create the Post class in Weaviate.

    Properties:
      - doc_id (text, filterable): globally-unique "{subset}:{post_id}"
      - subset (text, filterable): one of "programmers" / "webmasters" / "android"
      - title (text, BM25-indexed)
      - question_text (text, BM25-indexed)
      - answer_text (text, BM25-indexed)
      - text (text, stored — NOT BM25-indexed; double-counts otherwise)

    Class-level config:
      - vectorizer: "none" (we supply vectors externally)
      - vectorIndexConfig: {"distance": "cosine"}
    """
    if client.schema.exists(CLASS_NAME):
        client.schema.delete_class(CLASS_NAME)

    class_def = {
        "class": CLASS_NAME,
        "vectorizer": "none",
        "vectorIndexConfig": {
            "distance": "cosine"
        },
        "properties": [
            {
                "name": "doc_id",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field"
            },
            {
                "name": "subset",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field"
            },
            {
                "name": "title",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word"
            },
            {
                "name": "question_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word"
            },
            {
                "name": "answer_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word"
            },
            {
                "name": "text",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": False,
                "tokenization": "word"
            }
        ]
    }
    client.schema.create_class(class_def)


def index_corpus(client: weaviate.Client, corpus_path: str, embedder) -> int:
    """Embed and ingest the corpus into the Post class."""
    rows = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    texts = [row["text"] for row in rows]
    embeddings = embedder.encode(texts, batch_size=64, convert_to_numpy=True)

    with client.batch(batch_size=100) as batch:
        for i, row in enumerate(rows):
            properties = {
                "doc_id": row["id"],
                "subset": row["subset"],
                "title": row["title"],
                "question_text": row["question_text"],
                "answer_text": row["answer_text"],
                "text": row["text"]
            }
            vec = embeddings[i].astype(np.float32).tolist()
            batch.add_data_object(
                data_object=properties,
                class_name=CLASS_NAME,
                vector=vec
            )
    
    client.batch.flush()

    result = client.query.aggregate(CLASS_NAME).with_meta_count().do()
    try:
        count = result["data"]["Aggregate"][CLASS_NAME][0]["meta"]["count"]
        return int(count)
    except (KeyError, IndexError, TypeError):
        return len(rows)


def bm25_search(client: weaviate.Client, query: str, k: int) -> list[str]:
    """BM25 retrieval. Return ordered list of doc_id strings, length <= k."""
    response = (
        client.query.get(CLASS_NAME, ["doc_id"])
        .with_bm25(query=query)
        .with_limit(k)
        .do()
    )
    
    try:
        hits = response["data"]["Get"][CLASS_NAME]
        return [hit["doc_id"] for hit in hits if hit.get("doc_id")]
    except (KeyError, TypeError):
        return []


def dense_search(client: weaviate.Client, query: str, k: int, embedder) -> list[str]:
    """Dense retrieval. Embed the query with the same embedder used at ingest."""
    qv = embedder.encode(query, convert_to_numpy=True).astype(np.float32).tolist()
    
    response = (
        client.query.get(CLASS_NAME, ["doc_id"])
        .with_near_vector({"vector": qv})
        .with_limit(k)
        .do()
    )
    
    try:
        hits = response["data"]["Get"][CLASS_NAME]
        return [hit["doc_id"] for hit in hits if hit.get("doc_id")]
    except (KeyError, TypeError):
        return []


def hybrid_search(client: weaviate.Client, query: str, k: int, embedder, alpha: float = 0.5) -> list[str]:
    """Hybrid retrieval. alpha=0.5 is the canonical mix for the base assignment."""
    qv = embedder.encode(query, convert_to_numpy=True).astype(np.float32).tolist()
    
    response = (
        client.query.get(CLASS_NAME, ["doc_id"])
        .with_hybrid(query=query, vector=qv, alpha=alpha)
        .with_limit(k)
        .do()
    )
    
    try:
        hits = response["data"]["Get"][CLASS_NAME]
        return [hit["doc_id"] for hit in hits if hit.get("doc_id")]
    except (KeyError, TypeError):
        return []


def evaluate_retriever(eval_path: str, search_fn: Callable, k_values=(5, 10)) -> dict:
    """Evaluate a retriever against the labeled set."""
    eval_rows = []
    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                eval_rows.append(json.loads(line))

    max_k = max(k_values)
    
    # Tracking lists for total metrics
    hits_at_5 = []
    hits_at_10 = []
    mrr_contributions = []
    
    # Tracking metrics per query type
    type_metrics = {}

    for row in eval_rows:
        query = row["query"]
        gold_id = row["gold_doc_id"]
        q_type = row["query_type"]
        
        if q_type not in type_metrics:
            type_metrics[q_type] = {"hits_5": [], "hits_10": [], "mrr": []}
            
        # Get top-10 results from a single retrieval call
        retrieved_ids = search_fn(query, k=max_k)
        
        # Calculate slices for Recall evaluation
        top_5_slice = retrieved_ids[:5]
        top_10_slice = retrieved_ids[:10]
        
        h5 = 1.0 if gold_id in top_5_slice else 0.0
        h10 = 1.0 if gold_id in top_10_slice else 0.0
        
        # MRR calculation (1-indexed rank)
        mrr_val = 0.0
        if gold_id in top_10_slice:
            rank = top_10_slice.index(gold_id) + 1
            mrr_val = 1.0 / rank

        # Append to global aggregates
        hits_at_5.append(h5)
        hits_at_10.append(h10)
        mrr_contributions.append(mrr_val)
        
        # Append to type-specific aggregates
        type_metrics[q_type]["hits_5"].append(h5)
        type_metrics[q_type]["hits_10"].append(h10)
        type_metrics[q_type]["mrr"].append(mrr_val)

    # Calculate final means safely
    by_type_output = {}
    for q_type, lists in type_metrics.items():
        by_type_output[q_type] = {
            "recall@5": float(np.mean(lists["hits_5"])) if lists["hits_5"] else 0.0,
            "recall@10": float(np.mean(lists["hits_10"])) if lists["hits_10"] else 0.0,
            "mrr": float(np.mean(lists["mrr"])) if lists["mrr"] else 0.0,
        }

    return {
        "recall@5": float(np.mean(hits_at_5)) if hits_at_5 else 0.0,
        "recall@10": float(np.mean(hits_at_10)) if hits_at_10 else 0.0,
        "mrr": float(np.mean(mrr_contributions)) if mrr_contributions else 0.0,
        "by_type": by_type_output
    }