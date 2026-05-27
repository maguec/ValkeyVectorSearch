import argparse
import valkey
import numpy as np
from valkey.commands.search.field import VectorField
from valkey.commands.search.indexDefinition import IndexDefinition, IndexType
from valkey.commands.search.query import Query


def run_test(num_docs, dimensions):
    # Connect to Valkey
    r = valkey.Valkey(host="localhost", port=6379, decode_responses=False)
    index_name = "idx"

    # 1. Drop the index if it exists
    try:
        r.ft(index_name).dropindex(delete_documents=True)
        print(f"Existing index '{index_name}' dropped.")
    except valkey.exceptions.ResponseError:
        print(f"No existing index '{index_name}' found. Starting fresh.")

    # 2. Create the Index
    schema = (
        VectorField(
            "vector",
            "HNSW",
            {"TYPE": "FLOAT32", "DIM": dimensions, "DISTANCE_METRIC": "COSINE"},
        ),
    )
    r.ft(index_name).create_index(
        schema, definition=IndexDefinition(prefix=["doc:"], index_type=IndexType.HASH)
    )
    print(f"Index created with {dimensions} dimensions.")

    # 3. Fill documents
    print(f"Inserting {num_docs} documents...")
    pipeline = r.pipeline()
    for i in range(num_docs):
        # Generate random vector
        vec = np.random.rand(dimensions).astype(np.float32).tobytes()
        pipeline.hset(f"doc:{i}", mapping={"vector": vec})

        # Execute in batches of 1000 for efficiency
        if i % 1000 == 0:
            pipeline.execute()
    pipeline.execute()
    print("Insertion complete.")

    # 4. Test Search
    query_vec = np.random.rand(dimensions).astype(np.float32).tobytes()
    q = Query("*=>[KNN 5 @vector $vec]").dialect(2)

    # Pass params into the search method to avoid AttributeError
    results = r.ft(index_name).search(q, query_params={"vec": query_vec})

    print(f"Search found {results.total} total matches. Top 5 results:")
    for doc in results.docs:
        print(f" - {doc.id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Valkey Vector Search Load Test")
    parser.add_argument("num_docs", type=int, help="Number of documents to insert")
    parser.add_argument("dimensions", type=int, help="Dimensions of the vectors")

    args = parser.parse_args()
    run_test(args.num_docs, args.dimensions)
