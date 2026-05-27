import argparse
import valkey
import numpy as np
import progressbar
from valkey.commands.search.field import VectorField
from valkey.commands.search.indexDefinition import IndexDefinition, IndexType
from valkey.commands.search.query import Query


def run_test(num_docs, dimensions):
    r = valkey.Valkey(host="localhost", port=6379, decode_responses=False)
    index_name = "idx"

    # 1. Drop index if exists
    try:
        r.ft(index_name).dropindex(delete_documents=True)
    except valkey.exceptions.ResponseError:
        pass

    # 2. Create Index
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

    # 3. Batch Inserts with progressbar
    batch_size = 100
    print(f"Loading {num_docs} vectors ({dimensions}d)...")

    # Initialize the progress bar
    bar = progressbar.ProgressBar(max_value=num_docs)

    for i in range(0, num_docs, batch_size):
        pipeline = r.pipeline()
        end = min(i + batch_size, num_docs)

        for j in range(i, end):
            vec = np.random.rand(dimensions).astype(np.float32).tobytes()
            pipeline.hset(f"doc:{j}", mapping={"vector": vec})

        pipeline.execute()
        bar.update(end)

    bar.finish()

    # 4. Verification Search
    query_vec = np.random.rand(dimensions).astype(np.float32).tobytes()
    q = Query("*=>[KNN 5 @vector $vec]").dialect(2)
    results = r.ft(index_name).search(q, query_params={"vec": query_vec})

    print(f"\nDone. Found {results.total} matches.")
    if results.docs:
        print(f"Nearest ID: {results.docs[0].id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Valkey Vector Search Script")
    parser.add_argument("--num-docs", type=int, default=1000, help="Number of docs")
    parser.add_argument("--dimensions", type=int, default=512, help="Vector dimensions")

    args = parser.parse_args()
    run_test(args.num_docs, args.dimensions)
