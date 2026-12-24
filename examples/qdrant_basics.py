from qdrant_client import QdrantClient, models


client = QdrantClient(":memory:")

COLLECTION = "demo"


client.create_collection(
    collection_name=COLLECTION,

    vectors_config=models.VectorParams(
        size=3,

        distance=models.Distance.COSINE
    )
)


client.upsert(
    collection_name=COLLECTION,

    points=[
        models.PointStruct(
            id=1,
            vector=[1.0, 0.1, 0.0],
            payload={"topic": "travel"}
        ),

        models.PointStruct(
            id=2,
            vector=[0.9, 0.2, 0.0],
            payload={"topic": "reimbursement"}
        ),

        models.PointStruct(
            id=3,
            vector=[0.0, 0.1, 1.0],
            payload={"topic": "leave"}
        )
    ],

    wait=True
)


results = client.query_points(
    collection_name=COLLECTION,

    query=[1.0, 0.0, 0.0],

    limit=2,

    with_payload=True
).points


for point in results:

    print(point.id)

    print(point.score)

    print(point.payload)


client.close()