"""Reading, breaking and restoring a collection (section 2.4).

Run with ``uv run python -m hw3.crud`` after ``hw3.upload`` and ``hw3.ground_truth``.
"""

import hashlib
import json
from collections.abc import Iterator

import numpy as np
from qdrant_client import QdrantClient, models

from hw3.data import Payload, iter_payloads, load_neighbours, load_vectors
from hw3.qdrant import connect, describe, wait_until_green
from hw3.upload import MULTIPLE, SINGLE

QUERY_ID = 0
CAT = "Definitely not a cat, do not look into it"


def scroll_pages(
    client: QdrantClient,
    name: str,
    *,
    page_size: int,
    total: int | None = None,
    with_payload: bool = False,
    with_vectors: bool | list[str] = False,
) -> Iterator[list[models.Record]]:
    """Read ``total`` points (all by default) page by page."""
    offset: models.ExtendedPointId | None = None
    seen = 0
    while total is None or seen < total:
        limit = page_size if total is None else min(page_size, total - seen)
        page, offset = client.scroll(
            name, limit=limit, offset=offset, with_payload=with_payload, with_vectors=with_vectors
        )
        if page:
            yield page
        seen += len(page)
        if offset is None:
            return


def read_points(client: QdrantClient) -> None:
    """Section 2.4.1: ``scroll``, ``retrieve`` and pagination."""
    points, _ = client.scroll(SINGLE, limit=10, with_payload=False, with_vectors=True)
    ids = [point.id for point in points]
    # Over gRPC a payload that was not requested is {}, over REST it is None.
    assert all(not point.payload and len(point.vector) == 512 for point in points)
    print("scroll:", ids)

    records = client.retrieve(SINGLE, ids=ids, with_payload=True, with_vectors=False)
    assert {record.id for record in records} == set(ids)
    for record in records[:3]:
        print(f"retrieve: {record.id}: {record.payload['caption']}")

    pages = list(
        scroll_pages(client, MULTIPLE, page_size=10, total=100, with_vectors=["clip_default"])
    )
    assert [len(page) for page in pages] == [10] * 10
    assert len({point.id for page in pages for point in page}) == 100
    assert all(set(point.vector) == {"clip_default"} for page in pages for point in page)
    print(f"pagination: {len(pages)} pages, ids {pages[0][0].id}..{pages[-1][-1].id}")


def fingerprint(client: QdrantClient, name: str) -> str:
    """Hash of ids, vectors and payloads of the whole collection."""
    digest = hashlib.sha256()
    for page in scroll_pages(client, name, page_size=1000, with_payload=True, with_vectors=True):
        for point in page:
            digest.update(str(point.id).encode())
            digest.update(np.asarray(point.vector or [], dtype=np.float32).tobytes())
            digest.update(json.dumps(point.payload, sort_keys=True).encode())
    return digest.hexdigest()


def get_point(client: QdrantClient, point_id: int) -> models.Record:
    (point,) = client.retrieve(SINGLE, ids=[point_id], with_payload=True, with_vectors=True)
    return point


def has_vector(point: models.Record, expected: np.ndarray) -> bool:
    """Compare directions: with cosine distance Qdrant stores normalized vectors."""
    return np.allclose(point.vector, expected / np.linalg.norm(expected), atol=1e-5)


def search(client: QdrantClient, query: np.ndarray) -> list[tuple[int, float, str]]:
    points = client.query_points(SINGLE, query=query.tolist(), limit=10, with_payload=True).points
    return [(p.id, round(p.score, 4), (p.payload or {}).get("caption", "—")) for p in points]


def show(title: str, hits: list[tuple[int, float, str]]) -> None:
    print(f"\n{title}")
    for point_id, score, caption in hits:
        print(f"  {point_id:>6}  {score:+.4f}  {caption[:70]}")


def break_collection(
    client: QdrantClient, query: np.ndarray, neighbours: list[int], far_id: int
) -> None:
    """Section 2.4.2: spoil the neighbours of the query, checking every change.

    ``neighbours`` are the closest points to ``query``, ``far_id`` is an unrelated point.
    """
    replaced, moved, renamed, overwritten, trimmed, cleared, deleted, unvectored = neighbours
    before: dict[int, Payload] = {i: get_point(client, i).payload for i in neighbours}

    # The whole point: an opposite vector and a new payload.
    client.upsert(
        SINGLE,
        points=[
            models.PointStruct(id=replaced, vector=(-query).tolist(), payload={"caption": CAT})
        ],
        wait=True,
    )
    point = get_point(client, replaced)
    assert has_vector(point, -query)
    assert point.payload == {"caption": CAT}

    # Only vectors: a good result goes away, an unrelated one takes the first place.
    far_payload = get_point(client, far_id).payload
    client.update_vectors(
        SINGLE,
        points=[
            models.PointVectors(id=moved, vector=(-query).tolist()),
            models.PointVectors(id=far_id, vector=query.tolist()),
        ],
        wait=True,
    )
    point, far_point = get_point(client, moved), get_point(client, far_id)
    assert has_vector(point, -query)
    assert point.payload == before[moved]
    assert has_vector(far_point, query)
    assert far_point.payload == far_payload

    # Only the given payload keys, the others stay.
    client.set_payload(SINGLE, payload={"caption": CAT, "cat": True}, points=[renamed], wait=True)
    point = get_point(client, renamed)
    assert point.payload == before[renamed] | {"caption": CAT, "cat": True}

    # The whole payload is replaced.
    client.overwrite_payload(SINGLE, payload={"caption": CAT}, points=[overwritten], wait=True)
    assert get_point(client, overwritten).payload == {"caption": CAT}

    client.delete_payload(SINGLE, keys=["caption", "url"], points=[trimmed], wait=True)
    expected = {k: v for k, v in before[trimmed].items() if k not in {"caption", "url"}}
    assert get_point(client, trimmed).payload == expected

    client.clear_payload(SINGLE, points_selector=[cleared], wait=True)
    assert not get_point(client, cleared).payload

    count = client.count(SINGLE, exact=True).count
    client.delete(SINGLE, points_selector=[deleted], wait=True)
    assert client.retrieve(SINGLE, ids=[deleted]) == []
    assert client.count(SINGLE, exact=True).count == count - 1

    # The unnamed vector is addressed by an empty name. The point stays, but cannot be found.
    client.delete_vectors(SINGLE, vectors=[""], points=[unvectored], wait=True)
    point = get_point(client, unvectored)
    assert not point.vector
    assert point.payload == before[unvectored]


def check_original(client: QdrantClient, vectors: np.ndarray, ids: list[int]) -> None:
    """Make sure that an earlier interrupted run has not left the collection broken."""
    payloads = dict(enumerate(iter_payloads()))
    intact = client.count(SINGLE, exact=True).count == len(vectors) and all(
        point.payload == payloads[point.id]
        and has_vector(point, np.asarray(vectors[point.id], dtype=np.float32))
        for point in client.retrieve(SINGLE, ids=ids, with_payload=True, with_vectors=True)
    )
    if not intact:
        raise RuntimeError(f"{SINGLE} differs from the dataset, run `python -m hw3.upload` again")


def break_and_restore(client: QdrantClient) -> None:
    vectors = load_vectors()
    query = np.asarray(vectors[QUERY_ID], dtype=np.float32)
    original_hits = search(client, query)
    # The true neighbours are checked too: a spoiled point may be missing from the results.
    ids = {QUERY_ID, *load_neighbours()[QUERY_ID].tolist(), *(hit[0] for hit in original_hits)}
    check_original(client, vectors, sorted(ids))
    original_fingerprint = fingerprint(client, SINGLE)
    show("Before", original_hits)

    neighbours = [point_id for point_id, _, _ in original_hits if point_id != QUERY_ID][:8]
    # The least similar point of the dataset.
    far_id = client.query_points(SINGLE, query=(-query).tolist(), limit=1).points[0].id

    snapshot = client.create_snapshot(SINGLE, wait=True)
    print(f"\nSnapshot {snapshot.name}, {snapshot.size / 2**20:.0f} MiB")
    try:
        break_collection(client, query, neighbours, far_id)
        broken_hits = search(client, query)
        show("The incident is being investigated", broken_hits)
        assert broken_hits != original_hits
        assert fingerprint(client, SINGLE) != original_fingerprint
    finally:
        client.recover_snapshot(
            SINGLE,
            location=f"file:///qdrant/snapshots/{SINGLE}/{snapshot.name}",
            priority=models.SnapshotPriority.SNAPSHOT,
            wait=True,
        )
    wait_until_green(client, SINGLE)

    restored_hits = search(client, query)
    show("Restored, it was only the dev collection", restored_hits)
    assert restored_hits == original_hits
    assert fingerprint(client, SINGLE) == original_fingerprint
    client.delete_snapshot(SINGLE, snapshot.name, wait=True)
    print("\nAll points, vectors and payloads are the same as before")
    describe(client, SINGLE)


def main() -> None:
    client = connect()
    read_points(client)
    break_and_restore(client)


if __name__ == "__main__":
    main()
