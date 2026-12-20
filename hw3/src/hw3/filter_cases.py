"""Filters of every type for the random payloads (section 3.4).

Every filter comes with the same condition written in plain Python, which tells how many points
it has to match.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from typing import Any

from qdrant_client import models

from hw3.data import Payload
from hw3.payload_generator import geo_points

PARIS = models.GeoPoint(**geo_points["Paris"])
EARTH_RADIUS = 6_371_000.0
HAS_ID = range(0, 100_000, 200)
# Bay of Biscay, Scotland, Baltic Sea, Hungary: contains Paris and London, but not Madrid or Rome.
POLYGON = [(-6.0, 44.0), (-6.0, 57.0), (18.0, 57.0), (18.0, 47.0), (-6.0, 44.0)]

PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType | models.TextIndexParams] = {
    "id_str": models.PayloadSchemaType.KEYWORD,
    "two_words": models.PayloadSchemaType.KEYWORD,
    "city.name": models.PayloadSchemaType.KEYWORD,
    "maybe": models.PayloadSchemaType.KEYWORD,
    "maybe_null": models.PayloadSchemaType.KEYWORD,
    "nested.array[].word": models.PayloadSchemaType.KEYWORD,
    "nested.array[].number": models.PayloadSchemaType.INTEGER,
    "rand_digit": models.PayloadSchemaType.INTEGER,
    "rand_signed_int": models.PayloadSchemaType.INTEGER,
    "rand_tuple": models.PayloadSchemaType.INTEGER,
    "rand_number": models.PayloadSchemaType.FLOAT,
    "rand_datetime": models.PayloadSchemaType.DATETIME,
    "rand_bool": models.PayloadSchemaType.BOOL,
    "text_data": models.PayloadSchemaType.UUID,
    "city.geo": models.PayloadSchemaType.GEO,
    "words": models.TextIndexParams(
        type=models.TextIndexType.TEXT,
        tokenizer=models.TokenizerType.WORD,
        lowercase=True,
        phrase_matching=True,
    ),
}


@dataclass(frozen=True)
class FilterCase:
    name: str
    data_type: str
    query_filter: models.Filter | None
    matches: Callable[[int, Payload], bool]  # gets the id and the payload of a point


def _field(key: str, **condition: Any) -> models.FieldCondition:  # noqa: ANN401
    return models.FieldCondition(key=key, **condition)


def _value(key: str, value: bool | int | str) -> models.FieldCondition:
    return _field(key, match=models.MatchValue(value=value))


def _must(*conditions: models.Condition) -> models.Filter:
    return models.Filter(must=list(conditions))


def parse_datetime(value: str | datetime) -> datetime:
    """Like Qdrant, treat datetimes without a time zone as UTC."""
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def distance(a: models.GeoPoint, lat: float, lon: float) -> float:
    """Haversine distance in meters."""
    lat_1, lat_2 = math.radians(a.lat), math.radians(lat)
    d_lat, d_lon = lat_2 - lat_1, math.radians(lon - a.lon)
    h = math.sin(d_lat / 2) ** 2 + math.cos(lat_1) * math.cos(lat_2) * math.sin(d_lon / 2) ** 2
    return 2 * EARTH_RADIUS * math.asin(math.sqrt(h))


def in_polygon(lat: float, lon: float) -> bool:
    """Ray casting: a point is inside if a ray from it crosses the border an odd number of times."""
    inside = False
    for (lon_1, lat_1), (lon_2, lat_2) in pairwise(POLYGON):
        if (lat_1 > lat) != (lat_2 > lat):
            crossing = lon_1 + (lat - lat_1) / (lat_2 - lat_1) * (lon_2 - lon_1)
            inside ^= lon < crossing
    return inside


JUNE, JULY = datetime(2000, 6, 1, tzinfo=UTC), datetime(2000, 7, 1, tzinfo=UTC)


def filter_cases(known_uuid: str) -> list[FilterCase]:
    """All filters; ``known_uuid`` is ``text_data`` of some point of the dataset.

    The first case has no filter: it shows what precision to expect from the graph alone.
    """
    return [
        FilterCase("no_filter", "any", None, lambda _, __: True),
        FilterCase(
            "match_value",
            "keyword",
            _must(_value("city.name", "Moscow")),
            lambda _, p: p["city"]["name"] == "Moscow",
        ),
        FilterCase(
            "match_any",
            "keyword array",
            _must(_field("two_words", match=models.MatchAny(any=["cat", "dog", "fox"]))),
            lambda _, p: bool({"cat", "dog", "fox"} & set(p["two_words"])),
        ),
        FilterCase(
            "match_except",
            "keyword",
            _must(_field("maybe", match=models.MatchExcept(**{"except": ["cat", "dog"]}))),
            lambda _, p: "maybe" in p and p["maybe"] not in {"cat", "dog"},
        ),
        FilterCase(
            "integer_match",
            "integer",
            _must(_value("rand_digit", 7)),
            lambda _, p: p["rand_digit"] == 7,
        ),
        FilterCase(
            "integer_range",
            "integer",
            _must(_field("rand_signed_int", range=models.Range(gte=-3, lt=3))),
            lambda _, p: -3 <= p["rand_signed_int"] < 3,
        ),
        FilterCase(
            "integer_array_range",
            "integer array",
            _must(_field("rand_tuple", range=models.Range(gt=95))),
            lambda _, p: any(x > 95 for x in p["rand_tuple"]),
        ),
        FilterCase(
            "float_range",
            "float",
            _must(_field("rand_number", range=models.Range(gte=0.25, lte=0.3))),
            lambda _, p: 0.25 <= p["rand_number"] <= 0.3,
        ),
        FilterCase(
            "datetime_range",
            "datetime",
            _must(_field("rand_datetime", range=models.DatetimeRange(gte=JUNE, lt=JULY))),
            lambda _, p: JUNE <= parse_datetime(p["rand_datetime"]) < JULY,
        ),
        FilterCase(
            "bool_match", "bool", _must(_value("rand_bool", True)), lambda _, p: p["rand_bool"]
        ),
        FilterCase(
            "uuid_match",
            "uuid",
            _must(_value("text_data", known_uuid)),
            lambda _, p: p["text_data"] == known_uuid,
        ),
        FilterCase(
            "geo_radius",
            "geo",
            _must(_field("city.geo", geo_radius=models.GeoRadius(center=PARIS, radius=500_000))),
            lambda _, p: distance(PARIS, **p["city"]["geo"]) <= 500_000,
        ),
        FilterCase(
            "geo_bounding_box",
            "geo",
            _must(
                _field(
                    "city.geo",
                    geo_bounding_box=models.GeoBoundingBox(
                        top_left=models.GeoPoint(lat=60.0, lon=20.0),
                        bottom_right=models.GeoPoint(lat=50.0, lon=45.0),
                    ),
                )
            ),
            lambda _, p: (
                50 <= p["city"]["geo"]["lat"] <= 60 and 20 <= p["city"]["geo"]["lon"] <= 45
            ),
        ),
        FilterCase(
            "geo_polygon",
            "geo",
            _must(
                _field(
                    "city.geo",
                    geo_polygon=models.GeoPolygon(
                        exterior=models.GeoLineString(
                            points=[models.GeoPoint(lon=lon, lat=lat) for lon, lat in POLYGON]
                        )
                    ),
                )
            ),
            lambda _, p: in_polygon(**p["city"]["geo"]),
        ),
        FilterCase(
            "text_all_words",
            "text",
            _must(_field("words", match=models.MatchText(text="dog cat"))),
            lambda _, p: {"cat", "dog"} <= set(p["words"].split()),
        ),
        FilterCase(
            "text_any_word",
            "text",
            _must(_field("words", match=models.MatchTextAny(text_any="dog cat"))),
            lambda _, p: bool({"cat", "dog"} & set(p["words"].split())),
        ),
        FilterCase(
            "text_phrase",
            "text",
            _must(_field("words", match=models.MatchPhrase(phrase="dog cat"))),
            lambda _, p: p["words"] == "dog cat",
        ),
        FilterCase(
            "is_empty",
            "missing, null or []",
            _must(models.IsEmptyCondition(is_empty=models.PayloadField(key="maybe_null"))),
            lambda _, p: p.get("maybe_null") is None,
        ),
        FilterCase(
            "is_null",
            "null",
            _must(models.IsNullCondition(is_null=models.PayloadField(key="maybe_null"))),
            lambda _, p: "maybe_null" in p and p["maybe_null"] is None,
        ),
        FilterCase(
            "values_count",
            "array length",
            _must(_field("id_str", values_count=models.ValuesCount(gte=4))),
            lambda _, p: len(p["id_str"]) >= 4,
        ),
        FilterCase(
            "nested",
            "array of objects",
            _must(
                models.NestedCondition(
                    nested=models.Nested(
                        key="nested.array",
                        filter=_must(
                            _value("word", "cat"), _field("number", range=models.Range(gte=5))
                        ),
                    )
                )
            ),
            lambda _, p: any(x["word"] == "cat" and x["number"] >= 5 for x in p["nested"]["array"]),
        ),
        FilterCase(
            "has_id",
            "point id",
            _must(models.HasIdCondition(has_id=list(HAS_ID))),
            lambda i, _: i in HAS_ID,
        ),
        FilterCase(
            "must_not",
            "bool, integer",
            models.Filter(
                must_not=[
                    _value("rand_bool", True),
                    _field("rand_digit", match=models.MatchAny(any=[0, 1, 2])),
                ]
            ),
            lambda _, p: not p["rand_bool"] and p["rand_digit"] > 2,
        ),
        FilterCase(
            "should",
            "keyword, float",
            models.Filter(
                should=[
                    _value("city.name", "Paris"),
                    _field("rand_number", range=models.Range(gt=0.9)),
                ]
            ),
            lambda _, p: p["city"]["name"] == "Paris" or p["rand_number"] > 0.9,
        ),
        FilterCase(
            "min_should",
            "bool, integer, float",
            models.Filter(
                min_should=models.MinShould(
                    conditions=[
                        _value("rand_bool", True),
                        _field("rand_digit", range=models.Range(gte=5)),
                        _field("rand_number", range=models.Range(lt=0.3)),
                    ],
                    min_count=2,
                )
            ),
            lambda _, p: p["rand_bool"] + (p["rand_digit"] >= 5) + (p["rand_number"] < 0.3) >= 2,
        ),
        FilterCase(
            "must_should_must_not",
            "integer, keyword, datetime",
            models.Filter(
                must=[_field("rand_signed_int", range=models.Range(gte=0))],
                should=[_value("maybe", "cat"), _value("two_words", "cat"), _value("id_str", "07")],
                must_not=[_field("rand_datetime", range=models.DatetimeRange(gte=JULY))],
            ),
            lambda _, p: (
                p["rand_signed_int"] >= 0
                and (p.get("maybe") == "cat" or "cat" in p["two_words"] or "07" in p["id_str"])
                and parse_datetime(p["rand_datetime"]) < JULY
            ),
        ),
    ]
