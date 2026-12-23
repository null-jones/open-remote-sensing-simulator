"""WP-2.11d: the reader of a table of places. Exact columns, finite numbers, unique ids,
errors naming row and column; fuzzed."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from orss.scene.tables import MAX_TABLE_PROBLEMS, PlaceRow, read_places

HEADER = b"id,choice,x_m,y_m,heading_deg\n"


def read(body: bytes, **kwargs: object) -> tuple[list[PlaceRow], list[str]]:
    kwargs.setdefault("max_rows", 100)
    kwargs.setdefault("choices", ("van", "car"))
    return read_places(HEADER + body, **kwargs)  # type: ignore[arg-type]


def test_a_good_table_with_bom_crlf_quotes_and_blank_lines() -> None:
    data = (
        b"\xef\xbb\xbfid,choice,x_m,y_m,heading_deg\r\n"
        b'a1,van,12.31,-4.2,87.5\r\n\r\n"b_2","car",+1e2,.5,-360\r\n'
    )
    rows, problems = read_places(data, max_rows=10, choices=("van", "car"))
    assert problems == []
    assert rows == [
        PlaceRow(2, "a1", "van", 12.31, -4.2, 87.5),
        PlaceRow(4, "b_2", "car", 100.0, 0.5, -360.0),
    ]


@pytest.mark.parametrize(
    "header",
    [
        b"",
        b"id,choice,x_m,y_m\n",
        b"id,choice,x_m,y_m,heading_deg,scale\n",
        b"choice,id,x_m,y_m,heading_deg\n",
        b"id;choice;x_m;y_m;heading_deg\n",
        b"ID,choice,x_m,y_m,heading_deg\n",
    ],
)
def test_the_header_must_be_exact(header: bytes) -> None:
    rows, problems = read_places(header + b"a,van,0,0,0\n", max_rows=10)
    assert rows == []
    assert len(problems) == 1
    assert "row 1" in problems[0] or "header" in problems[0]
    assert "id,choice,x_m,y_m,heading_deg" in problems[0]


@pytest.mark.parametrize(
    ("body", "row", "column"),
    [
        (b"a,van,nan,0,0\n", 2, "x_m"),
        (b"a,van,0,inf,0\n", 2, "y_m"),
        (b"a,van,0,0,1e999\n", 2, "heading_deg"),
        (b"a,van,,0,0\n", 2, "x_m"),
        (b"a,van, 1,0,0\n", 2, "x_m"),
        (b"a,van,1_000,0,0\n", 2, "x_m"),
        (b"a,van,0x10,0,0\n", 2, "x_m"),
        (b"a,van,1000001,0,0\n", 2, "x_m"),
        (b"a,van,0,0,361\n", 2, "heading_deg"),
        (b"a,van,0,0,0\nb,truck,0,0,0\n", 3, "choice"),
        (b"a,van,0,0,0\nB,van,0,0,0\n", 3, "id"),
        (b"a-1,van,0,0,0\n", 2, "id"),
        (b",van,0,0,0\n", 2, "id"),
        (b"a,van,0,0,0\n\na,car,1,1,0\n", 4, "id"),
    ],
)
def test_a_bad_value_names_its_row_and_column(body: bytes, row: int, column: str) -> None:
    rows, problems = read(body)
    assert rows == []
    assert problems[0].startswith(f"row {row}, column {column}: ")


@pytest.mark.parametrize(
    ("body", "words"),
    [
        (b"a,van,0,0\n", "row 2: has 4 fields"),
        (b"a,van,0,0,0,0\n", "row 2: has 6 fields"),
        (b'a,van,0,0,"0\n', "not readable CSV"),
        (b"a,van,0,0,\x000\n", "row 2: holds a NUL"),
        (b"a,van,0,0,0\n\xff\n", "row 3: is not UTF-8"),
        (b"", "no rows"),
        (b"a," + b"v" * 200_000 + b",0,0,0\n", "not readable CSV"),
    ],
)
def test_a_broken_file_is_refused(body: bytes, words: str) -> None:
    rows, problems = read(body)
    assert rows == []
    assert words in problems[0]


def test_rows_ids_and_problems_are_bounded() -> None:
    body = b"".join(b"a%d,van,0,0,0\n" % i for i in range(11))
    assert read(body, max_rows=11)[1] == []
    assert "more than 10 rows" in read(body, max_rows=10)[1][0]
    assert "id" in read(b"abcdef,van,0,0,0\n", max_id_chars=5)[1][0]
    assert len(read(b"a,van,x,y,z\n" * 1000)[1]) <= MAX_TABLE_PROBLEMS + 3


def test_a_name_from_the_file_is_shown_escaped_and_short() -> None:
    _, problems = read("a,\u202e".encode() + b"x" * 500 + b",0,0,0\n")
    assert "\u202e" not in problems[0]
    assert len(problems[0]) < 200


FIELD = st.one_of(
    st.sampled_from(["a", "van", "1", "-1.5", "nan", "1e999", "", '"', ",", "\r", "\n", "\0"]),
    st.text(max_size=12),
)


@settings(max_examples=300, deadline=None)
@given(st.one_of(st.binary(max_size=200), st.lists(FIELD, max_size=40).map(",".join)))
def test_any_text_gives_rows_or_problems_and_never_raises(body: str | bytes) -> None:
    data = body.encode("utf-8", "replace") if isinstance(body, str) else body
    for text in (data, HEADER + data):
        rows, problems = read_places(text, max_rows=20, choices=("van",))
        assert bool(rows) != bool(problems)
        for row in rows:
            assert row.choice == "van"
            assert all(abs(v) <= 1_000_000 for v in (row.x_m, row.y_m, row.heading_deg))


@pytest.mark.parametrize(
    ("body", "words"),
    [
        (b"a,c," + b"1" * 33 + b",0,0\n", "at most 32 characters"),
        (b"a,c,12,5,0,0\n", "decimal point"),
        (b"a-1,c,0,0,0\n", "use '_' instead of '-'"),
    ],
)
def test_the_error_says_what_to_write(body: bytes, words: str) -> None:
    _, problems = read_places(b"id,choice,x_m,y_m,heading_deg\n" + body, max_rows=5)
    assert words in problems[0]


def test_a_tab_or_semicolon_header_is_told_about_commas() -> None:
    _, problems = read_places(b"id;choice;x_m;y_m;heading_deg\n", max_rows=5)
    assert "separated by commas" in problems[0]


def test_a_message_names_at_most_twenty_choices() -> None:
    names = [f"c{i:03d}" for i in range(100)]
    _, problems = read_places(
        b"id,choice,x_m,y_m,heading_deg\na,no,0,0,0\n", max_rows=5, choices=names
    )
    assert "c019 and 80 more; got" in problems[0]
    assert "c020" not in problems[0]
