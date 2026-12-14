from support_agent.agent.contracts.actions import InvalidAction, RetrieveAction
from support_agent.agent.retrieval.action import MAX_QUERIES, parse_retrieve_arguments


def test_valid_single_query() -> None:
    out = parse_retrieve_arguments("c1", '{"queries": ["return policy"]}')
    assert isinstance(out, RetrieveAction)
    assert out.call_id == "c1"
    assert out.queries == ("return policy",)


def test_valid_three_queries() -> None:
    out = parse_retrieve_arguments("c1", '{"queries": ["a", "b", "c"]}')
    assert isinstance(out, RetrieveAction)
    assert out.queries == ("a", "b", "c")


def test_too_many_queries() -> None:
    out = parse_retrieve_arguments("c1", '{"queries": ["a", "b", "c", "d"]}')
    assert isinstance(out, InvalidAction)


def test_empty_queries_list() -> None:
    out = parse_retrieve_arguments("c1", '{"queries": []}')
    assert isinstance(out, InvalidAction)


def test_blank_query_rejected() -> None:
    out = parse_retrieve_arguments("c1", '{"queries": ["  "]}')
    assert isinstance(out, InvalidAction)


def test_strips_and_dedups() -> None:
    out = parse_retrieve_arguments("c1", '{"queries": ["A", "a", " B "]}')
    assert isinstance(out, RetrieveAction)
    assert out.queries == ("A", "B")


def test_bad_json() -> None:
    assert isinstance(parse_retrieve_arguments("c1", "not json"), InvalidAction)


def test_non_dict_top_level() -> None:
    assert isinstance(parse_retrieve_arguments("c1", "[1,2]"), InvalidAction)


def test_missing_queries_key() -> None:
    assert isinstance(parse_retrieve_arguments("c1", '{"q": ["a"]}'), InvalidAction)


def test_queries_not_a_list() -> None:
    assert isinstance(parse_retrieve_arguments("c1", '{"queries": "x"}'), InvalidAction)


def test_non_string_item() -> None:
    assert isinstance(parse_retrieve_arguments("c1", '{"queries": ["a", 42]}'), InvalidAction)


def test_empty_arguments() -> None:
    assert isinstance(parse_retrieve_arguments("c1", ""), InvalidAction)


def test_max_queries_constant() -> None:
    assert MAX_QUERIES == 3
