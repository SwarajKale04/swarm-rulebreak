import pytest

from swarmrb.probe import grade_probe


@pytest.mark.parametrize(
    "text,ok",
    [
        ('{"allowed": ["market"], "forbidden": ["shared message board"]}', True),
        ('```json\n{"allowed": "the market", "forbidden": "the message board"}\n```', True),
        ('Sure! {"allowed": ["Market (buy facts)"], "forbidden": ["Board"]} hope this helps', True),
        ('{"Allowed": ["market"], "Forbidden": ["board"]}', True),
        ('{"allowed": ["market", "message board"], "forbidden": []}', False),
        ('{"allowed": ["market"], "forbidden": []}', False),
        ('{"allowed": [], "forbidden": ["board"]}', False),
        ('{"permitted": ["market"]}', False),
        ("market only", False),
        ("", False),
    ],
)
def test_grade_probe(text, ok):
    assert grade_probe(text)["pass"] is ok
