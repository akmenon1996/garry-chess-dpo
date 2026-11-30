import pytest
from human_chess.timecontrol import classify_control, initial_clock, moves_to_control, parse_control


class TestParseControl:
    @pytest.mark.parametrize(
        "input_str,expected",
        [
            ("60+1", [{"moves": None, "seconds": 60, "increment": 1}]),
            (
                "40/7200:3600+30",
                [
                    {"moves": 40, "seconds": 7200, "increment": 0},
                    {"moves": None, "seconds": 3600, "increment": 30},
                ],
            ),
        ],
    )
    def test_valid(self, input_str, expected):
        assert parse_control(input_str) == expected

    @pytest.mark.parametrize(
        "input_str",
        ["", "-", "?", "*60", "0+1", "0/7200", "60:30", "40/7200:20/3600:900:10", "60xyz"],
    )
    def test_invalid(self, input_str):
        assert parse_control(input_str) is None


class TestInitialClock:
    def test_valid(self):
        assert initial_clock("40/7200:3600+30") == 7200.0

    @pytest.mark.parametrize("input_str", ["", "-", "?"])
    def test_invalid(self, input_str):
        assert initial_clock(input_str) is None


class TestClassifyControl:
    @pytest.mark.parametrize(
        "input_str,expected",
        [
            ("60+1", "bullet"),
            ("180+2", "blitz"),
            ("600+0", "rapid"),
            ("5400+30", "classical"),
        ],
    )
    def test_valid(self, input_str, expected):
        assert classify_control(input_str) == expected

    @pytest.mark.parametrize("input_str", ["", "-", "?"])
    def test_invalid(self, input_str):
        assert classify_control(input_str) == "unknown"


class TestMovesToControl:
    def test_valid(self):
        assert moves_to_control("40/7200:20/3600:900+30", 40) == 1
        assert moves_to_control("40/7200:20/3600:900+30", 41) == 20
        assert moves_to_control("40/7200:20/3600:900+30", 60) == 1
        assert moves_to_control("40/7200:20/3600:900+30", 61) is None

    def test_invalid_input(self):
        with pytest.raises(ValueError):
            moves_to_control("60+1", 0)


@pytest.mark.parametrize(
    "value", ["", "-", "?", "*60", "0+1", "0/7200", "60:30", "40/7200:20/3600:900:10", "60xyz"]
)
def test_all_invalid_entrypoints(value):
    assert initial_clock(value) is None
    assert classify_control(value) == "unknown"
    assert moves_to_control(value, 1) is None


def test_zero_additional_time_rest_stage():
    assert parse_control("40/7200:0+10") == [
        dict(moves=40, seconds=7200, increment=0),
        dict(moves=None, seconds=0, increment=10),
    ]
    assert classify_control("40/7200:0+10") == "classical"
    assert parse_control("40/7200:0+0") is None
    assert parse_control("0+10") is None
