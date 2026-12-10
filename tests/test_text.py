import pytest

import syuzhet as sz


@pytest.fixture(scope="module")
def joyce():
    return sz.get_text_as_string(sz.example_text_path("portrait"))


@pytest.fixture(scope="module")
def sents(joyce):
    return sz.get_sentences(joyce)


def test_text_file_read_as_single_string(joyce):
    assert isinstance(joyce, str)
    assert "\n" not in joyce


def test_get_text_as_string_joins_lines_with_space(tmp_path):
    p = tmp_path / "t.txt"
    p.write_bytes(b"line one\r\nline two\nline three\n")
    assert sz.get_text_as_string(p) == "line one line two line three"


def test_sentences_parsed(sents):
    assert isinstance(sents, list)
    assert len(sents) > 1
    assert sents[1] == "He was baby tuckoo."


def test_textshape_documented_example():
    x = [
        "Mr. Brown comes! He says hello. i give him coffee.  i will "
        "go at 5 p. m. eastern time.  Or somewhere in between!go there",
        "Marvin K. Mooney Will You Please Go Now!The time has come."
        "The time has come. The time is now. Just go. Go. GO!"
        "I don't care how.",
    ]
    nested = sz.get_sentences(x, as_vector=False)
    assert nested[0] == [
        "Mr. Brown comes!",
        "He says hello.",
        "i give him coffee.",
        "i will go at 5 p.m. eastern time.",
        "Or somewhere in between!",
        "go there",
    ]
    assert nested[1] == [
        "Marvin K. Mooney Will You Please Go Now!",
        "The time has come.",
        "The time has come.",
        "The time is now.",
        "Just go.",
        "Go.",
        "GO!",
        "I don't care how.",
    ]
    assert sz.get_sentences(x) == nested[0] + nested[1]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hello World. My name is Jonas.", ["Hello World.", "My name is Jonas."]),
        ("What is your name? My name is Jonas.", ["What is your name?", "My name is Jonas."]),
        ("Dr. Smith went home. He slept.", ["Dr. Smith went home.", "He slept."]),
        ("It cost $3.50 today. Wow.", ["It cost $3.50 today.", "Wow."]),
        ('He said "go." Then he left.', ['He said "go."', "Then he left."]),
    ],
)
def test_sentence_rules(text, expected):
    assert sz.get_sentences(text) == expected


def test_curly_quotes_fixed():
    assert sz.get_sentences("\u0093Hi.\u0094 Bye.") == ['"Hi."', "Bye."]
    assert sz.get_sentences("\u0093Hi.\u0094 Bye.", fix_curly_quotes=False)[0].startswith("\u0093")


def test_get_tokens():
    assert sz.get_tokens("Hello, World! It's me_too.") == ["hello", "world", "it", "s", "me_too"]
    assert sz.get_tokens("Hello World", lowercase=False) == ["Hello", "World"]
    assert sz.get_tokens(["a b", "c"]) == ["a", "b", "c"]
    assert sz.get_tokens("a-b c", pattern=r"\s") == ["a-b", "c"]


def test_non_string_rejected():
    with pytest.raises(TypeError):
        sz.get_sentences(42)
    with pytest.raises(TypeError):
        sz.get_sentences(["ok", 3])
