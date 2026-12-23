"""Russian names for classifier labels."""

from src.consult_service.names import leaf_title


def test_known_label_is_a_short_russian_name() -> None:
    """A trained class becomes a phrase a gardener can read."""
    assert leaf_title("Apple/Apple_scab") == "Яблоня, парша"


def test_unknown_label_drops_the_machine_punctuation() -> None:
    """An unseen class is still readable."""
    assert leaf_title("Fig/Leaf_spot") == "Fig, Leaf spot"
