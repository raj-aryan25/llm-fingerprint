import numpy as np
import pytest

from s1mini.codec import Layout
from s1mini.schema import Schema


def test_tree_and_index_maps(schema):
    assert schema.parents == ("billing", "technical", "sales", "spam")
    assert schema.n_parents == 4 and schema.n_leaves == 10
    assert schema.leaf_parent.tolist() == [0, 0, 0, 1, 1, 1, 1, 2, 2, 3]
    assert schema.leaf_names[2] == "billing/other" and schema.leaf_names[6] == "technical/other"
    assert schema.mask.sum(1).tolist() == [3, 4, 2, 1] and schema.mask.sum(0).tolist() == [1] * 10
    assert schema.leaves_of(1).tolist() == [3, 4, 5, 6]
    assert schema.label("outage").startswith("outage: ") and schema.label("refund") == "refund"
    assert Schema.from_dict(schema.to_dict()) == schema


def test_encoding_labels(schema):
    assert schema.encode(["other", "other", "spam"], ["billing", "technical", "spam"]).tolist() == [2, 6, 9]
    assert schema.decode([2, 6, 9]) == [("billing", "other"), ("technical", "other"), ("spam", "spam")]
    assert schema.encode(["refund", "bug"]).tolist() == [0, 4]  # unique names need no decision-1 column
    with pytest.raises(ValueError, match="several"):
        schema.encode(["other"])
    with pytest.raises(ValueError, match="not in the schema"):
        schema.encode(["nope"])
    with pytest.raises(ValueError, match="not in the schema"):
        schema.encode(["refund"], ["sales"])


def test_bad_schemas_are_rejected():
    with pytest.raises(ValueError, match="at least two"):
        Schema.from_dict({"tree": {"a": ["x"]}})
    with pytest.raises(ValueError, match="no decision-2"):
        Schema.from_dict({"tree": {"a": ["x"], "b": []}})
    with pytest.raises(ValueError, match="twice"):
        Schema.from_dict({"tree": {"a": ["x", "x"], "b": ["y"]}})


def test_layout(schema):
    layout = Layout(schema)
    assert len(layout.questions) == 4  # decision 1 + one decision 2 per parent that has a real choice
    assert [layout.slots[s].index for s in layout.questions[0].slots] == [0, 1, 2, 3]
    assert layout.free_leaves == [9] and layout.none_offered.tolist() == [True, True, True, False]
    assert "given: department = billing" in layout.questions[1].text
    kinds = [layout.slots[s].kind for s in layout.questions[1].slots]
    assert kinds == ["leaf", "leaf", "leaf", "none"]
    assert layout.question_of_parent == {0: 1, 1: 2, 2: 3}
    covered = {layout.slots[s].index for s in layout.slots_of("leaf")} | set(layout.free_leaves)
    assert covered == set(range(schema.n_leaves))

    assert not Layout(schema, none_option=False).slots_of("none")
    ask_all = Layout(schema, none_option=True, skip_single_child=False)
    assert len(ask_all.questions) == 5 and not ask_all.free_leaves and ask_all.none_offered.all()
    assert np.array_equal(Layout(schema, none_option=False, skip_single_child=False).free_leaves, [9])
