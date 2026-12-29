import copy

import pytest
from astropy.table import Table

from eregion.io.binary_artifact import (
    LazyLoadedDataContainer,
    NoPayloadError,
)


class TableItem(LazyLoadedDataContainer[Table]):
    """A minimal item, whose payload is a table."""

    def load(self):
        self._payload = Table({"x": [1, 2, 3]})

    @property
    def is_loaded(self):
        return self._payload is not None

    @property
    def metadata(self):
        return {}

    def as_array(self):
        # Needs implementation because it's abstract
        raise TypeError("not an array")

    def as_table(self):
        return self.payload


def _make_test_table():
    table = Table({"x": [1, 2, 3]})
    item = TableItem(None, "a", table)
    return table, item


def test_container_can_be_created_without_a_payload():
    item = TableItem(None, "a")
    assert item.name == "a"
    assert not item.is_loaded


def test_setting_an_attribute_passes_through_to_the_payload():
    table, item = _make_test_table()
    item.meta = {"GAIN": 2}
    assert table.meta == {"GAIN": 2}


def test_nonexistent_attribute_raises_on_set():
    table, item = _make_test_table()
    with pytest.raises(AttributeError):
        item.whoops = "hello, I'm an unset attribute"


def test_setting_an_attribute_needs_a_loaded_payload():
    with pytest.raises(NoPayloadError):
        TableItem(None, "a").meta = {}


def test_payload_is_loaded_once_and_only_on_demand():
    item = TableItem(None, "a")

    assert not item.is_loaded

    payload = item.payload
    assert list(payload["x"]) == [1, 2, 3]
    assert item.payload is payload


def test_loaded_item_passes_access_through_to_the_payload():
    item = TableItem(None, "a")
    item.load()
    item["x"] = [4, 5, 6]
    assert list(item["x"]) == [4, 5, 6]
    assert len(item) == 3
    assert item.colnames == ["x"]
    assert repr(item).startswith("TableItem(<Table length=3>")


def test_passing_access_through_needs_a_loaded_payload():
    item = TableItem(None, "a")
    with pytest.raises(NoPayloadError):
        item["x"]
    with pytest.raises(NoPayloadError):
        len(item)
    assert not hasattr(item, "colnames")
    assert copy.copy(item).name == "a"


def test_as_table_loads_the_payload():
    item = TableItem(None, "a")
    assert list(item.as_table()["x"]) == [1, 2, 3]
    assert item.is_loaded
