"""
Store xarray objects in a binary artifact of any format.

The values of each variable and coordinate go in their own dense array, or a table with one column
if they are text. A description of how they fit together (names, dimensions, attributes and dtypes)
goes in one more array, as UTF-8 JSON, so that it does not depend on what a format allows in its
metadata. The values of scalar variables go in the description too.

Each array's own metadata repeats its variable's name, dimensions and attributes, and its place in
a DataTree, for people who open the file with other tools. That copy is never read back.
"""

from __future__ import annotations

import json
from typing import Any, Iterable

import numpy as np
import xarray as xr
from astropy.table import Table

from .binary_artifact import BinaryArtifact, check_no_units

# to be increased whenever the layout of the JSON changes, so that older files can be recognised
_VERSION = 1

# the values and the readable metadata of each array or table, by the name of its item
type Arrays = dict[str, tuple[np.ndarray | Table, dict[str, Any]]]

_DESCRIPTION_NOTE = (
    "This array is UTF-8 JSON text, describing how the items named '{name}/...' make up an xarray "
    "object. To read it with astropy: json.loads(hdul['{name}'].data.tobytes())"
)
_ARRAY_NOTE = (
    "DIMS is in numpy order, so the last dimension of a FITS image is NAXIS1. Do not edit this "
    "header by hand. The values used on loading are in the JSON stored in '{name}', and editing only "
    "one of the two makes them inconsistent."
)


def add_dataset(artifact: BinaryArtifact, dataset: xr.Dataset, name: str) -> None:
    """
    Add a Dataset to an artifact. Attributes are stored as JSON, so numpy scalars come back as
    python numbers, and arrays and tuples as lists.
    """
    arrays: Arrays = {}
    description = _describe(dataset, name, arrays)
    _add(artifact, name, {"dataset": description}, arrays)


def read_dataset(artifact: BinaryArtifact, name: str) -> xr.Dataset:
    """Read a Dataset stored by `add_dataset`."""
    return _rebuild(artifact, _read_description(artifact, name, "dataset"))


def add_datatree(artifact: BinaryArtifact, tree: xr.DataTree, name: str) -> None:
    """Add a DataTree to an artifact, treating its nodes as `add_dataset` treats a Dataset."""
    arrays: Arrays = {}
    # coordinates inherited from outside this tree would be lost, so its top node keeps them
    nodes = {
        path: _describe(
            node.to_dataset(inherit=node is tree),
            name,
            arrays,
            {"NODE": "/" if node is tree else f"/{path}"},
        )
        for path, node in tree.subtree_with_keys
    }
    _add(artifact, name, {"datatree": {"name": tree.name, "nodes": nodes}}, arrays)


def read_datatree(artifact: BinaryArtifact, name: str) -> xr.DataTree:
    """Read a DataTree stored by `add_datatree`."""
    description = _read_description(artifact, name, "datatree")
    nodes = {
        path: _rebuild(artifact, node) for path, node in description["nodes"].items()
    }
    return xr.DataTree.from_dict(nodes, name=description["name"])


def _describe(
    dataset: xr.Dataset, name: str, arrays: Arrays, readable: dict[str, Any] = {}
) -> dict[str, Any]:
    """
    Describe a Dataset, and put the arrays it needs in `arrays`, by the name of their item, along
    with their readable metadata, to which `readable` is added.
    """
    _check_names(dataset.attrs)
    variables = {}
    for var_name, variable in dataset.variables.items():
        _check_names([var_name, *variable.attrs])
        check_no_units(variable.data, var_name)
        values = variable.values
        if values.dtype.kind not in "biufU":
            raise TypeError(f"cannot store '{var_name}', of type {values.dtype}")
        if values.ndim == 0:
            stored = {"values": values.tolist()}
        else:
            # numbered, because names that differ only in case would clash in FITS
            stored = {"item": f"{name}/{len(arrays) + 1}"}
            arrays[stored["item"]] = (
                _to_storable(values),
                {**readable, **_readable(var_name, variable)},
            )
        variables[var_name] = {
            **stored,
            "dims": variable.dims,
            "dtype": values.dtype.str,
            "coord": var_name in dataset.coords,
            "attrs": variable.attrs,
        }
    return {"variables": variables, "attrs": dataset.attrs}


def _to_storable(values: np.ndarray) -> np.ndarray | Table:
    """Convert types of array which not every format has."""
    match values.dtype.kind:
        case "U":
            return Table({"text": values})
        case "b":
            return values.astype(np.uint8)
        case _:
            return values


def _rebuild(artifact: BinaryArtifact, description: dict[str, Any]) -> xr.Dataset:
    data_vars, coords = {}, {}
    for var_name, var in description["variables"].items():
        if "item" not in var:
            values = np.array(var["values"])
        elif np.dtype(var["dtype"]).kind == "U":
            values = np.asarray(artifact[var["item"]].as_table()["text"])
        else:
            values = artifact[var["item"]].as_array()
        target = coords if var["coord"] else data_vars
        target[var_name] = (var["dims"], values.astype(var["dtype"]), var["attrs"])
    return xr.Dataset(data_vars, coords, description["attrs"])


def _add(
    artifact: BinaryArtifact, name: str, description: dict[str, Any], arrays: Arrays
) -> None:
    text = json.dumps({"version": _VERSION, **description}, default=_to_json)
    artifact.add_dense_array(
        np.frombuffer(text.encode(), dtype=np.uint8),
        name,
        note=_DESCRIPTION_NOTE.format(name=name),
    )
    for item, (values, readable) in arrays.items():
        add = (
            artifact.add_table
            if isinstance(values, Table)
            else artifact.add_dense_array
        )
        add(values, item, readable=readable, note=_ARRAY_NOTE.format(name=name))


def _readable(var_name: str, variable: xr.Variable) -> dict[str, Any]:
    readable = {"VARNAME": var_name, "DIMS": ",".join(variable.dims), **variable.attrs}
    if "units" in readable:
        readable["BUNIT"] = readable.pop("units")  # the usual FITS keyword
    return readable


def _read_description(artifact: BinaryArtifact, name: str, kind: str) -> dict[str, Any]:
    description = json.loads(artifact[name].as_array().tobytes())
    if description["version"] != _VERSION:
        raise ValueError(
            f"'{name}' has version {description['version']} of the layout, but only {_VERSION} is known"
        )
    if kind not in description:
        raise TypeError(f"'{name}' is not a {kind}")
    return description[kind]


def _check_names(names: Iterable[Any]) -> None:
    """JSON would silently turn other types of name into text."""
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"cannot store the name {name!r}, because it is not text")


def _to_json(value: Any) -> Any:
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f"cannot store an attribute of type {type(value).__name__}")
