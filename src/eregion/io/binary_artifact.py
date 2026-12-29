from __future__ import annotations
from abc import ABCMeta, abstractmethod
from typing import Optional, Any, MutableMapping, Mapping, Generator, Type
from os import PathLike
from functools import singledispatch, wraps
import numpy as np
import pint
from astropy.table import Table
from astropy.units import Quantity
from dataclasses import dataclass
import warnings
import weakref

type PathType = str | bytes | PathLike
type MDatDct = dict[str, Any]


class NoPayloadError(AttributeError):
    """an AttributeError, so that hasattr() and copying work on a container which is not loaded"""


def check_no_units(dat, name: str) -> None:
    """Storing values with units is not implemented yet. Raise an error for them, because numpy may otherwise drop the unit silently."""
    # TODO: this needs to become a generic quantity once we have support for multiple unit libraries. For now it is only pint and astropy
    if isinstance(dat, (pint.Quantity, Quantity)):
        raise NotImplementedError(
            f"'{name}': storing values with units is not implemented yet. Store the plain values, and put the unit in the metadata"
        )


def ensure_payload(fun):
    @wraps(fun)
    def wrapper(selfarg, *args, **kwargs):
        if selfarg._payload is None:
            raise NoPayloadError(f"No payload present, cannot pass through command")
        return fun(selfarg, *args, **kwargs)

    return wrapper


@dataclass
class LazyLoadedDataContainer[UnderlyingT](metaclass=ABCMeta):
    """base class for individual lazily loaded data items (individual arrays or tables)"""

    _parent_artifact: BinaryArtifact | weakref.ref[BinaryArtifact]
    name: (
        str | int
    )  # an item which has no name in the file is known by its position instead
    _payload: Optional[UnderlyingT] = None

    @abstractmethod
    def load(self) -> None:
        """load the payload from disk"""

    def detach(self) -> None:
        """load the payload from disk and remove strong references to the parent artifact. Effectively this makes the Data Container outlive the opened file it came from. Note for some implementations this may result in a deep copy of the actual data happening"""
        self.load()
        if not isinstance(self._parent_artifact, weakref.ref):
            self._parent_artifact = weakref.ref(self._parent_artifact)
        self._payload_detach()

    def _payload_detach(self) -> None:
        pass

    @property
    def payload(self) -> UnderlyingT:
        """get the data payload (in native, underlying type, e.g. FITS HDU or HDF5 Dataset. If it it not already loaded, this will cause it to load from disk"""
        if not self.is_loaded:
            self.load()
        return self._payload

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """check whether the payload has already been loaded."""

    @property
    def parent(self) -> Optional[BinaryArtifact]:
        """get the artifact that produced this data container. Note it may have been unloaded if the container is detached"""
        match self._parent_artifact:
            case BinaryArtifact():
                return self._parent_artifact
            case weakref.ref():
                return self._parent_artifact()
            case _:
                raise TypeError("could not match type of parent artifact")

    @property
    @abstractmethod
    def metadata(self) -> MutableMapping[str, Any]:
        """return the (native, underlying type) metadata mapping for this item. Should not be recursively loaded for children,
        should also be implemented so as not to load the payload if it is not already loaded
        """

    @abstractmethod
    def as_array(self) -> np.ndarray:
        """get the data as a numpy array, whatever the file format. Raises TypeError if this is a table"""

    @abstractmethod
    def as_table(self) -> Table:
        """get the data as an astropy Table, whatever the file format. Raises TypeError if this is an array"""

    def as_masked_array(self) -> np.ma.MaskedArray:
        """get the data as a masked array. If no mask was stored with it, warns and masks nothing. The mask is a separate item, so the parent artifact is needed"""
        mask_name = f"{self.name}/mask"
        if self.parent is None:
            raise TypeError(
                f"cannot get the mask of '{self.name}', because its artifact is no longer loaded"
            )
        if mask_name not in self.parent:
            warnings.warn(
                f"'{self.name}' was not stored with a mask, so nothing is masked",
                stacklevel=2,
            )
            return np.ma.MaskedArray(self.as_array(), mask=False)
        return np.ma.MaskedArray(
            self.as_array(), mask=self.parent[mask_name].as_array().astype(bool)
        )

    # basic wrapping of attributes on the payload for convenience
    # this may turn out to not be enough, in which case we will eventually want to use
    # something like wrapt (external dependency)
    @ensure_payload
    def __getattr__(self, name):
        """pass through attribute access directly to the payload object, for convenience"""
        return getattr(self._payload, name)

    def __setattr__(self, name, val):
        """pass through attribute setting directly to the payload object, for conveience"""
        # the container's own fields are never passed through, and must be settable before there is a payload
        if name not in self.__dataclass_fields__:
            if self._payload is None:
                raise NoPayloadError(
                    "No payload present, cannot pass through attribute"
                )
            if hasattr(self._payload, name):
                setattr(self._payload, name, val)
                return
            else:
                # if an attribute doesn't already exist, don't create it.
                # It's likely a typo or similar. Also, extra attributes on e.g. astropy FITS HDUs
                # do not get saved, it's very unlikely the user intended that behaviour.
                # If you really _do_ want to make a new attribute on the payload, you can still do it directly
                # e.g. with item.payload.new_attr=  "some_silly_thing"
                raise AttributeError(
                    f"payload has no attribute named {name}, cannot pass through"
                )
        super().__setattr__(name, val)

    @ensure_payload
    def __getitem__(self, idx):
        """pass through subscripting to the proxy object"""
        return self._payload[idx]

    @ensure_payload
    def __setitem__(self, idx, val):
        self._payload[idx] = val

    @ensure_payload
    def __len__(self):
        return len(self._payload)

    @ensure_payload
    def __repr__(self):
        return f"{type(self).__name__}({repr(self._payload)})"

    @ensure_payload
    def __str__(self):
        return f"{type(self).__name__}({str(self._payload)})"


class BinaryArtifact(metaclass=ABCMeta):
    """base class for a binary (usually on-disk) artifact within Eregion results storage system. These binary artifacts must support the following features:

    - ability to store tabular data retaining datatypes in a round-trippable way
    - ability to store multi-D dense arrays in a round-trippable way

    Examples which could be implemented pretty easily include:
      - FITS files
      - HDF5 files
      - Zarr files
      - ASDF files

    """

    _type_registry: dict[str, Type[BinaryArtifact]] = dict()

    def __init_subclass__(cls, friendly_name: Optional[str] = None, **kwargs) -> None:
        """register subclasses automatically, to allow for discovery and such"""
        super().__init_subclass__(**kwargs)

        name = cls.__name__ if not friendly_name else friendly_name
        cls._type_registry[name] = cls
        cls.friendly_name = name

    location: PathType = None
    """The location on disk (or cloud, etc) of this artifact. None is perfectly valid for a loaded artifact, it may be constructed e.g. in RAM"""

    @classmethod
    @abstractmethod
    def load(
        cls, location: PathType, readonly: bool = True, lazy_load: bool = True, **kwargs
    ) -> BinaryArtifact:
        """load a Binary artifact of this type from disk, or remote storage."""

    @classmethod
    def identify_from_location(cls, location: PathType) -> Optional[bool]:
        """class method which attempts to identify whether the targeted artifact is of this specific BinaryArtifact type
           by only checking the location (for example, by checking file extension names). This method MAY NOT assume
        the ability to open the location. An implementation returning None indicates that such a check isn't possible, or is ambiguous. More heavyweight checks should be attempted to determine if the file is actually of the correct BinaryArtifact type
        """
        return None

    @classmethod
    @abstractmethod
    def identify(cls, location: PathType) -> bool:
        """class method which attempts to identify whether the targeted artifact is of this specific BinaryArtifact type
        by using "lightweight" methods if possible (i.e. short of fully obtaining and opening the whole artifact in memory). For example, may check the  magic  number in a binary file header, or attempt to load just the primary HDU of a FITS file, etc. An implementation may not return None, this check must be unambiguous. However, the test should NOT check the _validity_ of the full file (e.g. via checksums or similar) which would imply a full "heavyweight" check of the artifact.
        """

    @classmethod
    @abstractmethod
    def identify_and_load(
        cls, location: PathType, **loadkwargs
    ) -> Optional[BinaryArtifact]:
        """class method which identifies then loads an artifact of this type. It is not redundant with the above because it can save some
        (small) amount of i/o for example by re-using the open file object used in the identification check.
        """

    @classmethod
    @abstractmethod
    def make_empty(cls) -> BinaryArtifact:
        """make an empty Binary artifact (i.e. to be stored in RAM until saved)"""

    @abstractmethod
    def save(
        self,
        location: Optional[PathType] = None,
        allow_overwrite: bool = False,
        **saveopts,
    ) -> None:
        """save in-memory Binary artifact to a location"""

    @abstractmethod
    def add_table(
        self,
        tbl: Table,
        name: str,
        mdat: Optional[MDatDct] = None,
        readable: Optional[MDatDct] = None,
        note: Optional[str] = None,
    ) -> None:
        """Add a table to this binary artifact. It must be first converted to an astropy.Table object

        readable and note are for people who open the file with other tools. readable is further metadata, of which
        any that the format cannot hold is left out instead of being an error. note is text to replace the format's
        own advice on editing the metadata, if it has any"""

    @abstractmethod
    def add_dense_array(
        self,
        arry: np.ndarray,
        name: str,
        mdat: Optional[MDatDct] = None,
        readable: Optional[MDatDct] = None,
        note: Optional[str] = None,
    ) -> None:
        """Add a dense array to this binary artifact. It must first be converted to a numpy NDArray. readable and note
        are as for add_table"""

    def add_masked_array(
        self, arry: np.ma.MaskedArray, name: str, mdat: Optional[MDatDct] = None
    ) -> None:
        """Add a masked array, as two dense arrays: the values (including any under the mask), and the mask, called name/mask"""
        mask_name = f"{name}/mask"
        if mask_name in self:
            raise ValueError(f"there is already an item called '{mask_name}'")
        self.add_dense_array(arry.data, name, mdat)
        # not every format has a boolean array type
        self.add_dense_array(np.ma.getmaskarray(arry).astype(np.uint8), mask_name)

    def add_data(self, dat, name: str, mdat: Optional[MDatDct] = None) -> None:
        """Add binary data to the container (arrays, tables, whatever)."""
        check_no_units(dat, name)
        match dat:
            case Table():
                self.add_table(dat, name, mdat)
            case np.ma.MaskedArray():
                self.add_masked_array(dat, name, mdat)
            case np.ndarray():
                self.add_dense_array(dat, name, mdat)
            case _:
                raise TypeError(f"'{name}': cannot store a {type(dat).__name__}")

    @property
    def toplevel_metadata(self) -> MutableMapping[str, Any]:
        """access the "top level" metadata of the artifact (e.g. for a FITS file the Primary HDU header, for an HDF5 file the top level attributes"""
        return self.get_metadata(allow_full_load=False, recursive=False, flatten=False)

    @property
    def full_metadata_nested(self) -> MutableMapping[str, Any]:
        """access fully all the metadata for all data items. Metadata for child items comes out as a nested mapping. When accessed from this property it may imply a full deep load of the entire dataset"""
        return self.get_metadata(allow_full_load=True, recursive=True, flatten=False)

    @property
    def full_metadata_flat(self) -> MutableMapping[str, Any]:
        """access fully all the metadata for all data items. Flat dictionary with no hierarchy. Keys are renamed in a path style format for child items"""
        return self.get_metadata(allow_full_load=True, recursive=True, flatten=True)

    @abstractmethod
    def get_metadata(
        self, allow_full_load: bool, recursive: bool, flatten: bool
    ) -> MutableMapping[str, Any]:
        """metadata access function which the convenience properties are implemented in terms of."""
        pass

    def get_metadata_for(
        self, idx: str | int, recursive: bool = False
    ) -> MutableMapping[str, Any]:
        """metadata access function for a single data item"""
        ditem = self[idx]
        return ditem.metadata

    @abstractmethod
    def __getitem__(self, idx: str | int) -> LazyLoadedDataContainer:
        """access an array or table by its name"""
        pass

    @abstractmethod
    def __contains__(self, name: str) -> bool:
        """whether there is an array or table with this name"""

    @abstractmethod
    def __iter__(self) -> Generator[tuple[str | int, LazyLoadedDataContainer]]:
        """iterate over all binary data items in the artifact"""
        pass

    @abstractmethod
    def tables(self) -> Generator[tuple[str | int, LazyLoadedDataContainer]]:
        """iterate over binary tables in the artifact"""

    @abstractmethod
    def dense_arrays(self) -> Generator[tuple[str | int, LazyLoadedDataContainer]]:
        """iterate over dense arrays in the artifact"""


def get_available_artifact_plugins() -> dict[str, Type[BinaryArtifact]]:
    return BinaryArtifact._type_registry


def identify_and_load_artifact(
    location: PathType, location_only_checks: bool = True, **loadkwargs
) -> BinaryArtifact:
    """load an artifact of whichever registered type it is. Types which recognise the location are tried first. By default those are
    the only ones, so that nothing is opened just to find out what it is. Without location_only_checks, the types which cannot tell
    from the location are then tried too. loadkwargs are passed on to load(), e.g. readonly=False
    """
    for wanted in [True] if location_only_checks else [True, None]:
        for artifact_type in get_available_artifact_plugins().values():
            if artifact_type.identify_from_location(location) is wanted:
                artifact = artifact_type.identify_and_load(location, **loadkwargs)
                if artifact is not None:
                    return artifact
    hint = (
        " from its location (location_only_checks=False would also check the contents)"
        if location_only_checks
        else ""
    )
    raise ValueError(f"could not identify the type of '{location}'{hint}")
