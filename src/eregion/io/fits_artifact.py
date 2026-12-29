from __future__ import annotations
from typing import Optional, Any, Generator, Iterable, MutableMapping
from .binary_artifact import (
    BinaryArtifact,
    LazyLoadedDataContainer,
    MDatDct,
    PathType,
    check_no_units,
)
import numpy as np
from astropy.io import fits
from astropy.table import Column, Table
from astropy.time import Time
from astropy.io.fits.connect import is_column_keyword
from astropy.io.fits.hdu.base import _BaseHDU
from astropy.io.fits.verify import VerifyWarning
import os
import re
import tempfile
import textwrap
import warnings

# astropy.fits.connect.is_fits exists, but seems very Janky IMO. Internally it just checks these extensions
# if you pass it a location on disk
_FITS_EXTENSIONS = [
    ".fits",
    ".fits.gz",
    ".fits.fz",
    ".fit",
    ".fit.gz",
    ".fts",
    ".fts.gz",
]

_DO_NOT_EDIT = (
    "Do not edit this header by hand. The name, types, units and metadata of the data "
    "are read from it when it is loaded."
)

# header keywords which describe the file itself, or are comments, so are not the user's metadata
_NOT_USER_METADATA = re.compile(
    r"SIMPLE|XTENSION|BITPIX|NAXIS\d*|EXTEND|PCOUNT|GCOUNT|GROUPS|TFIELDS|THEAP"
    r"|EXTNAME|EXTVER|EXTLEVEL|BSCALE|BZERO|BLANK|CHECKSUM|DATASUM|COMMENT|HISTORY|"
)


def _is_user_metadata(key: str) -> bool:
    return not (
        _NOT_USER_METADATA.fullmatch(key.upper()) or is_column_keyword(key.upper())
    )


def _user_metadata(header: fits.Header) -> MDatDct:
    return {key: val for key, val in header.items() if _is_user_metadata(key)}


def _add_user_metadata(header: fits.Header, mdat: MDatDct) -> None:
    for key, val in mdat.items():
        if not _is_user_metadata(key):
            raise ValueError(
                f"'{key}' is reserved by FITS, so it cannot be used for metadata"
            )
        with warnings.catch_warnings():
            # names over 8 characters are stored with the widely supported HIERARCH convention,
            # and need the explicit prefix if they contain '.', or astropy writes numbers as text
            warnings.filterwarnings("ignore", "Keyword name", VerifyWarning)
            header[f"HIERARCH {key}" if "." in key else key] = val


def _is_table(hdu: _BaseHDU) -> bool:
    return isinstance(hdu, (fits.BinTableHDU, fits.TableHDU))


def _text_columns(tbl: Table) -> Table:
    """astropy's functions which convert text only work on tables without special columns such as Time"""
    return Table(
        [
            col
            for col in tbl.itercols()
            if isinstance(col, Column) and col.dtype.kind in "SU"
        ],
        copy=False,
    )


class FITSHDULazyLoad(LazyLoadedDataContainer[_BaseHDU]):
    """a single HDU. The payload is the HDU itself, of which astropy reads the header straight away but the data only when it is first used"""

    @property
    def is_loaded(self) -> bool:
        return "data" in self._payload.__dict__  # this is where astropy caches the data

    def load(self) -> None:
        self._payload.data  # astropy will lazy load on access

    @property
    def metadata(self) -> fits.Header:
        return self._payload.header

    def as_array(self) -> np.ndarray:
        if _is_table(self._payload):
            raise TypeError(f"'{self.name}' is a table, not an array")
        return self.payload.data

    def as_table(self) -> Table:
        if not _is_table(self._payload):
            raise TypeError(f"'{self.name}' is an array, not a table")
        # mask_invalid would turn NaN and empty strings into masked values
        # astropy_native makes columns of times come back as astropy Time
        tbl = Table.read(self.payload, mask_invalid=False, astropy_native=True)
        text = _text_columns(tbl)
        text.convert_bytestring_to_unicode()
        tbl.update(text, copy=False)
        tbl.meta.clear()
        tbl.meta.update(_user_metadata(self.metadata))
        return tbl


def _hdu_ensure_name(hdu: _BaseHDU, idx: int) -> str | int:
    return hdu.name if hdu.name != "" else idx


class FITSArtifact(BinaryArtifact, friendly_name="FITS"):

    @classmethod
    def load(
        cls, location: PathType, readonly: bool = True, lazy_load: bool = True, **kwargs
    ) -> FITSArtifact:

        fitsargs = {
            "mode": "readonly" if readonly else "update",
            "lazy_load_hdus": lazy_load,
            "memmap": False,
        }  # astropy cannot memory map unsigned integer images

        hdul = fits.open(location, **fitsargs)
        artifact = cls(hdul, **kwargs)
        artifact.location = location
        return artifact

    @classmethod
    def make_empty(cls) -> FITSArtifact:
        # without a primary HDU, astropy would turn the first array added into one
        hdul = fits.HDUList([fits.PrimaryHDU()])
        return cls(hdul)

    def __init__(self, hdul: fits.HDUList):
        self._hdul = hdul

    def save(
        self,
        location: Optional[PathType] = None,
        allow_overwrite: bool = False,
        **saveopts,
    ) -> None:
        # if no location, try saving it to where we got it from
        if location is None and allow_overwrite == False:
            raise ValueError(
                "Either specify new location for saving file, or allow overwriting!"
            )
        elif location is None:
            fileinfo = self._hdul.fileinfo(0)
            if fileinfo is None or fileinfo["filemode"] != "update":
                raise ValueError(
                    "Can only save back to a file which was loaded with readonly=False!"
                )
            self._hdul.flush()
        else:
            default_saveopts = {"checksum": True}
            default_saveopts |= saveopts
            if allow_overwrite and os.path.exists(location):
                self._overwrite(os.path.realpath(location), **default_saveopts)
            else:
                self._hdul.writeto(location, overwrite=False, **default_saveopts)

    def _overwrite(self, location: str, **saveopts) -> None:
        """replace an existing file, which is only touched once the new one has been completely written"""
        same_file = self.location is not None and location == os.path.realpath(
            self.location
        )
        if same_file:
            # the HDUs may still be being lazily loaded from this file
            for hdu in self._hdul:
                hdu.data
        # this has to be on the same disk for os.replace to work, so cannot be in the default temporary directory
        with tempfile.TemporaryDirectory(dir=os.path.dirname(location)) as tmpdir:
            tmpfile = os.path.join(tmpdir, os.path.basename(location))
            self._hdul.writeto(tmpfile, **saveopts)
            if same_file:
                self._hdul.close()
            os.replace(tmpfile, location)

    @classmethod
    def identify_from_location(cls, location: PathType) -> Optional[bool]:
        if os.fsdecode(location).lower().endswith(tuple(_FITS_EXTENSIONS)):
            return True
        return None  # a FITS file might be called anything

    @classmethod
    def identify(cls, location: PathType) -> bool:
        try:
            with fits.open(location, mode="readonly", lazy_load_hdus=True):
                return True
        except OSError as err:
            if (
                err.errno is not None
            ):  # from the operating system, e.g. there is no such file
                raise
            return False

    @classmethod
    def identify_and_load(
        cls, location: PathType, **loadkwargs
    ) -> Optional[FITSArtifact]:
        try:
            return cls.load(location, **loadkwargs)
        except OSError as err:
            if (
                err.errno is not None
            ):  # from the operating system, e.g. there is no such file
                raise
            return None

    def add_table(
        self,
        tbl: Table,
        name: str,
        mdat: Optional[MDatDct] = None,
        readable: Optional[MDatDct] = None,
        note: Optional[str] = None,
    ) -> None:
        tbl = tbl.copy(copy_data=False)
        for colname in tbl.colnames:
            if isinstance(tbl[colname], Column) and tbl[colname].dtype.kind == "M":
                tbl[colname] = Time(
                    tbl[colname], format="datetime64"
                )  # astropy can store these in FITS, but not datetime64
        for col in tbl.itercols():
            is_integer = (
                isinstance(col, Column) and col.dtype.kind in "iu"
            )  # these do keep their mask
            if np.any(getattr(col, "mask", False)) and not is_integer:
                warnings.warn(
                    f"'{name}': FITS does not keep which values are missing in column '{col.info.name}'",
                    stacklevel=2,
                )
        text = _text_columns(tbl)
        text.convert_unicode_to_bytestring()  # as UTF-8, because FITS text is officially only ASCII
        tbl.update(text, copy=False)
        for col in text.itercols():
            if np.strings.endswith(np.asarray(col), b" ").any():
                warnings.warn(
                    f"'{name}': FITS does not keep the spaces at the end of text in column '{col.name}'",
                    stacklevel=2,
                )
        mdat = {**tbl.meta, **(mdat or {})}
        tbl.meta.clear()
        self._add_hdu(fits.table_to_hdu(tbl), name, mdat, readable, note)

    def add_dense_array(
        self,
        arry: np.ndarray,
        name: str,
        mdat: Optional[MDatDct] = None,
        readable: Optional[MDatDct] = None,
        note: Optional[str] = None,
    ) -> None:
        check_no_units(arry, name)
        if isinstance(arry, np.ma.MaskedArray):
            raise TypeError(f"'{name}' is a masked array, so needs add_masked_array")
        try:
            hdu = fits.ImageHDU(arry)
        except KeyError:
            raise TypeError(
                f"'{name}': FITS cannot hold an array of type {arry.dtype}"
            ) from None
        self._add_hdu(hdu, name, mdat, readable, note)

    def _add_hdu(
        self,
        hdu: _BaseHDU,
        name: str,
        mdat: Optional[MDatDct],
        readable: Optional[MDatDct] = None,
        note: Optional[str] = None,
    ) -> None:
        if name in self:
            raise ValueError(
                f"there is already an item called '{name}' (FITS names ignore case)"
            )
        hdu.name = name
        for key, val in (readable or {}).items():
            try:
                _add_user_metadata(hdu.header, {key: val})
            except ValueError:
                pass
        _add_user_metadata(hdu.header, mdat or {})
        for line in textwrap.wrap(note or _DO_NOT_EDIT, 72):
            hdu.header.add_comment(line)
        self._hdul.append(hdu)

    def get_metadata(
        self, allow_full_load: bool, recursive: bool, flatten: bool
    ) -> MutableMapping[str, Any]:
        """for FITS this only ever reads headers, so never needs a full load. If not recursive, this is the
        primary header itself, so can be modified. Otherwise it is a copy, without the structural keywords
        """
        header = self._hdul[0].header
        if not recursive:
            return header
        mdat = _user_metadata(header)
        for name, item in self:
            item_mdat = _user_metadata(item.metadata)
            if flatten:
                mdat |= {f"{name}/{key}": val for key, val in item_mdat.items()}
            else:
                mdat[name] = item_mdat
        return mdat

    def __contains__(self, name: str) -> bool:
        return name in self._hdul

    def __getitem__(self, idx: str | int) -> FITSHDULazyLoad:
        # FITS HDUL can be indexed by either integer or str, which looks up EXTNAME, so that's good
        hdu = self._hdul[idx]
        return FITSHDULazyLoad(
            _parent_artifact=self, name=_hdu_ensure_name(hdu, idx), _payload=hdu
        )

    def __iter__(self) -> Generator[tuple[str | int, FITSHDULazyLoad]]:
        for idx, hdu in enumerate(self._hdul):
            if (
                "NAXIS" not in hdu.header or hdu.header["NAXIS"] == 0
            ):  # e.g. a primary HDU which only holds metadata, or totally broken HDU with no NAXIS
                continue
            name = _hdu_ensure_name(hdu, idx)
            yield name, FITSHDULazyLoad(_parent_artifact=self, name=name, _payload=hdu)

    def tables(self) -> Generator[tuple[str | int, LazyLoadedDataContainer]]:
        return ((name, item) for name, item in self if _is_table(item._payload))

    def dense_arrays(self) -> Generator[tuple[str | int, LazyLoadedDataContainer]]:
        return ((name, item) for name, item in self if not _is_table(item._payload))
