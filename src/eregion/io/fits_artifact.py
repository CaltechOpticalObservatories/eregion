from __future__ import annotations
from typing import Optional, Any, Generator, Iterable, MutableMapping
from .binary_artifact import BinaryArtifact, LazyLoadedDataContainer, MDatDct, PathType
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.io.fits.hdu.base import _BaseHDU
import os
import pathlib
import tempfile

#astropy.fits.connect.is_fits exists, but seems very Janky IMO. Internally it just checks these extensions
#if you pass it a location on disk
_FITS_EXTENSIONS = [".fits", ".fits.gz", ".fit", ".fit.gz", ".fts", ".fts.gz"]

class FITSHDULazyLoad(LazyLoadedDataContainer[_BaseHDU]):
    pass



def _hdu_ensure_name(hdu: _BaseHDU, idx: int) -> str:
    return hdu.name if hdu.name != "" else idx


class FITSArtifact(BinaryArtifact, friendly_name="FITS"):

    @classmethod
    def load(cls, location: PathType, readonly: bool=True, lazy_load: bool=True, **kwargs) -> FITSArtifact:

        fitsargs = { "mode" : "readonly" if readonly else "update",
                     "lazy_load_hdus" : lazy_load,
                     "memmap" : False} #astropy cannot memory map unsigned integer images

        hdul = fits.open(location, **fitsargs)
        artifact = cls(hdul, **kwargs)
        artifact.location = location
        return artifact

    @classmethod
    def make_empty(cls) -> FITSArtifact:
        #without a primary HDU, astropy would turn the first array added into one
        hdul = fits.HDUList([fits.PrimaryHDU()])
        return cls(hdul)

    def __init__(self, hdul: fits.HDUList):
        self._hdul = hdul

    def save(self, location: Optional[PathType] = None, allow_overwrite: bool=False, **saveopts) -> None:
        #if no location, try saving it to where we got it from
        if location is None and allow_overwrite == False:
            raise ValueError("Either specify new location for saving file, or allow overwriting!")
        elif location is None:
            fileinfo = self._hdul.fileinfo(0)
            if fileinfo is None or fileinfo["filemode"] != "update":
                raise ValueError("Can only save back to a file which was loaded with readonly=False!")
            self._hdul.flush()
        else:
            default_saveopts = {"checksum" : True}
            default_saveopts |= saveopts
            if allow_overwrite and os.path.exists(location):
                self._overwrite(os.path.realpath(location), **default_saveopts)
            else:
                self._hdul.writeto(location, overwrite=False, **default_saveopts)

    def _overwrite(self, location: str, **saveopts) -> None:
        """replace an existing file, which is only touched once the new one has been completely written"""
        same_file = self.location is not None and location == os.path.realpath(self.location)
        if same_file:
            #the HDUs may still be being lazily loaded from this file
            for hdu in self._hdul:
                hdu.data
        #this has to be on the same disk for os.replace to work, so cannot be in the default temporary directory
        with tempfile.TemporaryDirectory(dir=os.path.dirname(location)) as tmpdir:
            tmpfile = os.path.join(tmpdir, os.path.basename(location))
            self._hdul.writeto(tmpfile, **saveopts)
            if same_file:
                self._hdul.close()
            os.replace(tmpfile, location)

    def identify_from_location(cls, location: PathType) -> bool:
        pth = pathlib.Path(location)
        extn = pth.suffix
        if extn == "":
            return False
        elif extn  in _FITS_EXTENSIONS:
            return True
        return False

    def identify(cls, location: PathType) -> bool:
        try:
            temphdul = fits.open(location, mode="readonly", lazy_load_hdus=True)
            return True
        except OSError as err:
            return False

    def identify_and_load(cls, location: PathType, **loadkwargs) -> Optional[FITSArtifact]:
        try:
            defaultkwargs = {"lazy_load_hdus" : True}
            defaultkwargs |= loadkwargs
            temphdul = fits.open(location, **defaultkwargs)
            return temphdul
        except OSError as err:
            return None

    def add_table(self, tbl: Table, name: str, mdat: Optional[MDatDct] = None) -> None:
        raise NotImplementedError

    def add_dense_array(self, arry: np.ndarray, name: str, mdat: Optional[MDatDct] = None) -> None:
        raise NotImplementedError

    def get_metadata(self, allow_full_load: bool, recursive: bool, flatten: bool) -> MutableMapping[str, Any]:
        raise NotImplementedError

    def __contains__(self, name: str) -> bool:
        return name in self._hdul

    def __getitem__(self, idx: str | int) -> FITSHDULazyLoad:
        #FITS HDUL can be indexed by either integer or str, which looks up EXTNAME, so that's good
        hdu = self._hdul[idx]
        return FITSHDULazyLoad(_parent_artifact=self, name=_hdu_ensure_name(hdu, idx), _payload=hdu)

    def __iter__(self) -> Generator[FITSHDULazyLoad]:
        for idx, hdu in enumerate(self._hdul):
            yield FITSHDULazyLoad(_parent_artifact=self, name=_hdu_ensure_name(hdu, idx), payload=hdu)


    
