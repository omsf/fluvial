from __future__ import annotations

import contextlib
import importlib
import os
import tempfile
from collections.abc import Callable
from enum import StrEnum, auto
from pathlib import Path
from typing import Any, Protocol, Self
from urllib.parse import urlparse

from gufe.tokenization import GufeKey, GufeTokenizable


class DataRefSupportedSchemes(StrEnum):
    file = auto()


class TokenizableWriter(Protocol):
    """Interface for storage backends that write ``GufeTokenizable`` payloads.

    Implementations are registered per URI scheme with
    ``register_tokenizable_writer`` and looked up with
    ``resolve_tokenizable_writer``. ``put`` raises on failure.
    """

    def put[T: GufeTokenizable](self, tokenizable: T) -> DataRef[T]: ...


class TokenizableReader(Protocol):
    """Interface for storage backends that fetch ``GufeTokenizable`` payloads.

    Implementations are registered per URI scheme with
    ``register_tokenizable_reader`` and looked up with
    ``resolve_tokenizable_reader``. ``fetch`` raises on failures.
    """

    def fetch(self) -> GufeTokenizable: ...


_WRITERS: dict[str, Callable[[str], TokenizableWriter]] = {}
_READERS: dict[str, Callable[[str], TokenizableReader]] = {}


def register_tokenizable_writer(scheme: str, factory: Callable[[str], TokenizableWriter]) -> None:
    """Register ``factory`` as the writer responsible for URIs with ``scheme``."""
    _WRITERS[scheme] = factory


def register_tokenizable_reader(scheme: str, factory: Callable[[str], TokenizableReader]) -> None:
    """Register ``factory`` as the reader responsible for URIs with ``scheme``."""
    _READERS[scheme] = factory


def resolve_tokenizable_writer(location: str) -> TokenizableWriter:
    """Return the writer responsible for ``location``.

    Raises
    ------
    ValueError
        If no writer is registered for the location's scheme.
    """
    scheme = urlparse(location).scheme or "file"
    if (factory := _WRITERS.get(scheme)) is None:
        raise ValueError(f"No TokenizableWriter registered for scheme {scheme}")
    return factory(location)


def resolve_tokenizable_reader(location: str) -> TokenizableReader:
    """Return the reader responsible for location.

    Raises
    ------
    ValueError
        If no reader is registered for the location's scheme.

    """
    scheme = urlparse(location).scheme or "file"
    if (factory := _READERS.get(scheme)) is None:
        raise ValueError(f"No TokenizableReader registered for scheme {scheme}")
    return factory(location)


def get_gufe_data[T: GufeTokenizable](data_ref: DataRef[T]) -> T:
    """From a ``DataRef``, get the data it points to.

    Parameters
    ----------
    data_ref
        The ``DataRef`` holding the object location and key.

    Returns
    -------
    An instance of the ``GufeTokenizable`` the ``DataRef``
    references.

    Raises
    ------
    ValueError
        If the object could not be found at the given location.
    TypeError
        If the fetched object is not an instance of the expected type.
    """

    obj = resolve_tokenizable_reader(data_ref.location).fetch()
    if not isinstance(obj, data_ref.object_type):
        raise TypeError("Found unexpected type")
    return obj


class RedisDataRefIO:
    """Redis-backed :class:`TokenizableWriter` and :class:`TokenizableReader`.

    Parameters
    ----------
    location
        A ``redis://`` URI.
    """

    def __init__(self, location: str):
        import redis

        self._parsed = urlparse(location)
        self._client = redis.Redis(host=self._parsed.netloc)
        self._target = self._parsed.path.split("/")[-1]

    def put[T: GufeTokenizable](self, tokenizable: T) -> DataRef[T]:
        self._client.set(self._target, tokenizable.to_json().encode())
        return DataRef(self._parsed.geturl(), tokenizable.key, tokenizable.__class__)

    def fetch(self) -> GufeTokenizable:
        if (result := self._client.get(self._target)) is None:
            raise ValueError("Object not found in database")

        return GufeTokenizable.from_json(content=result)


class FSDataRefIO:
    """Filesystem-backed :class:`TokenizableWriter` and :class:`TokenizableReader`: payloads are JSON files.

    Parameters
    ----------
    location
        A ``file://`` URI or a filesystem path. Paths are resolved against
        the working directory and converted to a ``file://`` URI.
    """

    def __init__(self, location: str | Path):
        if isinstance(location, str):
            parsed = urlparse(location)
            if parsed.scheme:
                if parsed.scheme != "file":
                    raise ValueError(f"FSDataRefIO supports only file:// URIs, got {parsed.scheme}")
                _location = location
            else:
                _location = Path(location).resolve().as_uri()
        else:
            _location = Path(location).resolve().as_uri()

        self._parsed = urlparse(_location)

    def put[T: GufeTokenizable](self, tokenizable: T) -> DataRef[T]:
        """Atomically write ``tokenizable`` and return its ``DataRef``."""
        path = Path(self._parsed.path)
        path.parent.mkdir(parents=True, exist_ok=True)

        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as fh:
                tokenizable.to_json(fh)
            os.replace(tmp, path)
        except BaseException:
            # clean up tmp, then raise
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            raise

        return DataRef(self._parsed.geturl(), tokenizable.key, tokenizable.__class__)

    def fetch(self) -> GufeTokenizable:
        data_path = Path(self._parsed.path)
        if not data_path.exists():
            raise ValueError("Object not found in filesystem")
        return GufeTokenizable.from_json(data_path)


register_tokenizable_writer("file", FSDataRefIO)
register_tokenizable_reader("file", FSDataRefIO)

register_tokenizable_writer("redis", RedisDataRefIO)
register_tokenizable_reader("redis", RedisDataRefIO)


class DataRef[T: GufeTokenizable](GufeTokenizable):  # type: ignore
    location: str
    object_key: GufeKey
    object_type: type[T]

    def __init__(self, location: str, object_key: GufeKey, object_type: type[T]):
        self.location = location
        self.object_key = object_key
        self.object_type = object_type

        self._validate_uri()

    def _validate_uri(self) -> None:
        result = urlparse(self.location)

        if result.scheme == "":
            raise ValueError("DataRef URI does not provide a scheme")

    def get_data(self) -> T:
        return get_gufe_data(self)

    def _to_dict(self) -> dict[Any, Any]:
        dct = {
            "location": self.location,
            "object_key": self.object_key,
            "object_type": [self.object_type.__module__, self.object_type.__name__],
        }
        return dct

    @classmethod
    def _defaults(cls) -> dict[Any, Any]:
        return {}

    @classmethod
    def _from_dict(cls, dct: dict[Any, Any]) -> Self:

        match dct.get("object_type"):
            case [module_name, class_name]:
                module = importlib.import_module(module_name)
                dct.update({"object_type": getattr(module, class_name)})
            case _:
                raise TypeError
        return cls(**dct)
