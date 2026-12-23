from pathlib import Path
from typing import Any, Self

import pytest
from gufe.tokenization import GufeKey, GufeTokenizable

from fluvial.core.io import (
    DataRef,
    FSDataRefIO,
    resolve_tokenizable_writer,
)


class FakeTokenizable(GufeTokenizable):  # type: ignore

    def __init__(self, value: int):
        self.value = value

    def _to_dict(self) -> dict[Any, Any]:
        return {"value": self.value}

    @classmethod
    def _from_dict(cls, dct: dict[Any, Any]) -> Self:
        return cls(**dct)

    @classmethod
    def _defaults(cls) -> dict[Any, Any]:
        return {}


class TestFSDataRefIO:
    def test_put_get_roundtrip(self, tmp_path: Path) -> None:
        ref = FSDataRefIO(tmp_path / "payload.json").put(FakeTokenizable(10))
        result = ref.get_data()
        assert isinstance(result, FakeTokenizable)
        assert result.value == 10

    def test_get_data_raises_on_missing_file(self, tmp_path: Path) -> None:
        ref = DataRef[FakeTokenizable](
            tmp_path.joinpath("missing.json").as_uri(),
            GufeKey("FakeKey123"),
            FakeTokenizable,
        )
        with pytest.raises(ValueError, match="Object not found"):
            ref.get_data()

    def test_raise_non_file_scheme(self) -> None:
        with pytest.raises(ValueError, match="file"):
            FSDataRefIO("redis://0/key")

    def test_put_raises_on_failure_and_leaves_no_partial_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        def err(self: GufeTokenizable, *args: Any, **kwargs: Any) -> None:
            raise OSError("os error")

        monkeypatch.setattr(FakeTokenizable, "to_json", err)

        with pytest.raises(OSError, match="os error"):
            FSDataRefIO(tmp_path / "payload.json").put(FakeTokenizable(10))

        assert list(tmp_path.iterdir()) == []


class TestWriterRegistry:
    def test_file_scheme_resolves_to_fs_backend(self) -> None:
        assert isinstance(resolve_tokenizable_writer("file:///tmp/payload.json"), FSDataRefIO)

    def test_bare_path_defaults_to_file_scheme(self) -> None:
        assert isinstance(resolve_tokenizable_writer("payload.json"), FSDataRefIO)

    def test_unknown_scheme_raises(self) -> None:
        with pytest.raises(ValueError, match="fakescheme"):
            resolve_tokenizable_writer("fakescheme://0/key")
