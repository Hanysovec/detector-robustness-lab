import zipfile
from pathlib import Path

import pytest

from detector_robustness_lab.datasets.download import Asset, ensure_asset
from detector_robustness_lab.datasets.errors import DatasetError
from detector_robustness_lab.datasets.hashing import content_sha256, file_sha256


@pytest.fixture
def asset(tmp_path: Path) -> Asset:
    source = tmp_path / "source" / "val2017"
    source.mkdir(parents=True)
    (source / "1.jpg").write_bytes(b"one")
    (source / "2.jpg").write_bytes(b"two")
    archive = tmp_path / "val2017.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.write(source / "1.jpg", "val2017/1.jpg")
        output.write(source / "2.jpg", "val2017/2.jpg")
        output.writestr("other/3.jpg", b"three")
    return Asset(
        url=archive.as_uri(),
        archive_sha256=file_sha256(archive),
        path=Path("val2017"),
        content_sha256=content_sha256(source),
    )


def test_downloads_only_the_requested_member(asset: Asset, tmp_path: Path) -> None:
    data_dir = tmp_path / "data"

    assert ensure_asset(asset, data_dir)

    assert [p.name for p in data_dir.iterdir()] == ["val2017"]
    assert (data_dir / "val2017" / "2.jpg").read_bytes() == b"two"


def test_valid_data_is_not_downloaded_again(asset: Asset, tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ensure_asset(asset, data_dir)
    (data_dir / "val2017" / ".DS_Store").touch()
    (tmp_path / "val2017.zip").unlink()

    assert not ensure_asset(asset, data_dir)


def test_modified_data_is_reported_and_kept(asset: Asset, tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ensure_asset(asset, data_dir)
    (data_dir / "val2017" / "1.jpg").write_bytes(b"changed")

    with pytest.raises(DatasetError, match="does not match"):
        ensure_asset(asset, data_dir)

    assert (data_dir / "val2017" / "1.jpg").read_bytes() == b"changed"


def test_corrupted_archive_leaves_nothing_behind(asset: Asset, tmp_path: Path) -> None:
    (tmp_path / "val2017.zip").write_bytes(b"broken")
    data_dir = tmp_path / "data"

    with pytest.raises(DatasetError, match="does not match"):
        ensure_asset(asset, data_dir)

    assert list(data_dir.iterdir()) == []
