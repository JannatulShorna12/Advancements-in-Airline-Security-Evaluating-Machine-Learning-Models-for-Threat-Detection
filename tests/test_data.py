"""Unit tests for the COMPASS-XP labels and the data checksum, on tiny synthetic files.

Paper
    Fuad Mahmud, Badruddowza, Md Shohail Uddin Sarker, Abdullah Al Mamun,
    Md Khorshed Alam, Md Tarek Hasan, Mashaeikh Zaman Md. Eftakhar Choudhury and
    Jannatul Ferdous Shorna, "Advancements in Airline Security: Evaluating Machine
    Learning Models for Threat Detection", The American Journal of Engineering and
    Technology (ISSN 2689-0984), vol. 6, no. 10, pp. 86-99, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue10-10
Paper sections
    Data Collection (pp. 88-89): the paper's data is replaced by COMPASS-XP;
    these tests cover how its labels are read and how its files are checked.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airsec import data
from airsec.config import CHANNELS

META = "\tbasename\tclass\tinstance\tpose\tscan_tray\tdangerous\n" \
       "0\t0001\tknife\t1\t1\tA\tTrue\n1\t0000\tmug\t1\t1\tA\tFalse\n2\t0002\ttray\t1\t1\tA\t\n"


def tiny(tmp_path: Path) -> Path:
    (tmp_path / "meta.txt").write_text(META)
    for channel in CHANNELS:
        (tmp_path / channel).mkdir()
        for name in ("0000", "0001"):
            (tmp_path / channel / f"{name}.png").write_bytes(f"{channel}{name}".encode())
    return tmp_path


def test_load_meta_drops_unlabelled_scans_and_sorts(tmp_path):
    meta = data.load_meta(tiny(tmp_path) / "meta.txt")
    assert meta.basename.tolist() == ["0000", "0001"] and meta.y.tolist() == [0, 1]
    assert meta.object_id.tolist() == ["mug#1", "knife#1"]


def test_checksum_accepts_the_same_files_and_rejects_a_changed_image(tmp_path):
    root = tiny(tmp_path)
    expected = data.sha256_of(root, ["0000", "0001"])
    data.check_sha256(*data.sha256_of(root, ["0000", "0001"]), expected=expected)
    (root / "Low" / "0001.png").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="differ"):
        data.check_sha256(*data.sha256_of(root, ["0000", "0001"]), expected=expected)
