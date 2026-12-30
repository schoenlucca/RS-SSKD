"""scripts/flight_gsd.py: altura do XMP do DJI e GSD."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from flight_gsd import gsd_cm, main, relative_altitude  # noqa: E402


def test_altura_do_xmp(tmp_path):
    a = tmp_path / "DJI_0001_D.JPG"
    a.write_bytes(b"\xff\xd8 ... <rdf drone-dji:RelativeAltitude=\"+80.02\" ...> \xff\xd9")
    b = tmp_path / "DJI_0002_D.JPG"
    b.write_bytes(b"... <drone-dji:RelativeAltitude>79.5</drone-dji:RelativeAltitude> ...")
    c = tmp_path / "DJI_0003_D.JPG"
    c.write_bytes(b"sem xmp")
    assert relative_altitude(a) == pytest.approx(80.02)
    assert relative_altitude(b) == pytest.approx(79.5)
    assert relative_altitude(c) is None
    main([str(tmp_path)])                       # 2 de 3 fotos com altura


def test_gsd():
    # Mavic 3M RGB a 100 m: ~2,67 cm/px na foto de 5280 px
    assert gsd_cm(100, 17.3, 12.29, 5280) == pytest.approx(2.666, abs=0.01)
