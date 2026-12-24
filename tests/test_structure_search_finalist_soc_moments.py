"""The finalist SOC static's start moments must collapse to about zero (method considerations v8).

SOC statics start from pymatgen's default moments (0.6 uB for Au); a
non-magnetic finalist must end with them gone. The check records the final
total (OSZICAR) and largest site moment (OUTCAR) and flags anything left for
review. The text below is the format of the Au V5 finalist static (POWER job
24176016_3, vasp_ncl 6.4.1), which ended at zero.
"""

from __future__ import annotations

import pytest

from backend.structure_search import finalists

OSZICAR = """\
       N       E                     dE             d eps       ncg     rms          rms(c)
DAV:  12    -0.701114369688E+01    0.80213E-06   -0.56721E-05254508   0.455E-02    0.298E-03
DAV:  13    -0.701114321791E+01    0.47897E-06   -0.16587E-06133902   0.745E-03
   1 F= -.70111432E+01 E0= -.70111432E+01  d E =0.000000E+00  mag=    {mx}     {my}     {mz}
"""


def _outcar(site_values):
    blocks = []
    for axis, values in zip("xyz", site_values):
        rows = "\n".join(f"    {i + 1}        0.000  -0.000   0.000   {v:.3f}" for i, v in enumerate(values))
        blocks.append(f" magnetization ({axis})\n \n# of ion       s       p       d       tot\n"
                      f"------------------------------------------\n{rows}\n"
                      "--------------------------------------------------\ntot          0.000  -0.000   0.000   0.000\n")
    return "\n".join(blocks)


def test_the_v5_finalist_static_collapsed():
    record = finalists.soc_moment_check(OSZICAR.format(mx="-0.0000", my="0.0000", mz="0.0000"),
                                        _outcar([[0, 0], [0, 0], [0, 0]]), natoms=2)
    assert record["status"] == "collapsed"
    assert record["final_total_moment_mub"] == [0.0, 0.0, 0.0]
    assert record["max_site_moment_mub"] == 0.0
    assert record["tolerances"]["status"] == "provisional"


@pytest.mark.parametrize("total, sites", [
    (("0.0000", "0.0000", "0.1000"), [[0, 0], [0, 0], [0.05, 0.05]]),   # 0.05 uB/atom total
    (("0.0000", "0.0000", "0.0000"), [[0.3, -0.3], [0, 0], [0, 0]]),     # antiparallel site moments
])
def test_a_remaining_moment_is_flagged_for_review(total, sites):
    mx, my, mz = total
    record = finalists.soc_moment_check(OSZICAR.format(mx=mx, my=my, mz=mz), _outcar(sites), natoms=2)
    assert record["status"] == "moment_remains_review"


def test_without_a_final_moment_nothing_is_assessed():
    assert finalists.soc_moment_check("DAV: 1 -1.0\n", None, natoms=2)["status"] == "not_assessed"


def test_the_check_reads_a_finished_run(tmp_path):
    (tmp_path / "OSZICAR").write_text(OSZICAR.format(mx="0.0000", my="0.0000", mz="0.0010"))
    record = finalists.soc_moment_check_from_run(str(tmp_path), natoms=2)
    assert record["status"] == "collapsed" and record["max_site_moment_mub"] is None
    assert record["start_moments"]["status"] == "not_recorded"


@pytest.mark.parametrize("incar, outcar_echo, expected", [
    ("MAGMOM = 0.0 0.0 0.6 0.0 0.0 0.6\n", None, ("INCAR", [0.0, 0.0, 0.6, 0.0, 0.0, 0.6])),   # Au rerun 24415707
    ("MAGMOM = 6*0.0\n", None, ("INCAR", [0.0] * 6)),                                          # Au V5 24176016_3
    (None, "   MAGMOM = 0.0 0.0 0.6 0.0 0.0 0.6\n", ("OUTCAR", [0.0, 0.0, 0.6, 0.0, 0.0, 0.6])),
])
def test_the_start_moments_are_read_from_the_run(tmp_path, incar, outcar_echo, expected):
    (tmp_path / "OSZICAR").write_text(OSZICAR.format(mx="0.0000", my="0.0000", mz="-0.0002"))
    if incar is not None:
        (tmp_path / "INCAR").write_text(incar)
    (tmp_path / "OUTCAR").write_text((outcar_echo or "") + _outcar([[0, 0], [0, 0], [0, 0]]))
    record = finalists.soc_moment_check_from_run(str(tmp_path), natoms=2)
    assert (record["start_moments"]["source"], record["start_moments"]["magmom"]) == expected


def test_the_final_evaluation_record_names_the_check():
    record = finalists.final_evaluation_record()["soc_start_moments"]
    assert record["check"] == finalists.SOC_MOMENT_CHECK_ID
    assert "pymatgen" in record["rule"]
