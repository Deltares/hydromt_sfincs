"""Tests for the u/v conveyance table (hydromt_sfincs.workflows.subgrid.subgrid_q_table)."""

import numpy as np
import pytest

from hydromt_sfincs.workflows.subgrid import subgrid_q_table

NLEV = 11
HUTHRESH = 0.01


def _sliver_box():
    """20 x 20 pixel u/v box with a deep channel that lies almost entirely in side A
    (the first half of the flattened pixels), as happens where a sinuous channel
    crosses a face near a grid corner."""
    z = np.full((20, 20), 0.5)
    z[:10, 2:8] = -4.0  # channel in side A
    z[10:, 0:1] = -4.0  # one-pixel-wide sliver in side B
    return z.ravel(), np.full(400, 0.02)


def _whole_box_reference(elev, rgh, zz):
    havg = np.array([np.mean(np.maximum(z - elev, 0.0)) for z in zz])
    qall = np.array([np.mean(np.maximum(z - elev, 0.0) ** (5 / 3) / rgh) for z in zz])
    return havg, qall


def test_weight_option_mean_is_whole_box_average():
    elev, rgh = _sliver_box()
    zmin, zmax, havg, nrep, pwet, ffit, navg, zz = subgrid_q_table(
        elev, rgh, NLEV, HUTHRESH, -99999.0, -99999.0, "mean"
    )
    havg_ref, qall_ref = _whole_box_reference(elev, rgh, zz)
    np.testing.assert_allclose(havg, havg_ref, rtol=1e-12)
    np.testing.assert_allclose(havg ** (5 / 3) / nrep, qall_ref, rtol=1e-12)
    np.testing.assert_allclose(
        pwet, [(z > elev).sum() / elev.size for z in zz], rtol=1e-12
    )


def test_weight_option_mean_ignores_side_split():
    """'mean' depends only on the pixel set: shuffling pixels across sides A and B
    must not change the table (except zmin, which is set by the side minima)."""
    elev, rgh = _sliver_box()
    ref = subgrid_q_table(elev, rgh, NLEV, HUTHRESH, -99999.0, -99999.0, "mean")
    perm = np.random.default_rng(0).permutation(elev.size)
    shuffled = subgrid_q_table(
        elev[perm], rgh[perm], NLEV, HUTHRESH, -99999.0, -99999.0, "mean"
    )
    # the shuffle leaves both sides with channel pixels, so zmin stays -4 + huthresh
    for a, b in zip(ref, shuffled):
        np.testing.assert_allclose(a, b, rtol=1e-12)


def test_min_throttles_sliver_face_and_mean_does_not():
    elev, rgh = _sliver_box()
    out = {
        w: subgrid_q_table(elev, rgh, NLEV, HUTHRESH, -99999.0, -99999.0, w)
        for w in ("min", "min-mean", "mean")
    }
    # unit conveyance at the level just below the floodplain (index NLEV - 2)
    k = {w: o[2][-2] ** (5 / 3) / o[3][-2] for w, o in out.items()}
    assert k["min"] < k["min-mean"] < k["mean"]
    # 'min' is the side-B (sliver) conveyance
    zz = out["min"][7]
    hb = np.maximum(zz[-2] - elev[200:], 0.0)
    np.testing.assert_allclose(k["min"], np.mean(hb ** (5 / 3) / rgh[200:]), rtol=1e-12)


@pytest.mark.parametrize("weight_option", ["min", "min-mean", "mean"])
def test_tables_are_finite(weight_option):
    elev, rgh = _sliver_box()
    out = subgrid_q_table(elev, rgh, NLEV, HUTHRESH, -99999.0, -99999.0, weight_option)
    for a in out:
        assert np.all(np.isfinite(a))


def _step_box():
    """20 x 20 pixel u/v box at a step: side A (first half) is a deep channel, side B
    a bank, as at a wetting front or a levee crest."""
    z = np.full((20, 20), 0.5)
    z[:10, :] = -4.0  # side A
    z[10:, :] = np.linspace(0.5, 1.5, 20)  # side B, rising bank
    return z.ravel(), np.full(400, 0.02)


@pytest.mark.parametrize("weight_option", ["min", "mean"])
def test_conveyance_depth_capped_at_head_over_face_bed(weight_option):
    """The face bed is the lowest pixel of the shallower side (0.5 m here). With
    "mean" the conveyance depth is capped at the head over it ("min" never exceeds
    it), so in the bottom level it is huthresh, not the mean depth of the whole box."""
    elev, rgh = _step_box()
    zmin, zmax, havg, nrep, pwet, ffit, navg, zz = subgrid_q_table(
        elev, rgh, NLEV, HUTHRESH, -99999.0, -99999.0, weight_option
    )
    face_bed = 0.5
    assert zmin == pytest.approx(face_bed + HUTHRESH)
    assert np.all(havg <= zz - face_bed + 1e-12)
    assert havg[0] <= HUTHRESH + 1e-12
    for a in (havg, nrep, pwet):
        assert np.all(np.isfinite(a))


def test_mean_without_cap_would_jump_at_bottom_level():
    """Without the cap, 'mean' gives the whole-box mean depth (over 2 m) in the bottom
    level of the step box; with it the depth starts at huthresh and where the cap
    applies the representative roughness is the mean Manning's n."""
    elev, rgh = _step_box()
    zmin, zmax, havg, nrep, pwet, ffit, navg, zz = subgrid_q_table(
        elev, rgh, NLEV, HUTHRESH, -99999.0, -99999.0, "mean"
    )
    uncapped = np.mean(np.maximum(zz[0] - elev, 0.0))
    assert uncapped > 2.0
    np.testing.assert_allclose(havg[0], HUTHRESH, rtol=1e-9)
    np.testing.assert_allclose(nrep[0], 0.02, rtol=1e-9)
    # the table still increases with the water level
    assert np.all(np.diff(havg) > 0.0)


def test_cap_holds_above_zmax():
    """Above zmax SFINCS uses the depth havg_top + (zs - zmax) and a roughness that
    goes from nrep_top to navg, steered by ffit. Where the cap applies in the top
    level it also applies above it: the depth is the head over the face bed and the
    roughness stays that of the capped top level (navg = nrep_top, ffit = 0)."""
    elev, rgh = _step_box()
    zmin, zmax, havg, nrep, pwet, ffit, navg, zz = subgrid_q_table(
        elev, rgh, NLEV, HUTHRESH, -99999.0, -99999.0, "mean"
    )
    face_bed = 0.5
    np.testing.assert_allclose(havg[-1], zmax - face_bed, rtol=1e-9)
    assert ffit == 0.0
    np.testing.assert_allclose(navg, nrep[-1], rtol=1e-12)
    # so at any level above zmax the depth is the head over the face bed
    for zs in (zmax + 0.5, zmax + 5.0):
        np.testing.assert_allclose(havg[-1] + zs - zmax, zs - face_bed, rtol=1e-9)


def test_fit_above_zmax_unchanged_where_cap_does_not_apply():
    """In the sliver box both sides have channel pixels, so the cap never applies and
    the fit above zmax is the whole-box one of 'mean'."""
    elev, rgh = _sliver_box()
    zmin, zmax, havg, nrep, pwet, ffit, navg, zz = subgrid_q_table(
        elev, rgh, NLEV, HUTHRESH, -99999.0, -99999.0, "mean"
    )
    np.testing.assert_allclose(navg, 0.02, rtol=1e-12)
    assert nrep[-1] < navg
    assert ffit > 0.0


def test_fit_above_zmax_with_flux_cap_at_zfit():
    """Deep, rough side next to a smooth bank with one low pixel (the face bed): the
    cap on the depth applies in the top level, the cap on the flux only at zfit. The
    fitted roughness is then navg itself; ffit must stay finite and positive, so that
    the roughness above zmax goes smoothly from nrep_top to navg."""
    z = np.full((20, 20), 0.5)
    z[:10, :] = -0.55
    z[10, 0] = 0.0
    rgh = np.full((20, 20), 0.01)
    rgh[:10, :] = 0.10
    zmin, zmax, havg, nrep, pwet, ffit, navg, zz = subgrid_q_table(
        z.ravel(), rgh.ravel(), NLEV, HUTHRESH, -99999.0, -99999.0, "mean"
    )
    assert nrep[-1] > navg
    assert 0.0 < ffit < 100.0


def test_unknown_weight_option_raises():
    elev, rgh = _sliver_box()
    with pytest.raises(ValueError):
        subgrid_q_table(elev, rgh, NLEV, HUTHRESH, -99999.0, -99999.0, "all")
