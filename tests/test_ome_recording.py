"""What an OME record says of how its image was recorded, and that nothing is said that it does
not hold. The same file in `ome-converter` and `ome-tiff-converter`."""

import datetime

import pytest
from mikro.api.schema import LightRole
from ome_types.model import (
    OME,
    Arc,
    Channel,
    Detector,
    DetectorSettings,
    Dichroic,
    Filter,
    FilterRef,
    FilterSet,
    FilterSetRef,
    Image,
    ImagingEnvironment,
    Instrument,
    InstrumentRef,
    Laser,
    LightEmittingDiode,
    LightPath,
    LightSourceSettings,
    Microscope,
    Objective,
    ObjectiveSettings,
    Pixels,
    Plane,
    StageLabel,
    TransmittanceRange,
)

from ome_metadata import find_instrument
from ome_recording import LARGEST_SENSOR, recorded

DAY = datetime.datetime(2024, 5, 1, 9, 0, tzinfo=datetime.UTC)
DIMS = ("t", "c", "z", "y", "x")


# ---- Reading a recording ----


def said(value):
    """A quantity, or the value of a setting or a time."""
    if value is None:
        return None
    kind = getattr(value, "kind", None)
    if kind == "LIST":
        return [None if number is None else round(number, 3) for number in value.numbers]
    if kind == "LINEAR":
        return f"{value.axis}: {said(value.start)} + {said(value.step)}"
    if kind == "CONSTANT":
        given = (value.quantity, value.number, value.text, value.flag)
        return next(said(one) for one in given if one is not None)
    return value.to_pint_string() if hasattr(value, "to_pint_string") else value


def outline(block, depth=0):
    """A recording, a line per block."""
    what = ""
    if block.kind == "LOOP":
        what = (
            ",".join(cut.axis for cut in block.over)
            if block.over
            else f"{block.name} x{block.times}"
        )
        what += " unordered" if block.ordered is False else ""
    elif block.kind == "HOLD":
        what = " ".join(setting.part for setting in block.settings)
    elif block.kind == "READ":
        made = [cut.start for cut in block.into or ()]
        what = f"{block.part} {','.join(block.gives or ())} -> {made}"
    order = f" {block.how.value}" if getattr(block, "how", None) else ""
    order += f" {block.combined.value}" if getattr(block, "combined", None) else ""
    lines = [f"{'  ' * depth}{block.kind}{what and f' {what}'}{order}"]
    for inner in getattr(block, "do", None) or ():
        lines += outline(inner, depth + 1)
    return lines


def find(block, kind):
    if block.kind == kind:
        yield block
    for inner in getattr(block, "do", None) or ():
        yield from find(inner, kind)


def held(how, part):
    """Every setting of a part, wherever it was held."""
    blocks = [*find(how.recording, "HOLD"), *find(how.recording, "READ")]
    return [one for block in blocks for one in block.settings or () if one.part == part]


def named(setting):
    return {one.name: said(one.value) for one in setting.named or ()}


def parts(how):
    return {element.id: element for element in how.recorded_with.elements}


def ways(how):
    """What each edge is there for."""
    return {
        f"{edge.source} > {edge.target}": [role.value for role in edge.roles or ()]
        for edge in how.recorded_with.edges
    }


# ---- An OME record ----


def band(low, high, **more):
    return TransmittanceRange(cut_in=low, cut_out=high, **more)


#: What a channel is recorded with here, whatever of it a channel names.
INSTRUMENT = Instrument(
    id="Instrument:0",
    microscope=Microscope(manufacturer="Zeiss", model="Axio Observer", serial_number="38510"),
    lasers=[
        Laser(id="LightSource:0", wavelength=488, manufacturer="Coherent", model="Sapphire", power=20),
        Laser(id="LightSource:1", wavelength=561),
    ],
    light_emitting_diodes=[LightEmittingDiode(id="LightSource:2", model="Colibri")],
    arcs=[Arc(id="LightSource:3", type="Hg")],
    detectors=[
        Detector(id="Detector:0", type="EMCCD", model="iXon", amplification_gain=300),
        Detector(id="Detector:1", type="PMT", gain=1.5),
        Detector(id="Detector:2", type="PMT", model="Other"),
    ],
    objectives=[
        Objective(
            id="Objective:0",
            model="Plan-Apochromat",
            nominal_magnification=63,
            calibrated_magnification=62.8,
            lens_na=1.4,
            immersion="Oil",
            working_distance=190,
        )
    ],
    filters=[
        Filter(id="Filter:0", type="BandPass", model="470/40", transmittance_range=band(450, 490)),
        Filter(id="Filter:1", type="BandPass", model="525/50", transmittance_range=band(500, 550)),
        Filter(id="Filter:2", type="LongPass", model="LP590", transmittance_range=TransmittanceRange(cut_in=590)),
        Filter(id="Filter:3", type="Tuneable", transmittance_range=band(500, 540)),
        Filter(id="Filter:4", model="600/40", filter_wheel="Emission wheel", transmittance_range=band(580, 620)),
        Filter(id="Filter:5", model="700/75", filter_wheel="Emission wheel", transmittance_range=band(663, 737)),
    ],
    dichroics=[Dichroic(id="Dichroic:0", model="FT495"), Dichroic(id="Dichroic:1", model="FT570")],
    filter_sets=[
        FilterSet(
            id="FilterSet:0",
            model="Set 38",
            excitation_filters=[FilterRef(id="Filter:0")],
            dichroic_ref={"id": "Dichroic:0"},
            emission_filters=[FilterRef(id="Filter:1")],
        ),
        FilterSet(id="FilterSet:1", model="Set 43"),
    ],
)


def channel(n, source=None, detector=None, attenuation=None, **more):
    return Channel(
        id=f"Channel:0:{n}",
        light_source_settings=None
        if source is None
        else LightSourceSettings(id=f"LightSource:{source}", attenuation=attenuation),
        detector_settings=DetectorSettings(id=f"Detector:{detector}")
        if isinstance(detector, int)
        else detector,
        **more,
    )


def glass(*emission, dichroic=None):
    return LightPath(
        dichroic_ref=None if dichroic is None else {"id": f"Dichroic:{dichroic}"},
        emission_filters=[FilterRef(id=f"Filter:{n}") for n in emission],
    )


def of(channels, planes=(), sizes=None, record=None, **more):
    """How an image of these channels was recorded; ``planes``: (t, c, z, what it says)."""
    sizes = {"c": len(channels), "y": 8, "x": 8} | (sizes or {})
    image = Image(
        id="Image:0",
        instrument_ref=InstrumentRef(id="Instrument:0"),
        pixels=Pixels(
            id="Pixels:0",
            dimension_order="XYCZT",
            type="uint16",
            channels=channels,
            planes=[Plane(the_t=t, the_c=c, the_z=z, **says) for t, c, z, says in planes],
            metadata_only=True,
            **{f"size_{axis}": sizes.get(axis, 1) for axis in "tczyx"},
            **more.pop("pixels", {}),
        ),
        **(record or {}),
    )
    ome = OME(instruments=[INSTRUMENT], images=[image])
    dims = tuple(axis for axis in DIMS if axis in sizes)
    return recorded(dims, sizes, image, find_instrument(ome, image), channels, **more)


def at(seconds, **more):
    return {"delta_t": seconds, **more}


CAMERA = {"acquisition_mode": "WideField", "contrast_method": "Fluorescence"}
CONFOCAL = {"acquisition_mode": "LaserScanningConfocalMicroscopy"}


# ---- What it was recorded with ----


def test_the_light_goes_from_the_source_to_the_sample_and_back():
    how = of(
        [channel(0, 0, 0, 0.75, filter_set_ref=FilterSetRef(id="FilterSet:0"), **CAMERA)],
        record={"objective_settings": ObjectiveSettings(id="Objective:0", medium="Oil", correction_collar=0.17)},
    )
    assert ways(how) == {
        "laser-488 > excitation-filter": ["EXCITATION"],
        "excitation-filter > dichroic": ["EXCITATION"],
        "dichroic > objective": ["EXCITATION"],
        "objective > sample": ["EXCITATION"],
        "sample > objective": ["EMISSION"],
        "objective > dichroic": ["EMISSION"],
        "dichroic > emission-filter": ["EMISSION"],
        "emission-filter > camera": ["EMISSION"],
    }
    found = parts(how)
    assert said(found["laser-488"].nominal.wavelength) == "488 nm"
    objective = found["objective"].nominal
    assert (objective.magnification, objective.numerical_aperture, objective.immersion) == (63, 1.4, "OIL")
    [passed] = found["emission-filter"].nominal.bands
    assert (said(passed.min), said(passed.max)) == ("500 nm", "550 nm")
    assert [edge.medium for edge in how.recorded_with.edges if edge.focused] == ["oil", "oil"]
    assert [(one.scope.value, one.value) for one in how.recorded_with.identifiers] == [
        ("UNIT", "Zeiss Axio Observer 38510"),
        ("PRODUCT", "Zeiss Axio Observer"),
    ]
    # What was taken away of its light, and not what was left.
    [laser] = held(how, "laser-488")
    assert said(laser.intensity) == 0.25
    # On a scale of the ring's own: no thickness of a coverslip.
    [lens] = held(how, "objective")
    assert (lens.correction_collar, named(lens)) == (None, {"CorrectionCollar": 0.17})


def test_what_is_no_setting_is_what_the_machine_says():
    """A measured magnification is not what is engraved, and OME does not say whether a power
    is what a laser has or what it gave."""
    how = of(
        [channel(0, 0, 0, **CAMERA)], record={"objective_settings": ObjectiveSettings(id="Objective:0")}
    )
    claims = {(one.part, one.name or one.kind.value): said(one.value) for one in how.recording.stated}
    assert claims == {("objective", "MAGNIFICATION"): 62.8, ("laser-488", "Power"): "20 mW"}


def test_a_channel_that_names_no_source_was_lit_by_nobody_knows_which():
    how = of([channel(0, None, 0, excitation_wavelength=488, emission_wavelength=520, **CAMERA)])
    assert set(parts(how)) == {"stage", "sample", "camera"}
    assert {one.name: said(one.value) for one in how.stated} == {
        "Emission wavelength": [520],
        "Excitation wavelength": [488],
    }


def test_an_excitation_its_laser_shows_is_not_claimed():
    how = of([channel(0, 0, 0, excitation_wavelength=488, **CAMERA), channel(1, 2, 0, excitation_wavelength=555, **CAMERA)])
    [claim] = how.stated
    assert (claim.name, said(claim.value)) == ("Excitation wavelength", [None, 555])


@pytest.mark.parametrize(
    ("source", "kind", "name", "lamp"),
    [(2, "LAMP", "lamp", "led"), (3, "LAMP", "lamp", "hg arc"), (1, "LASER", "laser-561", None)],
)
def test_a_source_is_what_the_record_calls_it(source, kind, name, lamp):
    found = parts(of([channel(0, source, 0, **CAMERA)]))[name]
    assert (found.kind, found.nominal.lamp_type) == (kind, lamp)


def test_transmitted_light_did_not_come_through_the_objective():
    how = of(
        [channel(0, 2, 0, illumination_type="Transmitted", contrast_method="Phase")],
        record={"objective_settings": ObjectiveSettings(id="Objective:0")},
    )
    assert ways(how) == {
        "lamp > sample": ["ILLUMINATION"],
        "sample > objective": ["ILLUMINATION"],
        "objective > camera": ["ILLUMINATION"],
    }


def test_light_nobody_describes_has_no_role():
    how = of([channel(0, 2, 0)], record={"objective_settings": ObjectiveSettings(id="Objective:0")})
    assert ways(how) == {"lamp > sample": [], "sample > objective": [], "objective > camera": []}


def test_a_confocal_sees_its_spot_behind_the_scanner():
    settings = DetectorSettings(id="Detector:1", zoom=2.5, voltage=650, offset=3)
    how = of([channel(0, 0, settings, pinhole_size=50, light_path=glass(3, dichroic=0), **CONFOCAL)])
    assert list(ways(how)) == [
        "laser-488 > dichroic",
        "dichroic > scanner",
        "scanner > sample",
        "sample > scanner",
        "scanner > dichroic",
        "dichroic > pinhole",
        "pinhole > emission-filter",
        "emission-filter > detector",
    ]
    assert how.recorded_with.edges[0].roles == (LightRole.EXCITATION,)
    [scanner], [pinhole], [glass_], [detector] = (
        held(how, part) for part in ("scanner", "pinhole", "emission-filter", "detector")
    )
    assert (said(scanner.zoom), said(pinhole.diameter)) == (2.5, "50 µm")
    # A band that was tuned to is a setting, and not what the filter was sold as.
    assert (said(glass_.band_min), said(glass_.band_max)) == ("500 nm", "540 nm")
    assert parts(how)["emission-filter"].nominal is None
    # The gain is the detector's own, where the channel does not say another.
    assert (said(detector.gain), said(detector.offset), said(detector.voltage)) == (1.5, 3, "650 V")


def test_filters_one_camera_was_given_in_turn_stand_in_a_changer():
    how = of(
        [
            channel(0, 0, 0, light_path=glass(1, dichroic=0), **CAMERA),
            channel(1, 1, 0, light_path=glass(2, dichroic=1), **CAMERA),
        ]
    )
    changer = parts(how)["dichroic"]
    assert (changer.kind, [slot.name for slot in changer.slots]) == ("CHANGER", ["FT495", "FT570"])
    assert [said(one.slot) for one in held(how, "dichroic")] == ["FT495", "FT570"]
    # A long pass has one end, and is not given another.
    assert parts(how)["emission-filter-lp590"].nominal is None


def test_filters_of_several_detectors_are_not_said_to_have_been_changed():
    how = of(
        [
            channel(0, 0, 1, light_path=glass(1, dichroic=0), **CONFOCAL),
            channel(1, 1, 2, light_path=glass(2, dichroic=0), **CONFOCAL),
        ]
    )
    found = parts(how)
    assert not [one for one in found.values() if one.kind == "CHANGER"]
    assert {"dichroic", "emission-filter", "emission-filter-2", "detector", "detector-2"} <= set(found)
    assert found["detector-2"].label is None  # "Other" is no name
    assert [said(one.in_beam) for one in held(how, "emission-filter-2")] == [True]


def test_a_filter_wheel_the_record_names_is_a_changer():
    how = of([channel(n, None, 1 + n, light_path=glass(4 + n), **CONFOCAL) for n in range(2)])
    wheel = parts(how)["wheel-emission-wheel"]
    assert (wheel.label, [slot.name for slot in wheel.slots]) == ("Emission wheel", ["600/40", "700/75"])


def test_a_filter_set_of_a_name_alone_is_one_part():
    how = of([channel(0, 2, 0, filter_set_ref=FilterSetRef(id="FilterSet:1"), **CAMERA)])
    assert parts(how)["filter-set"].label == "Set 43"
    assert list(ways(how)) == ["lamp > filter-set", "filter-set > sample", "sample > filter-set", "filter-set > camera"]


# ---- What was kept, and where the stage was ----


def test_what_was_kept_around_the_sample_is_the_stages():
    around = ImagingEnvironment(temperature=37, humidity=0.9, co2_percent=0.05, air_pressure=1013)
    how = of(
        [channel(0, 0, 0, **CAMERA)],
        record={"imaging_environment": around, "stage_label": StageLabel(name="B4", x=1.5, x_unit="mm")},
    )
    [stage] = held(how, "stage")
    assert (said(stage.temperature), said(stage.humidity), said(stage.co2)) == ("37 °C", 0.9, 0.05)
    assert named(stage) == {"StageLabel": "B4", "AirPressure": "1013 mbar"}
    assert said(stage.x) == "1500 µm"


def test_a_position_in_a_reference_frame_is_nowhere():
    planes = [(0, 0, 0, {"position_x": 5, "position_y": 7, "position_y_unit": "µm"})]
    [stage] = held(of([channel(0, 0, 0, **CAMERA)], planes), "stage")
    assert (stage.x, said(stage.y)) == (None, "7 µm")


# ---- What was done ----


def stack(*starts, channels=(0,), **says):
    """The planes of a z-stack per channel, from when each of them began."""
    return [
        (0, c, z, at(start, position_z=0.5 * z, position_z_unit="µm", **says))
        for c, per_z in zip(channels, starts, strict=True)
        for z, start in enumerate(per_z)
    ]


def two(**more):
    return [channel(0, 0, 0, **CAMERA, **more), channel(1, 1, 0, **CAMERA, **more)]


def test_a_channel_taken_after_the_whole_stack_of_the_other():
    planes = stack([0, 1, 2], [10, 11, 12], channels=(0, 1), exposure_time=50, exposure_time_unit="ms")
    how = of(two(), planes, {"z": 3}, {"acquisition_date": DAY})
    assert outline(how.recording) == [
        "HOLD stage IN_TURN",
        "  HOLD laser-488",
        "    LOOP z",
        "      READ camera y,x -> [0]",
        "  HOLD laser-561",
        "    LOOP z",
        "      READ camera y,x -> [1]",
    ]
    first, second = how.recording.do
    assert (said(first.at), said(second.at)) == ("0 s", "10 s")
    assert said(second.do[0].starts) == [0, 1, 2]
    assert said(how.recording.settings[0].z) == "z: 0 µm + 0.5 µm"
    assert {said(read.duration) for read in find(how.recording, "READ")} == {"0.05 s"}
    assert (how.started_at, how.stated) == (DAY, None)


def test_a_channel_taken_after_the_other_in_every_plane():
    how = of(two(), stack([0, 2, 4], [1, 3, 5], channels=(0, 1)), {"z": 3})
    [planes] = how.recording.do
    assert outline(planes)[:2] == ["LOOP z IN_TURN", "  HOLD laser-488"]
    assert said(planes.starts) == [0, 2, 4]
    assert [said(step.at) for step in planes.do] == ["0 s", "1 s"]


def test_without_times_nobody_said_what_came_first():
    how = of(two(), sizes={"t": 4, "z": 3}, pixels={"time_increment": 30})
    assert outline(how.recording) == [
        "LOOP t",
        "  LOOP z unordered UNKNOWN",
        "    HOLD laser-488",
        "      READ camera y,x -> [0]",
        "    HOLD laser-561",
        "      READ camera y,x -> [1]",
    ]
    assert said(how.recording.every) == "30 s"
    assert how.started_at is None


def test_planes_that_share_the_time_of_their_timepoint_are_not_told_apart():
    planes = [(t, 0, z, at(10.0 * t)) for t in range(2) for z in range(3)]
    how = of([channel(0, 0, 0, **CAMERA)], planes, {"t": 2, "z": 3})
    [times] = how.recording.do
    assert (outline(times)[:2], said(times.starts)) == (["LOOP t", "  LOOP z unordered"], [0, 10])


def test_a_stack_that_was_turned_over_says_that_it_ran_the_other_way():
    planes = stack([0, 1, 2])
    how = of([channel(0, 0, 0, **CAMERA)], planes, {"z": 3}, turned=True)
    [loop] = find(how.recording, "LOOP")
    assert (loop.ordered, said(loop.starts)) == (False, [2, 1, 0])
    assert said(held(how, "stage")[0].z) == "z: 1 µm + -0.5 µm"


def test_a_time_series_starts_with_its_first_plane():
    how = of([channel(0, 0, 0, **CAMERA)], [(t, 0, 0, at(5 + t)) for t in range(3)], {"t": 3}, {"acquisition_date": DAY})
    assert how.started_at == DAY + datetime.timedelta(seconds=5)


def test_a_date_without_a_zone_is_not_said():
    how = of([channel(0, 0, 0, **CAMERA)], record={"acquisition_date": DAY.replace(tzinfo=None)})
    assert how.started_at is None


def test_a_scan_reads_a_pixel_after_the_other():
    """How long its picture took is not how long a read did."""
    planes = [(0, 0, 0, {"exposure_time": 0.9})]
    how = of([channel(0, 0, 1, **CONFOCAL)], planes)
    assert outline(how.recording)[-2:] == ["  LOOP y,x", "    READ detector  -> [0]"]
    assert [read.duration for read in find(how.recording, "READ")] == [None]
    [claim] = how.stated
    assert (claim.name, said(claim.value)) == ("Exposure time", [0.9])


def test_frames_that_were_averaged_say_so():
    settings = DetectorSettings(id="Detector:0", integration=4, binning="2x2")
    how = of([channel(0, 0, settings, **CAMERA)])
    assert "LOOP frame average x4 MEAN" in [line.strip() for line in outline(how.recording)]
    assert said(held(how, "camera")[0].binning) == 2


def test_nobody_said_how_a_picture_was_read():
    how = of([channel(0, 0)], [(0, 0, 0, {"exposure_time": 0.1})])
    [read] = find(how.recording, "READ")
    assert (read.part, read.gives, said(read.duration)) == (None, None, "0.1 s")


@pytest.mark.parametrize("more", [{"stitched": True}, {"sizes": {"x": LARGEST_SENSOR + 1}}])
def test_no_read_made_a_stitched_picture_at_once(more):
    [read] = find(of([channel(0, 0, 0, **CAMERA)], **more).recording, "READ")
    assert read.gives is None


def test_a_colour_camera_reads_its_samples_together():
    how = of([channel(0, 0, 0, emission_wavelength=520, samples_per_pixel=3, **CAMERA)], sizes={"c": 3}, packed=True)
    [read] = find(how.recording, "READ")
    assert (read.gives, read.into) == (("c", "y", "x"), None)
    assert [said(one.value) for one in how.stated] == ["520 nm"]


def test_axes_alone_do_not_say_that_anything_was_recorded():
    """A segmentation is kept in an OME-TIFF too."""
    how = of([Channel(id="Channel:0:0"), Channel(id="Channel:0:1")], sizes={"t": 2, "z": 3})
    assert how.recording is None and how.recorded_with is None


def test_an_axis_of_a_modulo_annotation_numbers_no_planes():
    how = recorded(("H", "c", "y", "x"), {"H": 8, "c": 2, "y": 8, "x": 8}, None, None, [None, None])
    assert how.recording is None
