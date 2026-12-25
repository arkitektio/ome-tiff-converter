"""What one channel's light went through, as far as its OME record says.

OME lists the parts of an instrument, and each channel refers to its own: a light source, the
filters and the dichroic of its light path (or a filter set), a detector. Only a part that a
channel refers to becomes an element, and only a value the record holds becomes a setting. Which
of several sources lit a channel that names none is not said, and neither is it here.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from mikro.api.schema import (
    BeamSplitterInput,
    CameraInput,
    ClaimInput,
    ClaimKind,
    DetectorInput,
    FilterInput,
    FilterNominalInput,
    LampInput,
    LaserInput,
    LightRole,
    ModulatorInput,
    ObjectiveInput,
    ObjectiveNominalInput,
    PartIdentifierInput,
    PartScope,
    PathElementSubkind,
    PinholeInput,
    ScannerInput,
    SourceNominalInput,
    SpectrumInput,
)

from ome_metadata import (
    find_detector,
    find_dichroic,
    find_filter_set,
    find_filters,
    find_objective,
    find_source,
    nm,
    qty,
    to_micrometer,
    um,
)
from recorded import Light, PathBuilder, claim, constant, identifier, slug, text, word

logger = logging.getLogger(__name__)

EXCITATION, EMISSION, ILLUMINATION = (
    LightRole.EXCITATION,
    LightRole.EMISSION,
    LightRole.ILLUMINATION,
)

#: OME's detectors that take a picture at once, and those that see one spot of it.
CAMERAS = {"CCD", "IntensifiedCCD", "EMCCD", "EBCCD", "CMOS", "AnalogVideo"}
POINT_DETECTORS = {"PMT", "APD", "Photodiode"}

#: OME's acquisition modes that move a spot over the sample, and those that take a picture.
SCANNING = {"LaserScanningConfocalMicroscopy", "MultiPhotonMicroscopy", "STED"}
IMAGING = {
    "WideField",
    "SpinningDiskConfocal",
    "SweptFieldConfocal",
    "StructuredIllumination",
    "SingleMoleculeImaging",
    "TotalInternalReflection",
    "TIRF",
    "PALM",
    "STORM",
    "FSM",
    "SPIM",
}
#: The camera confocals: the light crosses the unit both ways.
DISKS = {"SpinningDiskConfocal": "Spinning disk", "SweptFieldConfocal": "Swept-field unit"}


class Reading(Enum):
    """How the picture of a channel came to be."""

    PICTURE = "at once"
    POINTS = "one pixel after the other"
    UNKNOWN = "nobody said"


def known(value: Any) -> str | None:
    """A name out of the record, or None for one that says nothing."""
    said = text(value)
    return None if said is None or said.lower() in ("other", "unknown", "none", "n/a") else said


def reading_of(channel: Any | None, instrument: Any | None) -> Reading:
    """How a channel was read: by its detector's type, else by its acquisition mode."""
    if channel is None:
        return Reading.UNKNOWN
    detector = text(getattr(find_detector(instrument, channel), "type", None))
    mode = text(channel.acquisition_mode)
    if detector in CAMERAS:
        return Reading.PICTURE
    if detector in POINT_DETECTORS or mode in SCANNING:
        return Reading.POINTS
    return Reading.PICTURE if mode in IMAGING else Reading.UNKNOWN


# ---- What the parts are called ----


@dataclass
class Names:
    """An id for every part the channels of one image refer to, the same one for each.

    Two filters or dichroics get an id each. Where a single detector made all channels, those in
    one place get the same: they were changed between the channels, and `recorded.combine` puts
    them in a changer.
    """

    #: Whether one and the same detector made every channel.
    one_detector: bool = False
    found: dict[str, str] = field(default_factory=dict)

    def of(self, part: Any, name: str) -> str:
        """The id of this part: ``name``, with a number where another has that already."""
        if part.id not in self.found:
            taken = set(self.found.values())
            tries = (name if n == 1 else f"{name}-{n}" for n in range(1, len(taken) + 2))
            self.found[part.id] = next(one for one in tries if one not in taken)
        return self.found[part.id]

    def at(self, part: Any, place: str) -> str:
        """The id of what stood at this place of the light path."""
        return place if self.one_detector else self.of(part, place)


def names_of(channels: Sequence[Any | None], instrument: Any | None) -> Names:
    detectors = [find_detector(instrument, c) if c is not None else None for c in channels]
    ids = {None if detector is None else detector.id for detector in detectors}
    return Names(len(ids) == 1 and None not in ids)


def _made(part: Any) -> dict[str, str | None]:
    """Who made a part, and what it is called."""
    model = known(part.model)
    return {
        "label": model,
        "manufacturer": known(part.manufacturer),
        "model": model,
        "serial_number": known(part.serial_number),
    }


def _serial(part: Any) -> tuple[PartIdentifierInput, ...] | None:
    """Which part it is, by its serial number. Every maker counts for itself, so a number
    without one names nothing."""
    maker, serial = known(part.manufacturer), known(part.serial_number)
    if maker is None or not identifier(PartScope.UNIT, serial):
        return None
    return tuple(identifier(PartScope.UNIT, f"{maker} {serial}"))


def stand_of(instrument: Any | None) -> list[PartIdentifierInput]:
    """Which microscope it is: its serial number, and its design."""
    microscope = getattr(instrument, "microscope", None)
    if microscope is None:
        return []
    maker, model = known(microscope.manufacturer), known(microscope.model)
    if maker and model and model.lower().startswith(maker.lower()):
        maker = None
    called = " ".join(name for name in (maker, model) if name)
    serial = known(microscope.serial_number)
    unit = f"{called} {serial}" if called and identifier(PartScope.UNIT, serial) else None
    return [
        *identifier(PartScope.UNIT, unit),
        *identifier(PartScope.PRODUCT, called if model else None),
    ]


# ---- The parts ----


def _other(name: str, value: Any) -> dict[str, dict[str, ClaimInput]]:
    """What the record says of a part on a scale or in a sense that is no setting of it."""
    return {name: ClaimInput(kind=ClaimKind.OTHER, name=name, value=constant(value))}


def _source(path: PathBuilder, channel: Any, instrument: Any | None, names: Names) -> str | None:
    """The laser or lamp the channel names, and how it was set."""
    source = find_source(instrument, channel)
    if source is None:
        return None
    settings = channel.light_source_settings
    sort = type(source).__name__
    line = nm(getattr(source, "wavelength", None), getattr(source, "wavelength_unit", None))
    tuned = nm(settings.wavelength, settings.wavelength_unit)
    rate = qty(
        getattr(source, "repetition_rate", None), getattr(source, "repetition_rate_unit", None), "Hz"
    )

    stated: dict[str, Any] = {}
    power = qty(source.power, source.power_unit, "mW")
    if power is not None:  # what it has, or what it gave: OME does not say which
        stated |= _other("Power", power)
    intensity = None
    if settings.attenuation is not None:
        if 0 <= settings.attenuation <= 1:
            intensity = round(1 - settings.attenuation, 6)  # it is what is taken away
        else:
            stated |= _other("Attenuation", settings.attenuation)

    laser = sort == "Laser"
    kind = text(getattr(source, "type", None))
    if laser:
        wavelength = line or tuned
        name = f"laser-{wavelength.split()[0]}" if wavelength else "laser"
        nominal = {"wavelength": wavelength, "repetition_rate": rate}
    else:
        lamp = {"LightEmittingDiode": "led", "Arc": f"{known(kind) or ''} arc", "Filament": known(kind) or sort}
        sold_as = lamp.get(sort)
        name, nominal = "lamp", {"lamp_type": sold_as and sold_as.strip().lower()}
    sold = {key: value for key, value in nominal.items() if value is not None}
    return path.add(
        (LaserInput if laser else LampInput)(
            id=names.of(source, name),
            identifiers=_serial(source),
            nominal=SourceNominalInput(**sold) if sold else None,
            **_made(source),
        ),
        intensity=intensity,
        wavelength=tuned if line and tuned != line else None,
        stated=stated or None,
    )


def _dimmers(path: PathBuilder, channel: Any) -> list[str]:
    """What dimmed the light, where the channel says so apart from its source."""
    out = []
    if channel.pockel_cell_setting is not None:
        cell = ModulatorInput(
            id="pockels-cell", label="Pockels cell", subkind=PathElementSubkind.EOM
        )
        out.append(path.add(cell, named={"PockelCellSetting": channel.pockel_cell_setting}))
    if channel.nd_filter is not None and 0 <= channel.nd_filter <= 1:
        glass = FilterInput(id="nd-filter", label="Neutral density", behaviour="ome/neutral-density")
        out.append(path.add(glass, transmission=channel.nd_filter))
    return out


def _band(range_: Any | None) -> tuple[str, str] | None:
    """What a filter lets through; None where the record has not both its ends."""
    if range_ is None:
        return None
    ends = [
        (to_micrometer(end, unit), nm(end, unit))
        for end, unit in (
            (range_.cut_in, range_.cut_in_unit),
            (range_.cut_out, range_.cut_out_unit),
        )
    ]
    if any(size is None for size, _ in ends) or not 0 < ends[0][0] < ends[1][0]:
        return None
    return ends[0][1], ends[1][1]


def _filter(path: PathBuilder, one: Any, place: str, names: Names) -> str:
    """A filter, in its wheel where the record names that."""
    kind = known(one.type)
    band = _band(one.transmittance_range)
    set_: dict[str, Any] = {}
    if kind == "Tuneable" and band is not None:  # set to it, and not sold as it
        set_ = {"band_min": band[0], "band_max": band[1]}
        band = None
    passed = getattr(one.transmittance_range, "transmittance", None)
    if kind == "NeutralDensity" and passed is not None and 0 <= passed <= 1:
        set_["transmission"] = passed

    wheel = known(one.filter_wheel)
    turned = f"wheel-{slug(wheel)}" if wheel else None
    if turned in path.set:  # one wheel holds a single filter in the beam
        wheel = None
    name = names.of(one, place) if wheel else names.at(one, place)
    glass = FilterInput(
        id=name,
        behaviour=f"ome/{_kebab(kind)}" if kind else None,
        identifiers=_serial(one),
        nominal=FilterNominalInput(bands=(SpectrumInput(min=band[0], max=band[1]),))
        if band is not None
        else None,
        **_made(one),
    )
    if not wheel:
        path.add(glass, in_beam=None if names.one_detector else True, **set_)
        return name
    path.changer(turned, known(one.model) or text(one.id), glass, label=wheel)
    if set_:
        path.set[name] = {key: constant(value) for key, value in set_.items()}
    return turned


def _kebab(name: str) -> str:
    """OME's "BandPass" as "band-pass", and its "PMT" as "pmt"."""
    return slug(re.sub(r"(?<=[a-z])(?=[A-Z])", "-", name))


@dataclass
class _Glass:
    """The filters of a channel, by where they stood."""

    #: A filter set the record says nothing of but its name.
    cube: str | None = None
    exciting: list[str] = field(default_factory=list)
    dichroic: str | None = None
    emitting: list[str] = field(default_factory=list)


def _glass(path: PathBuilder, channel: Any, instrument: Any | None, names: Names) -> _Glass:
    """The filters and the dichroic of the channel: of its light path, else of its filter set."""
    cube = None
    for holder in (channel.light_path, find_filter_set(instrument, channel)):
        if holder is None:
            continue
        exciting = find_filters(instrument, holder.excitation_filters)
        emitting = find_filters(instrument, holder.emission_filters)
        dichroic = find_dichroic(instrument, holder)
        if exciting or emitting or dichroic is not None:
            break
        cube = holder if holder is not channel.light_path else None
    else:
        if cube is None or known(cube.model) is None:
            return _Glass()
        name = names.at(cube, "filter-set")
        path.add(
            FilterInput(
                id=name, behaviour="ome/filter-set", identifiers=_serial(cube), **_made(cube)
            ),
            in_beam=None if names.one_detector else True,
        )
        return _Glass(cube=name)

    def each(filters: Sequence[Any], place: str) -> list[str]:
        return [
            _filter(path, one, place if n == 1 else f"{place}-{n}", names)
            for n, one in enumerate(filters, start=1)
        ]

    out = _Glass(exciting=each(exciting, "excitation-filter"))
    if dichroic is not None:
        out.dichroic = path.add(
            BeamSplitterInput(
                id=names.at(dichroic, "dichroic"), identifiers=_serial(dichroic), **_made(dichroic)
            ),
            in_beam=None if names.one_detector else True,
        )
    out.emitting = each(emitting, "emission-filter")
    return out


def _objective(path: PathBuilder, image: Any | None, instrument: Any | None) -> str | None:
    objective = find_objective(instrument, image)
    if objective is None:
        return None
    immersion = known(objective.immersion)
    nominal = {
        "magnification": objective.nominal_magnification or None,
        "numerical_aperture": objective.lens_na or None,
        "immersion": immersion and immersion.upper(),
        "working_distance": um(objective.working_distance, objective.working_distance_unit),
    }
    sold = {key: value for key, value in nominal.items() if value is not None}
    return path.add(
        ObjectiveInput(
            id="objective",
            identifiers=_serial(objective),
            nominal=ObjectiveNominalInput(**sold) if sold else None,
            **_made(objective),
        ),
        # On a scale of its own, and not the thickness of a coverslip.
        named={"CorrectionCollar": image.objective_settings.correction_collar},
        **claim(ClaimKind.MAGNIFICATION, objective.calibrated_magnification or None),
    )


def _detector(path: PathBuilder, channel: Any, instrument: Any | None, names: Names) -> str | None:
    """The detector the channel names, and how it was set: by the channel, else for good."""
    detector = find_detector(instrument, channel)
    if detector is None:
        return None
    settings = channel.detector_settings

    def set_to(name: str) -> Any:
        own = getattr(settings, name)
        return getattr(detector, name) if own is None else own

    kind = known(detector.type)
    camera = kind in CAMERAS
    voltage = settings if settings.voltage is not None else detector
    binning = re.match(r"(\d+)x\1$", text(settings.binning) or "")
    scanned = text(channel.acquisition_mode) in SCANNING
    return path.add(
        (CameraInput if camera else DetectorInput)(
            id=names.of(detector, "camera" if camera else "detector"),
            behaviour=f"ome/{_kebab(kind)}" if kind else None,
            identifiers=_serial(detector),
            **_made(detector),
        ),
        gain=set_to("gain"),
        offset=set_to("offset"),
        voltage=qty(voltage.voltage, voltage.voltage_unit, "V"),
        binning=int(binning[1]) if binning else None,
        named={
            "AmplificationGain": detector.amplification_gain,
            "ReadOutRate": qty(settings.read_out_rate, settings.read_out_rate_unit, "MHz"),
            # The scanner's, where there is one.
            "Zoom": None if scanned else settings.zoom,
        },
    )


def _kept(image: Any | None) -> dict[str, Any]:
    """What the stage kept around the sample, and what its position was called."""
    around = getattr(image, "imaging_environment", None)
    label = getattr(image, "stage_label", None)
    named = {"StageLabel": word(text(label.name)) if label is not None else None}
    if around is None:
        return {"named": named}

    def share(value: float | None) -> float | None:
        return value if value is not None and 0 <= value <= 1 else None

    return {
        "temperature": qty(around.temperature, around.temperature_unit, "degC"),
        "humidity": share(around.humidity),
        "co2": share(around.co2_percent),
        "named": named
        | {"AirPressure": qty(around.air_pressure, around.air_pressure_unit, "mbar")},
    }


# ---- The path ----


def light_of(
    channel: Any | None, image: Any | None, instrument: Any | None, names: Names
) -> Light:
    """Source → filters → dichroic → objective → sample, and back to the detector.

    Light that the record calls transmitted came to the sample from its other side. Of a channel
    that neither says how it was lit nor speaks of fluorescence, the edges have no role, and the
    light is not said to have come through the objective.
    """
    path = PathBuilder()
    sample = path.sample(**_kept(image))
    objective = _objective(path, image, instrument)
    settings = getattr(image, "objective_settings", None)
    medium = known(getattr(settings, "medium", None))
    medium = medium and medium.lower()
    if channel is None:
        path.way([sample, objective], medium=medium)
        return path.light(identifiers=stand_of(instrument))

    mode, lit = text(channel.acquisition_mode), text(channel.illumination_type)
    transmitted = lit == "Transmitted"
    contrast = known(channel.contrast_method)
    fluorescent = not transmitted and (
        lit in ("Epifluorescence", "NonLinear")
        or contrast == "Fluorescence"
        or contrast is None
        and (
            known(channel.fluor) is not None
            or mode in SCANNING
            or None not in (channel.excitation_wavelength, channel.emission_wavelength)
        )
    )
    # A light sheet, and light that OME calls oblique, comes from the side. A spot that is
    # scanned went through the objective either way, and what is transmitted of it does not
    # come back.
    through = fluorescent and mode != "SPIM" and lit != "Oblique"
    beyond = transmitted and mode in SCANNING
    there, back = (
        (ILLUMINATION, ILLUMINATION)
        if transmitted
        else (EXCITATION, EMISSION)
        if fluorescent
        else (None, None)
    )

    source = _source(path, channel, instrument, names)
    dimmers = _dimmers(path, channel)
    glass = _glass(path, channel, instrument, names)
    scanner = disk = pinhole = None
    size = um(channel.pinhole_size, channel.pinhole_size_unit) if channel.pinhole_size else None
    if mode in SCANNING:
        zoom = getattr(channel.detector_settings, "zoom", None)
        zoom = zoom if zoom and find_detector(instrument, channel) is not None else None
        scanner = path.add(ScannerInput(id="scanner"), zoom=zoom)
    if mode in DISKS:
        disk = path.add(
            PinholeInput(id="disk", label=DISKS[mode], behaviour=f"ome/{_kebab(mode)}"),
            diameter=size,
        )
    elif size:
        pinhole = path.add(PinholeInput(id="pinhole"), diameter=size)
    detector = _detector(path, channel, instrument, names)

    # A pinhole that stands still sees a scanned spot only behind the scanner.
    descanned = pinhole is not None or mode == "LaserScanningConfocalMicroscopy"
    # From the source to the sample.
    splitting = [glass.dichroic, scanner] if descanned else [scanner, glass.dichroic]
    before = [source, *dimmers, *glass.exciting]
    if through or beyond:
        before += [glass.cube, *splitting, disk, objective]
    if any(part not in (None, scanner, objective) for part in before):
        path.way([*before, sample], there, medium=medium)
    if beyond:
        path.way([sample, *glass.emitting, detector], back, medium=medium)
        return path.light(detector, stand_of(instrument))
    path.way(
        [
            sample,
            objective,
            glass.cube,
            disk,
            *([scanner, glass.dichroic] if descanned else [glass.dichroic]),
            pinhole,
            *glass.emitting,
            detector,
        ],
        back,
        medium=medium,
    )
    return path.light(detector, stand_of(instrument))
