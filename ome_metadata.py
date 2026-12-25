"""Reading the OME document a file carries.

The same file in `ome-converter` and `ome-tiff-converter`. Everything here walks the
`ome_types` object graph. Two conventions worth stating once, because both are load-bearing:

* **A missing unit means micrometers.** That is OME's schema default for every physical
  size, so `to_micrometer` returns the value unchanged rather than refusing it.
* **An unreadable unit returns ``None``, not the number.** That is what makes an
  uncalibrated file distinguishable from a genuinely-micrometer one, and that
  distinction is the entire input to the registration decision in `voxel_scale`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from mikro.inputs.render import rgba

# OME's length vocabulary, in micrometers per unit. Deliberately partial: `pixel` and
# `reference frame` are not lengths, and the exotic members (parsec, light year) have no
# business in a microscope file. Anything absent resolves to None — "not a length I can
# read" — which is what the registration decision keys off.
UM_PER_LENGTH_UNIT: dict[str, float] = {
    "m": 1e6,
    "dm": 1e5,
    "cm": 1e4,
    "mm": 1e3,
    "µm": 1.0,
    "um": 1.0,
    "nm": 1e-3,
    "pm": 1e-6,
    "fm": 1e-9,
    "Å": 1e-4,
    "in": 25400.0,
    "meter": 1e6,
    "centimeter": 1e4,
    "millimeter": 1e3,
    "micrometer": 1.0,
    "micron": 1.0,
    "nanometer": 1e-3,
    "picometer": 1e-6,
    "angstrom": 1e-4,
    "inch": 25400.0,
}


# The quantity scalars are pint-backed, and pint does not read OME's degree symbols or
# its spaced mmHg. Everything else in OME's vocabulary is an SI-prefixed symbol pint
# already knows, so this map is the whole of the translation.
PINT_UNIT_FIXES = {"°C": "degC", "°F": "degF", "°R": "degR", "mm Hg": "mmHg"}


# What a channel is drawn in when the file does not say. Fluorescence emission maps to
# roughly the colour the eye would have seen down the eyepiece, which is the one guess
# about a channel that a microscopist can check at a glance.
COLOR_BY_EMISSION = (
    (400, (150, 0, 255)),
    (450, (75, 0, 255)),
    (490, (0, 130, 255)),
    (520, (0, 255, 200)),
    (560, (0, 255, 0)),
    (590, (255, 255, 0)),
    (625, (255, 150, 0)),
    (700, (255, 0, 0)),
)


FAR_RED = (255, 70, 70)


def unit_symbol(unit: Any) -> str | None:
    """The bare symbol of an OME unit, whether it arrives as an enum or a string."""
    if unit is None:
        return None
    return str(getattr(unit, "value", unit))


def to_micrometer(value: Any, unit: Any) -> float | None:
    """An OME length in micrometers, or None when it is not a length.

    Returning None rather than the number unchanged for an unrecognised unit is what
    makes an uncalibrated file distinguishable from a genuinely-micrometer one. That
    distinction is the whole input to the registration decision in :func:`voxel_scale`.
    """
    if value is None:
        return None
    symbol = unit_symbol(unit)
    if symbol is None:
        # OME's schema default for every physical size is micrometers, and a file that
        # states a size while omitting the unit means that default.
        return float(value)
    factor = UM_PER_LENGTH_UNIT.get(symbol)
    if factor is None:
        return None
    return float(value) * factor


def um(value: Any, unit: Any) -> str | None:
    """An OME length as a Length scalar string, always in micrometers.

    Converting rather than passing the unit through keeps pint out of the picture for
    lengths entirely — OME can spell a length in units pint does not know, and one such
    value would otherwise fail the whole upload.
    """
    micrometers = to_micrometer(value, unit)
    if micrometers is None:
        return None
    return f"{micrometers:g} um"


def nm(value: Any, unit: Any) -> str | None:
    """An OME wavelength as a Length scalar string, in nanometers.

    The same conversion as :func:`um` with a different presentation unit, because a
    wavelength is universally spoken in nanometers: ``"488 nm"`` is a laser line,
    ``"0.488 µm"`` is the same fact written so as to be unrecognisable.
    """
    micrometer_value = to_micrometer(value, unit)
    if micrometer_value is None:
        return None
    return f"{micrometer_value * 1000:g} nm"


def qty(value: Any, unit: Any, default_symbol: str | None = None) -> str | None:
    """A non-length OME quantity as a scalar string.

    OME's power, time, frequency, voltage and pressure vocabularies are SI-prefixed
    symbols pint already reads, so these pass through with only the degree-symbol fixes
    applied.
    """
    if value is None:
        return None
    symbol = unit_symbol(unit) or default_symbol
    if symbol is None:
        return None
    return f"{value:g} {PINT_UNIT_FIXES.get(symbol, symbol)}"


def ome_rgba(channel: Any) -> tuple[int, int, int, int] | None:
    """OME's own colour for a channel, as RGBA, or None if it said nothing useful.

    OME writes RGB as 0-255 but alpha as a 0-1 fraction, so the alpha is rescaled rather
    than passed through — an opaque channel arrives as 1 and would otherwise become very
    nearly transparent.
    """
    color = getattr(channel, "color", None)
    if color is None:
        return None
    try:
        components = color.as_rgb_tuple(alpha=True)
    except Exception:
        return None

    rgb = tuple(int(c) for c in components[:3])
    # White is OME's schema default, so it is what a file says when it was never asked.
    # Treating it as a choice would paint every channel in every such file white.
    if rgb == (255, 255, 255):
        return None

    alpha = components[3] if len(components) > 3 else 1.0
    return rgba(rgb, round(float(alpha) * 255))


def find_instrument(ome: Any | None, image: Any | None) -> Any | None:
    """The instrument this image points at, or None."""
    if ome is None or image is None:
        return None
    ref = getattr(image, "instrument_ref", None)
    if ref is None:
        return None
    found = [i for i in ome.instruments if i.id == ref.id]
    return found[0] if len(found) == 1 else None


def find_objective(instrument: Any | None, image: Any | None) -> Any | None:
    settings_ref = getattr(image, "objective_settings", None) if image else None
    if instrument is None or settings_ref is None:
        return None
    found = [o for o in instrument.objectives if o.id == settings_ref.id]
    return found[0] if found else None


def find_detector(instrument: Any | None, channel: Any) -> Any | None:
    settings_ref = getattr(channel, "detector_settings", None)
    if instrument is None or settings_ref is None:
        return None
    found = [d for d in instrument.detectors if d.id == settings_ref.id]
    return found[0] if found else None


def light_sources(instrument: Any | None) -> list[Any]:
    """Every emitter the instrument declares, in a stable order."""
    if instrument is None:
        return []
    return [
        *instrument.lasers,
        *instrument.arcs,
        *instrument.filaments,
        *instrument.light_emitting_diodes,
        *instrument.generic_excitation_sources,
    ]


def find_source(instrument: Any | None, channel: Any) -> Any | None:
    """The emitter that lit *this* channel: the one its ``LightSourceSettings`` name. Of a
    channel that names none, the file does not say which of the instrument's it was."""
    settings_ref = getattr(channel, "light_source_settings", None)
    if settings_ref is None:
        return None
    found = [s for s in light_sources(instrument) if s.id == settings_ref.id]
    return found[0] if found else None


def find_filters(instrument: Any | None, refs: Sequence[Any]) -> list[Any]:
    if instrument is None:
        return []
    by_id = {f.id: f for f in instrument.filters}
    return [by_id[r.id] for r in refs if r.id in by_id]


def find_dichroic(instrument: Any | None, holder: Any | None) -> Any | None:
    """The dichroic of a light path or of a filter set."""
    if instrument is None or holder is None or holder.dichroic_ref is None:
        return None
    found = [d for d in instrument.dichroics if d.id == holder.dichroic_ref.id]
    return found[0] if found else None


def find_filter_set(instrument: Any | None, channel: Any) -> Any | None:
    ref = getattr(channel, "filter_set_ref", None)
    if instrument is None or ref is None:
        return None
    found = [s for s in instrument.filter_sets if s.id == ref.id]
    return found[0] if found else None
