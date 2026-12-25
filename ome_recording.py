"""How an image was recorded: its channels' light paths as one, and what the microscope did.

OME has no word for the order of a run, only times of planes. They say whether one channel was
taken after the other, for each plane or for whole stacks, and where they do not, the order is
UNKNOWN. The blocks, from the outside in:

    a picture at once    the slow axes > channels > one read of the picture
    a scanned spot       the slow axes > channels > lines > pixels > one read

What every channel had alike is held around it all, with where the stage was; what one had of
its own is held around that one.
"""

from __future__ import annotations

import datetime
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from mikro.api.schema import (
    ClaimInput,
    ClaimKind,
    ListValueInput,
    ReadInput,
    RecordedWithInput,
    SliceInput,
)

from light_path import Reading, light_of, names_of, reading_of
from ome_metadata import nm, to_micrometer, unit_symbol
from recorded import (
    IN_TURN,
    MAX_LISTED,
    MEAN,
    UNKNOWN,
    Block,
    Do,
    Set,
    Value,
    along,
    around,
    combine,
    constant,
    kinds_of,
    linear,
    listed,
    merged,
    over,
    repeated,
    seconds,
    settings,
    share,
    steady,
    timed,
)

logger = logging.getLogger(__name__)

#: No sensor has more rows or columns than this: a larger picture was put together from
#: several, and no read made it at once.
LARGEST_SENSOR = 16_384

#: A recording holds no more blocks than this; the server refuses a longer one.
MAX_BLOCKS = 500


@dataclass(frozen=True)
class Recorded:
    """What `create_array_dataset` takes of how a dataset came to be."""

    recorded_with: RecordedWithInput | None = None
    recording: Block | None = None
    started_at: datetime.datetime | None = None
    stated: tuple[ClaimInput, ...] | None = None


@dataclass(frozen=True)
class Planes:
    """The planes of an image, over the slow axes the dataset has of T and Z."""

    image: Any | None
    axes: tuple[str, ...]
    sizes: Mapping[str, int]
    #: The stack was turned over: its last plane is the record's first.
    turned: bool = False
    #: Whether the record numbers the planes by these axes. Not where one of its own was split
    #: into two.
    numbered: bool = True

    def of(self, channel: int) -> list[Any]:
        planes = getattr(getattr(self.image, "pixels", None), "planes", None) or ()
        return [plane for plane in planes if int(plane.the_c or 0) == channel]

    def over(self, channel: int, read: Any) -> np.ndarray | None:
        """What ``read`` says of each plane of a channel; what the record leaves out is NaN."""
        if not self.numbered:
            return None
        out = np.full([self.sizes[axis] for axis in self.axes], np.nan)
        for plane in self.of(channel):
            at = {"t": int(plane.the_t or 0), "z": int(plane.the_z or 0)}
            index = tuple(at[axis] for axis in self.axes)
            value = read(plane)
            if value is None or any(i >= n for i, n in zip(index, out.shape, strict=True)):
                continue
            if np.isnan(out[index]):
                out[index] = value
        if self.turned and "z" in self.axes:
            out = np.flip(out, self.axes.index("z"))
        return out


# ---- When ----

#: OME's units of time, in seconds. A time in any other unit is not read as one.
_SECONDS = {
    "d": 86400.0,
    "h": 3600.0,
    "min": 60.0,
    "s": 1.0,
    "ds": 1e-1,
    "cs": 1e-2,
    "ms": 1e-3,
    "µs": 1e-6,
    "us": 1e-6,
    "ns": 1e-9,
    "ps": 1e-12,
}


def time_of(value: Any, unit: Any) -> float | None:
    """An OME time in seconds, which is also what it is in when it has no unit."""
    factor = _SECONDS.get(unit_symbol(unit) or "s")
    return None if value is None or factor is None else float(value) * factor


@dataclass(frozen=True)
class Times:
    """When each plane of each channel began."""

    started_at: datetime.datetime | None = None
    #: Seconds from the first, over the slow axes and then the channels. None: not all known.
    starts: np.ndarray | None = None
    #: The seconds from one timepoint to the next, where that is all the record says.
    every: float | None = None


def times_of(planes: Planes, channels: Sequence[int]) -> Times:
    """When everything began: the image's date, and `DeltaT` of each plane after it. A date
    without a zone is not said, as nobody knows which."""
    date = getattr(planes.image, "acquisition_date", None)
    if date is not None and date.utcoffset() is None:
        date = None
    pixels = getattr(planes.image, "pixels", None)
    every = time_of(
        getattr(pixels, "time_increment", None), getattr(pixels, "time_increment_unit", None)
    )
    every = every if every and every > 0 and planes.numbered else None

    found = [
        planes.over(channel, lambda plane: time_of(plane.delta_t, plane.delta_t_unit))
        for channel in channels
    ]
    if not found or any(one is None or np.isnan(one).any() for one in found):
        return Times(date, None, every)
    starts = np.stack(found, axis=-1)
    begun = float(starts.min())
    if date is not None:
        date += datetime.timedelta(seconds=begun)
    return Times(date, starts - begun, every)


def _in_turn(times: Times, outer: Sequence[str]) -> tuple[list[list[int]], Any, int]:
    """The channels by when each began: those that did so at once, in what order they were, and
    how many of the slow axes ran around them all."""
    starts = times.starts
    if starts is None:
        return [], UNKNOWN, len(outer)
    first = starts.reshape(-1, starts.shape[-1]).min(axis=0)
    if np.ptp(first) == 0:
        return [], UNKNOWN, len(outer)
    groups = [[n for n, at in enumerate(first) if at == when] for when in sorted(set(first))]
    for depth in range(len(outer) + 1):
        turns = starts.reshape(*starts.shape[:depth], -1, starts.shape[-1])
        spans = [
            (turns[..., group].min(axis=(-2, -1)), turns[..., group].max(axis=(-2, -1)))
            for group in groups
        ]
        if all((a[1] < b[0]).all() for a, b in pairwise(spans)):
            planes = starts.shape[depth:-1]
            if np.prod(planes) > 1 and all((low == high).all() for low, high in spans):
                return groups, UNKNOWN, depth  # only the first plane has a time
            return groups, IN_TURN, depth
    return groups, UNKNOWN, len(outer)


# ---- Loops over the slow axes ----


def _told_apart(axes: Sequence[str], starts: np.ndarray | None) -> tuple[int, np.ndarray | None]:
    """How many of these axes, which are the last of ``starts``, it dates one by one: a file
    that dates only its timepoints gives every plane of one the same time."""
    known = len(axes) if starts is not None else 0
    while known and np.ptp(starts, axis=-1).max() == 0:
        starts = starts.take(0, axis=-1)
        known -= 1
    return known, starts if known else None


def _undated(axes: Sequence[str], do: Do, how: Any, every: float | None) -> Block | list[Block]:
    """Loops over axes without a time. OME numbers the planes of a stack, and does not say in
    which order they were taken."""
    if "z" in axes:
        do, how = over(["z"], do, how, ordered=False), None
    if "t" in axes:
        do = over(["t"], do, how, every=constant(seconds(every)))
        how = None
    return do


def _dated(
    axes: Sequence[str], starts: np.ndarray, do: Do, how: Any, *, turned: bool, regular: bool = False
) -> Block:
    """Loops over axes with when each turn began; ``regular``: from the start of each time they
    run, as far as they always kept one pace."""
    more = {"ordered": False} if turned and "z" in axes else {}
    if regular:
        return over(axes, do, how, starts=steady(starts, axes), **more)
    return timed(axes, starts, do, how, **more)


def _loops(axes: Sequence[str], times: Times, do: Do, how: Any, *, turned: bool) -> Do:
    """Loops over these axes, the first of the slow ones, and when each turn began."""
    starts = times.starts
    if starts is not None:
        starts = starts.reshape(*starts.shape[: len(axes)], -1).min(axis=-1)
    known, starts = _told_apart(axes, starts)
    if known < len(axes):
        do, how = _undated(axes[known:], do, how, times.every), None
    return _dated(axes[:known], starts, do, how, turned=turned) if known else do


def _by_itself(
    times: Times, group: Sequence[int], depth: int, axes: Sequence[str], do: Block, *, turned: bool
) -> Do:
    """A channel's own way through these axes, and when it got to each plane from its start."""
    turns = None
    if times.starts is not None:
        own = times.starts[..., group].min(axis=-1)
        turns = own.reshape(-1, *own.shape[depth:])
        first = turns.reshape(len(turns), -1).min(axis=1)
        turns = turns - first.reshape(-1, *[1] * len(axes))
    known, turns = _told_apart(axes, turns)
    if known < len(axes):
        do = _undated(axes[known:], do, None, times.every)
    return _dated(axes[:known], turns, do, None, turned=turned, regular=True) if known else do


def _ats(times: Times, groups: Sequence[Sequence[int]], axes: Sequence[str]) -> list[Value]:
    """When each group of channels began, from the start of the turn it is a part of."""
    starts = times.starts
    if starts is None or len(groups) == 1 or np.ptp(starts, axis=-1).max() == 0:
        return [None] * len(groups)
    depth = len(axes)
    first = starts.reshape(*starts.shape[:depth], -1).min(axis=-1)
    return [
        listed(
            starts[..., group].reshape(*starts.shape[:depth], -1).min(axis=-1) - first,
            axes,
            within=1e-3,
        )
        for group in groups
    ]


# ---- What each plane was taken with ----


def _follows(values: np.ndarray | None, axes: Sequence[str], unit: str) -> Value:
    """Numbers over these axes: one where they stayed, a line where they went evenly along one,
    else a list. None where one is missing, or there are too many for a list."""
    if values is None or np.isnan(values).any():
        return None
    axes = list(axes)
    for axis in list(axes):
        if np.ptp(values, axis=axes.index(axis)).max(initial=0) <= 1e-6:
            values = values.take(0, axis=axes.index(axis))
            axes.remove(axis)
    if not axes:
        return constant(f"{float(values):.9g} {unit}")
    if len(axes) == 1:
        steps = np.diff(values)
        if len(steps) > 1 and np.ptp(steps) <= 1e-3 * abs(np.median(steps)):
            step = (values[-1] - values[0]) / len(steps)
            return linear(axes[0], f"{values[0]:.9g} {unit}", f"{step:.9g} {unit}")
        if values.size <= MAX_LISTED:
            return along(axes[0], values.tolist(), unit)
    elif values.size <= MAX_LISTED:
        numbers = tuple(round(float(value), 9) for value in values.flat)
        return ListValueInput(axes=tuple(axes), numbers=numbers, unit=unit)
    logger.warning("%s numbers over %s are too many to list", values.size, axes)
    return None


def _over_planes(planes: Planes, channel: int, read: Any, unit: str) -> Value:
    """What ``read`` says of each plane, or of all of them where they are not numbered."""
    value = _follows(planes.over(channel, read), planes.axes, unit)
    said = {read(plane) for plane in planes.of(channel)}
    if value is None and len(said) == 1 and None not in said:
        value = constant(f"{said.pop():.9g} {unit}")
    return value


def _stage(planes: Planes, channels: Sequence[int]) -> dict[str, Value]:
    """Where the stage was for each plane, else where the position's label has it. What is no
    length (OME's "reference frame") is left to the record."""
    label = getattr(planes.image, "stage_label", None)
    out = {}
    for axis in "xyz":

        def read(plane: Any, axis: str = axis) -> float | None:
            return to_micrometer(
                getattr(plane, f"position_{axis}"), getattr(plane, f"position_{axis}_unit")
            )

        value = next(
            (
                found
                for channel in channels
                if (found := _over_planes(planes, channel, read, "um")) is not None
            ),
            None,
        )
        if value is None and label is not None and not any(map(planes.of, channels)):
            at = to_micrometer(getattr(label, axis), getattr(label, f"{axis}_unit"))
            value = None if at is None else constant(f"{at:.9g} um")
        if value is not None:
            out[axis] = value
    return out


def _exposure(planes: Planes, channel: int) -> Value:
    def read(plane: Any) -> float | None:
        lasted = time_of(plane.exposure_time, plane.exposure_time_unit)
        return lasted if lasted else None  # a writer's 0 says nothing

    return _over_planes(planes, channel, read, "s")


# ---- What the record states without a part that would show it ----


def _claims(
    channels: Sequence[Any | None],
    lasers: Sequence[Sequence[str]],
    exposures: Sequence[Value],
    packed: bool,
) -> tuple[ClaimInput, ...] | None:
    """The wavelengths and times the record states of a channel, by name. An excitation the
    channel's own laser shows is not said a second time."""

    def wavelength(channel: Any | None, name: str) -> str | None:
        value = getattr(channel, name, None)
        return nm(value, getattr(channel, f"{name}_unit")) if value else None

    def number(quantity: str | None) -> float | None:
        return None if quantity is None else float(quantity.split()[0])

    out = []
    for name, said, unit in (
        ("Emission wavelength", [wavelength(c, "emission_wavelength") for c in channels], "nm"),
        (
            "Excitation wavelength",
            [
                None if (line := wavelength(c, "excitation_wavelength")) in shown else line
                for c, shown in zip(channels, lasers, strict=True)
            ],
            "nm",
        ),
        ("Exposure time", exposures, "s"),
    ):
        if not any(said):
            continue
        value = constant(said[0]) if packed else along("c", [number(one) for one in said], unit)
        out.append(ClaimInput(kind=ClaimKind.OTHER, name=name, value=value))
    return tuple(out) or None


def _seconds_of(value: Value) -> str | None:
    """A time that was the same for every plane; None for one that was not."""
    if getattr(value, "kind", None) != "CONSTANT" or value.quantity is None:
        return None
    return f"{value.quantity.to("s").magnitude:.9g} s"


# ---- The recording ----


def recorded(
    dims: Sequence[str],
    sizes: Mapping[str, int],
    image: Any | None,
    instrument: Any | None,
    channels: Sequence[Any | None],
    *,
    packed: bool = False,
    channel_index: int = 0,
    turned: bool = False,
    stitched: bool = False,
) -> Recorded:
    """How an image was recorded.

    ``dims`` and ``sizes``: of the dataset. ``channels``: the OME Channel behind each position of
    its ``c``, None where the record describes none; the only one, which is the image's
    ``channel_index``-th, where ``c`` holds the samples of one pixel (``packed``). ``turned``: its
    stack was turned over. ``stitched``: it was put together from tiles.
    """
    slow = tuple(axis for axis in dims if axis in ("t", "z"))
    line, pixel = dims[-2:]
    planes = Planes(image, slow, sizes, turned, set(dims) <= {"t", "c", "z", "y", "x"})
    described = [channel_index] if packed else list(range(len(channels)))
    if not any(channel is not None for channel in channels):
        planes = Planes(None, slow, sizes)
    times = times_of(planes, described)

    names = names_of(channels, instrument)
    readings = [reading_of(channel, instrument) for channel in channels]
    path, lights = combine([light_of(one, image, instrument, names) for one in channels])
    kinds = kinds_of(path)
    exposures = [_exposure(planes, n) for n in described]
    lasers = [
        [
            f"{element.nominal.wavelength.to("nm").magnitude:g} nm"
            for element in light.path.elements
            if element.kind == "LASER" and element.nominal and element.nominal.wavelength
        ]
        for light in lights
    ]
    stated = _claims(
        channels,
        lasers,
        [
            _seconds_of(value) if reading is Reading.POINTS else None
            for value, reading in zip(exposures, readings, strict=True)
        ],
        packed,
    )

    groups, order, depth = _in_turn(times, slow)
    groups = groups or [[n] for n in range(len(channels))]

    def apart(n: int) -> Set:
        """What was set for a channel, less its detector, which its read says."""
        return {part: own for part, own in lights[n].set.items() if part != lights[n].detector}

    common, own = share([merged(apart(n) for n in group) for group in groups])
    common = merged([common, {"stage": _stage(planes, described)}])
    # An OME-TIFF is also what a segmentation or an export is kept in: axes alone do not say
    # that anything was recorded.
    if set(kinds) == {"stage", "sample"} and not (
        common["stage"]
        or times.starts is not None
        and times.starts.any()
        or times.every
        or any(value is not None for value in exposures)
        or any(reading is not Reading.UNKNOWN for reading in readings)
    ):
        return Recorded(started_at=times.started_at, stated=stated)

    whole = not stitched and max(sizes[line], sizes[pixel]) <= LARGEST_SENSOR

    def shot(n: int) -> Block:
        """One picture of a channel, or of the one whose samples the dataset's channels are."""
        reader, reading = lights[n].detector, readings[n]
        gives = ("c",) if packed else ()
        if reading is Reading.PICTURE and whole:
            gives = (*gives, line, pixel)
        points = reading is Reading.POINTS
        read = ReadInput(
            part=reader,
            gives=gives or None,
            into=None if packed else (SliceInput(axis="c", start=n, stop=n + 1),),
            settings=settings({reader: lights[n].set.get(reader, {})}, kinds) or None
            if reader
            else None,
            duration=None if points else exposures[n],
        )
        if points:
            return over([line, pixel], read)
        averaged = getattr(getattr(channels[n], "detector_settings", None), "integration", None)
        return repeated("frame average", averaged or 1, read, combined=MEAN)

    def listing(do: Do) -> list[Block]:
        return list(do) if isinstance(do, Sequence) else [do]

    blocks: list[Block] = []
    for group, set_, at in zip(groups, own, _ats(times, groups, slow[:depth]), strict=True):
        shots = [shot(n) for n in group]
        inner = slow[depth:]
        do = _by_itself(times, group, depth, inner, shots, turned=turned) if inner else shots
        how = UNKNOWN if len(listing(do)) > 1 else None
        blocks.append(around(set_, kinds, do, how, at=at))
    tree: Do = blocks
    if depth:
        tree, order = _loops(slow[:depth], times, blocks, order, turned=turned), None
    recording = around(common, kinds, tree, order)
    if (count := _count(recording)) > MAX_BLOCKS:
        logger.warning("%s channels take %s blocks, too many to say", len(channels), count)
        return Recorded(path, None, times.started_at, stated)
    return Recorded(path, recording, times.started_at, stated)


def _count(block: Block) -> int:
    return 1 + sum(_count(one) for one in getattr(block, "do", None) or ())
