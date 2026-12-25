"""What a dataset was recorded with, and its recording, put together from what a header says.

The same file in the sibling converters. Two halves:

- One light path per channel (`PathBuilder`, `Light`), and `combine`, which makes them one
  instrument: what two channels share is there once, and a filter changed between them stands in
  a changer.
- The blocks of a recording (`over`, `repeated`, `around`). `share` finds what every step had set
  alike, so it is said once around them; `listed` spells out times over the axes they follow.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any

import mikro.api.schema as api
import numpy as np
from mikro.api.schema import (
    BlockInput,
    BlockOrder,
    ChangerInput,
    ClaimInput,
    ClaimKind,
    Combination,
    ConstantValueInput,
    HoldInput,
    InstrumentSlotInput,
    KnownBy,
    LightEdgeInput,
    LightRole,
    LinearValueInput,
    ListValueInput,
    LoopInput,
    NamedSettingInput,
    PartIdentifierInput,
    PartScope,
    ReadInput,
    RecordedWithInput,
    RoutineInput,
    SampleInput,
    SliceInput,
    StageInput,
)

logger = logging.getLogger(__name__)

IN_TURN, TOGETHER, UNKNOWN = (
    BlockOrder.IN_TURN,
    BlockOrder.TOGETHER,
    BlockOrder.UNKNOWN,
)
SUM, MEAN = Combination.SUM, Combination.MEAN

#: A LIST holds no more than this; the server refuses a longer one.
MAX_LISTED = 1000

Value = Any  # one of mikro's axis values
Fields = dict[str, Any]  # a part's settings: name → value; "named" → {name: value};
#                          and "stated" → {kind: claim}, what the file says they came to
Set = dict[str, Fields]  # part id → its settings
Block = LoopInput | HoldInput | ReadInput | RoutineInput | BlockInput

_SETTINGS = {
    model.model_fields["kind"].default: model
    for name, model in vars(api).items()
    if name.endswith("SettingsInput") and hasattr(model, "model_fields")
}


# ---- Small spellings ----


def text(value: object) -> str | None:
    """A None-safe string, unwrapping enums and decoding fixed-width byte fields.

    An enum serialises as ``"UnitsLength.MICROMETER"`` rather than ``"µm"``; a NUL-padded char
    field out of a binary header yields the text followed by sixty NULs; an empty or
    whitespace-only string becomes a setting that says nothing. All three are quiet, so all
    three are handled here.
    """
    if value is None:
        return None
    if isinstance(value, np.ndarray) and value.dtype.kind == "S":
        value = value.item()
    if isinstance(value, bytes):
        # Fixed-width char fields are NUL-padded; truncating at the first NUL is what the format means.
        value = value.split(b"\x00")[0].decode("latin-1", "replace")
    rendered = str(getattr(value, "value", value)).strip()
    return rendered or None


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def seconds(value: float | None) -> str | None:
    """A time in seconds, as a Duration in the unit it reads best in."""
    if value is None:
        return None
    units = ((1.0, "s"), (1e-3, "ms"), (1e-6, "us"), (1e-9, "ns"))
    size, unit = next((u for u in units if abs(value) >= u[0]), (1e-12, "ps"))
    return f"{value / size:.9g} {unit}" if value else "0 s"


def identifier(scope: PartScope, value: str | None) -> list[PartIdentifierInput]:
    """The identifier, as a list to add to others; empty for a placeholder such as "0"."""
    value = (value or "").strip()
    if not value.strip("0-. "):
        return []
    return [PartIdentifierInput(scope=scope, value=value)]


def constant(value: Any, known_by: KnownBy | None = None) -> Value:
    """A value that stayed: a string is a quantity ("5 mW"); for a plain text use `word`."""
    if value is None or hasattr(value, "kind"):
        return value
    slot = (
        "flag"
        if isinstance(value, (bool, np.bool_))
        else "quantity"
        if isinstance(value, str)
        else "number"
    )
    return ConstantValueInput(**{slot: value}, known_by=known_by)


def word(text: str | None) -> Value:
    return ConstantValueInput(text=text) if text else None


def claim(kind: ClaimKind, value: Any, of: str | None = None) -> Fields:
    """What the file says a part's settings came to, to add to them; empty where it does not."""
    said = constant(value)
    return {} if said is None else {"stated": {kind.value: ClaimInput(kind=kind, value=said, of=of)}}


def linear(axis: str, start: str, step: str) -> Value:
    return LinearValueInput(axis=axis, start=start, step=step)


def along(
    axis: str, values: Sequence[float | None], unit: str | None, known_by: KnownBy | None = None
) -> Value:
    """One number per position of an axis."""
    return ListValueInput(
        axes=(axis,),
        numbers=tuple(None if v is None else round(float(v), 9) for v in values),
        unit=unit,
        known_by=known_by,
    )


def alike(one: Any, other: Any) -> bool:
    """Whether two inputs say the same."""
    return _said(one) == _said(other)


def _said(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, Mapping):
        return {key: _said(one) for key, one in value.items()}
    return value


# ---- One channel's light ----


@dataclass
class Light:
    """What one channel's light went through, and how each part was set for it."""

    path: RecordedWithInput
    set: Set
    #: The part that made the channel, where the file says.
    detector: str | None = None


@dataclass
class PathBuilder:
    """What one channel's light went through, put together element by element."""

    elements: list[Any] = field(default_factory=list)
    edges: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    set: Set = field(default_factory=dict)

    def add(
        self, element: Any, named: Mapping[str, Any] | None = None, **settings: Any
    ) -> str:
        """An element, and how it was set; what is None was not said."""
        self.elements.append(element)
        stated = settings.pop("stated", None)
        own = {k: constant(v) for k, v in settings.items() if v is not None}
        own |= {"stated": stated} if stated else {}
        kept = {k: constant(v) for k, v in (named or {}).items() if v is not None}
        self.set[element.id] = own | ({"named": kept} if kept else {})
        return element.id

    def sample(self, **settings: Any) -> str:
        """The sample, on its stage, and how that was set: light goes to the sample."""
        self.add(StageInput(id="stage", holds=("sample",)), **settings)
        self.elements.append(SampleInput(id="sample"))
        return "sample"

    def changer(
        self,
        name: str,
        slot: str,
        holds: Any | None,
        *,
        label: str | None = None,
        behaviour: str | None = None,
    ) -> str:
        """A turret, wheel or slider, the slot it stood at, and what it held there; None: nothing."""
        inside = InstrumentSlotInput(name=slot, holds=holds and holds.id)
        self.add(
            ChangerInput(id=name, label=label, behaviour=behaviour, slots=(inside,)), slot=word(slot)
        )
        if holds is not None:
            self.elements.append(holds)
        return name

    def way(
        self,
        stations: Sequence[str | None],
        role: LightRole | None = None,
        *,
        medium: str | None = None,
        photons: int | None = None,
    ) -> None:
        """Send light through these stations, in order; None stands for one there is not.

        Beams that share a hop share its edge. Between objective and sample the light is
        focused, and went through `medium`.
        """
        kinds = {element.id: element.kind for element in self.elements}
        for hop in pairwise(station for station in stations if station is not None):
            edge = self.edges.setdefault(hop, {"roles": []})
            if role is not None and role not in edge["roles"]:
                edge["roles"].append(role)
            if {kinds[hop[0]], kinds[hop[1]]} == {"OBJECTIVE", "SAMPLE"}:
                edge |= {"focused": True, "medium": medium}
            if photons is not None and kinds[hop[1]] == "SAMPLE":
                edge["photons"] = photons

    def light(
        self,
        detector: str | None = None,
        identifiers: Sequence[PartIdentifierInput] = (),
    ) -> Light:
        return Light(
            _path(self.elements, self.edges, identifiers), self.set, detector
        )


def _path(
    elements: Sequence[Any],
    edges: Mapping[tuple[str, str], Mapping[str, Any]],
    identifiers: Sequence[PartIdentifierInput],
) -> RecordedWithInput:
    return RecordedWithInput(
        identifiers=tuple(identifiers) or None,
        elements=tuple(elements),
        edges=tuple(
            LightEdgeInput(
                source=source,
                target=target,
                **{**edge, "roles": tuple(edge["roles"]) or None},
            )
            for (source, target), edge in edges.items()
        )
        or None,
    )


# ---- All channels in one instrument ----

#: What a turret or wheel holds: two of these in one place were changed between channels.
_CHANGED = ("FILTER", "BEAM_SPLITTER")


def combine(
    lights: Sequence[Light | None],
) -> tuple[RecordedWithInput | None, list[Light | None]]:
    """The instrument all channels were made with, and each channel's light in its terms."""
    given = [light for light in lights if light is not None]
    if not given:
        return None, list(lights)

    versions: dict[str, list[Any]] = {}  # what stands under one id, each differing one once
    in_slots = {
        slot.holds
        for light in given
        for element in light.path.elements
        for slot in getattr(element, "slots", None) or ()
    }
    for light in given:
        for element in light.path.elements:
            known = versions.setdefault(element.id, [])
            if element.id in in_slots and known:
                continue
            if element.kind == "CHANGER" and known:
                known[0] = _with_slots(known[0], element)
            elif not any(alike(element, one) for one in known):
                known.append(element)

    elements: list[Any] = []
    held: dict[str, list[tuple[Any, str, str]]] = {}  # id → (version, held id, slot)
    renamed: dict[str, list[tuple[Any, str]]] = {}
    for name, known in versions.items():
        if len(known) == 1:
            elements.append(known[0])
        elif all(one.kind in _CHANGED for one in known):
            held[name] = _slots(name, known)
            elements.append(
                ChangerInput(
                    id=name,
                    slots=tuple(
                        InstrumentSlotInput(name=slot, holds=inner)
                        for _, inner, slot in held[name]
                    ),
                )
            )
            elements += [_called(one, inner) for one, inner, _ in held[name]]
        else:
            renamed[name] = [
                (one, f"{name}-{n}" if n > 1 else name)
                for n, one in enumerate(known, start=1)
            ]
            elements += [_called(one, new) for one, new in renamed[name]]

    edges: dict[tuple[str, str], dict[str, Any]] = {}
    identifiers: list[PartIdentifierInput] = []
    out: list[Light | None] = []
    for light in lights:
        if light is None:
            out.append(None)
            continue
        names: dict[str, str] = {}
        set_ = dict(light.set)
        for element in light.path.elements:
            for one, new in renamed.get(element.id, ()):
                if new != element.id and alike(one, element):
                    names[element.id] = new
                    set_[new] = set_.pop(element.id, {})
            for one, inner, slot in held.get(element.id, ()):
                if alike(one, element):
                    own = set_.pop(element.id, {})
                    if own:
                        set_[inner] = own
                    set_[element.id] = {"slot": word(slot)}
        for edge in light.path.edges or ():
            hop = (names.get(edge.source, edge.source), names.get(edge.target, edge.target))
            _join(edges.setdefault(hop, {"roles": []}), edge)
        identifiers += [
            one
            for one in light.path.identifiers or ()
            if not any(alike(one, other) for other in identifiers)
        ]
        detector = light.detector and names.get(light.detector, light.detector)
        out.append(replace(light, set=set_, detector=detector))
    return _path(elements, edges, identifiers), out


def _called(element: Any, name: str) -> Any:
    return element.model_copy(update={"id": name})


def _slots(name: str, known: Sequence[Any]) -> list[tuple[Any, str, str]]:
    out: list[tuple[Any, str, str]] = []
    for n, one in enumerate(known, start=1):
        slot = one.label or f"{name} {n}"
        if any(slot == other for _, _, other in out):
            slot = f"{slot} ({n})"
        out.append((one, f"{name}-{slug(slot) or n}", slot))
    return out


def _with_slots(changer: Any, other: Any) -> Any:
    names = {slot.name for slot in changer.slots or ()}
    more = [slot for slot in other.slots or () if slot.name not in names]
    return changer.model_copy(update={"slots": (*(changer.slots or ()), *more)})


def _join(edge: dict[str, Any], other: LightEdgeInput) -> None:
    edge["roles"] += [r for r in other.roles or () if r not in edge["roles"]]
    for name in ("photons", "focused", "medium"):
        if edge.get(name) is None and (value := getattr(other, name)) is not None:
            edge[name] = value


# ---- What was set alike ----


def merged(sets: Iterable[Set]) -> Set:
    """What ran together, as one: where two say otherwise of a part, the first is kept."""
    out: Set = {}
    for one in sets:
        for part, fields in one.items():
            mine = out.setdefault(part, {})
            for name, value in fields.items():
                if name not in mine:
                    mine[name] = value
                elif not alike(mine[name], value):
                    logger.warning(
                        "%s of %s was set two ways at once; keeping the first", name, part
                    )
    return out


def share(sets: Sequence[Set]) -> tuple[Set, list[Set]]:
    """What every step had set alike, and what each has besides.

    A part only some steps name stays with them, settings or none: that they name a laser
    says that it shone, and that the others do not, that it was dark.
    """
    if len(sets) == 1:
        return dict(sets[0]), [{}]
    common: Set = {}
    for part, fields in sets[0].items():
        if all(part in other for other in sets):
            same = {
                name: value
                for name, value in fields.items()
                if all(
                    name in other[part] and alike(value, other[part][name])
                    for other in sets
                )
            }
            if same or not any(other[part] for other in sets):
                common[part] = same
    own = [
        {
            part: {n: v for n, v in fields.items() if n not in common.get(part, {})}
            for part, fields in one.items()
        }
        for one in sets
    ]
    return common, [
        {part: fields for part, fields in one.items() if fields or part not in common}
        for one in own
    ]


def kinds_of(instrument: RecordedWithInput | None) -> dict[str, str]:
    """What each part is."""
    return {one.id: one.kind for one in instrument.elements or ()} if instrument else {}


def settings(
    set_: Set, kinds: Mapping[str, str], *, bare: Iterable[str] = ("LASER", "LAMP")
) -> tuple[Any, ...]:
    """A block's `settings`. A part with none is only worth naming when it gives light."""
    out = []
    for part, fields in set_.items():
        if not fields and kinds[part] not in bare:
            continue
        own = {n: value for n, value in fields.items() if n not in ("named", "stated")}
        named = tuple(
            NamedSettingInput(name=name, value=value)
            for name, value in fields.get("named", {}).items()
        )
        out.append(_SETTINGS[kinds[part]](part=part, named=named or None, **own))
    return tuple(out)


def claims(set_: Set) -> tuple[ClaimInput, ...]:
    """A block's `stated`: what the settings of the parts it holds came to."""
    return tuple(
        one.model_copy(update={"part": part})
        for part, fields in set_.items()
        for one in fields.get("stated", {}).values()
    )


# ---- Blocks ----

Do = Block | Sequence[Block]


def _do(do: Do, how: BlockOrder | None) -> dict[str, Any]:
    """`do` and `how` of a block; the order of a single one goes without saying."""
    blocks = tuple(do) if isinstance(do, Sequence) else (do,)
    return {"do": blocks, "how": how if len(blocks) > 1 else None}


def grouped(do: Do, how: BlockOrder | None = None, **more: Any) -> Block:
    """These as one block: the block itself, where it is one with nothing to add but `at`."""
    body = _do(do, how)
    more = {name: value for name, value in more.items() if value is not None}
    if len(body["do"]) == 1 and all(
        name == "at" and body["do"][0].at is None for name in more
    ):
        [block] = body["do"]
        return block.model_copy(update=more) if more else block
    return BlockInput(**body, **more)


def around(
    set_: Set, kinds: Mapping[str, str], do: Do, how: BlockOrder | None = None, **more: Any
) -> Block:
    """These blocks with these settings held around them."""
    held = settings(set_, kinds)
    if not held:
        return grouped(do, how, **more)
    return HoldInput(settings=held, stated=claims(set_) or None, **_do(do, how), **more)


def repeated(
    name: str, times: float | None, do: Do, how: BlockOrder | None = None, **more: Any
) -> Block:
    """Blocks run several times where the data does not show it: an average, which says so in
    `combined`."""
    if times is not None and times <= 1:
        return grouped(do, how)
    return LoopInput(
        name=name, times=None if times is None else int(times), **_do(do, how), **more
    )


def over(axes: Sequence[str], do: Do, how: BlockOrder | None = None, **more: Any) -> Block:
    """Blocks run at each position of these axes, the slowest first."""
    if not axes:
        return grouped(do, how)
    return LoopInput(
        over=tuple(SliceInput(axis=a) for a in axes), **_do(do, how), **more
    )


def only(axis: str, index: int) -> SliceInput:
    return SliceInput(axis=axis, start=index, stop=index + 1)


# ---- Times ----


def listed(
    values: np.ndarray, axes: Sequence[str], *, within: float = 0.0, unit: str = "s"
) -> Value:
    """Measured times (or whatever `unit` says) over these axes: one, where they are all the
    same `within` this much, else a list over the axes they change along. None when that is
    too long."""
    values = np.asarray(values, dtype=float)
    axes = list(axes)
    if not np.isfinite(values).any():
        return None
    for axis in list(axes):
        along = axes.index(axis)
        if np.isnan(values).any():
            break
        if np.ptp(values, axis=along).max(initial=0) <= within:
            values = np.median(values, axis=along)
            axes.remove(axis)
    if not axes:
        return constant(f"{round(float(values), 7):.10g} {unit}", KnownBy.MEASURED)
    if values.size > MAX_LISTED:
        return None
    return ListValueInput(
        axes=tuple(axes),
        numbers=tuple(
            None if np.isnan(value) else round(float(value), 7) for value in values.flat
        ),
        unit=unit,
        known_by=KnownBy.MEASURED,
    )


def steady(
    turns: np.ndarray, axes: Sequence[str], *, tolerance: float = 0.05, unit: str = "s"
) -> Value:
    """When each position of these axes began within its turn, where every turn (the first
    dimension) kept the same pace, to `tolerance` of a usual step. None where they did not.
    """
    gaps = np.diff(np.sort(turns.reshape(len(turns), -1), axis=1), axis=1)
    if np.isnan(turns).any() or not gaps.size:
        return None
    if np.ptp(turns, axis=0).max() > tolerance * float(np.median(gaps)):
        return None
    return listed(np.median(turns, axis=0), axes, unit=unit)


def timed(
    axes: Sequence[str],
    starts: np.ndarray | None,
    do: Do,
    how: BlockOrder | None = None,
    **more: Any,
) -> Block:
    """Blocks run at each position of these axes, the slowest first, and when each began.

    ``starts``: seconds from the first, one per position. Too many for one list are said per
    turn of the slowest axis, and of the others as far as every turn kept the same pace.
    """
    if not axes:
        return grouped(do, how)
    if starts is None or not np.isfinite(starts).any():
        return over(axes, do, how, **more)
    spelled = listed(starts, axes)
    if spelled is not None:
        return over(axes, do, how, starts=spelled, **more)
    first = starts.reshape(starts.shape[0], -1)[:, 0]
    if len(axes) > 1:
        rest = starts - first.reshape(-1, *[1] * (starts.ndim - 1))
        do, how, more = over(axes[1:], do, how, starts=steady(rest, axes[1:]), **more), None, {}
    told = listed(first, axes[:1])
    if told is None:
        logger.warning("%s turns along %s are too many to say when each was", len(first), axes[0])
    return over(axes[:1], do, how, starts=told, **more)
