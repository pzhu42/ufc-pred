from dataclasses import dataclass, fields
from typing import Literal

Result = Literal["fighter_1", "fighter_2", "draw", "no_contest"]
Gender = Literal["male", "female"]

METHODS = ("KO/TKO", "SUB", "U-DEC", "S-DEC", "M-DEC", "DQ", "Overturned", "CNC", "Other")


@dataclass(frozen=True, kw_only=True)
class EventListing:
    event_id: str
    url: str
    event_name: str
    event_date: str | None


@dataclass(frozen=True, kw_only=True)
class Event:
    event_id: str
    event_name: str
    event_date: str | None
    location: str | None
    scraped_at: str


@dataclass(frozen=True, kw_only=True)
class Fight:
    fight_id: str
    event_id: str
    bout_order: int
    fighter_1_id: str
    fighter_2_id: str
    result: Result | None
    method: str | None
    method_detail: str | None
    round: int | None
    time_seconds: int | None
    total_fight_seconds: int | None = None
    time_format: str | None = None
    scheduled_rounds: int | None = None
    weight_class: str | None
    gender: Gender
    title_fight: bool
    catchweight: bool
    referee: str | None = None
    scraped_at: str


@dataclass(frozen=True, kw_only=True)
class FightDetail:
    """Fields only available on a fight-details page, in the page's corner order."""

    fight_id: str
    fighter_1_id: str
    fighter_2_id: str
    result: Result | None
    method_detail: str | None
    round: int | None
    time_seconds: int | None
    total_fight_seconds: int | None
    time_format: str | None
    scheduled_rounds: int | None
    referee: str | None


@dataclass(frozen=True, kw_only=True)
class FightStats:
    fight_id: str
    fighter_id: str
    round: int
    kd: int | None = None
    sig_str_landed: int | None = None
    sig_str_attempted: int | None = None
    total_str_landed: int | None = None
    total_str_attempted: int | None = None
    td_landed: int | None = None
    td_attempted: int | None = None
    sub_att: int | None = None
    reversals: int | None = None
    ctrl_seconds: int | None = None
    head_landed: int | None = None
    head_attempted: int | None = None
    body_landed: int | None = None
    body_attempted: int | None = None
    leg_landed: int | None = None
    leg_attempted: int | None = None
    distance_landed: int | None = None
    distance_attempted: int | None = None
    clinch_landed: int | None = None
    clinch_attempted: int | None = None
    ground_landed: int | None = None
    ground_attempted: int | None = None


@dataclass(frozen=True, kw_only=True)
class Fighter:
    fighter_id: str
    name: str
    nickname: str | None
    height_cm: float | None
    reach_cm: float | None
    stance: str | None
    dob: str | None
    scraped_at: str


@dataclass(frozen=True)
class Table:
    name: str
    model: type
    primary_key: tuple[str, ...]

    @property
    def columns(self) -> list[str]:
        return [f.name for f in fields(self.model)]


EVENTS = Table("events", Event, ("event_id",))
FIGHTS = Table("fights", Fight, ("fight_id",))
FIGHT_STATS = Table("fight_stats", FightStats, ("fight_id", "fighter_id", "round"))
FIGHTERS = Table("fighters", Fighter, ("fighter_id",))
