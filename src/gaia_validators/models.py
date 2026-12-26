from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from enum import auto, Enum, IntEnum, IntFlag, StrEnum
import sys
from typing import (
    Annotated,
    Any,
    Generic,
    NamedTuple,
    NotRequired,
    Self,
    Sequence,
    Type,
    TypeAlias,
    TypedDict,
    TYPE_CHECKING,
)

from pydantic import (
    BaseModel as _BaseModel, BeforeValidator, ConfigDict, Field, field_serializer,
    field_validator, GetCoreSchemaHandler, MISSING, model_serializer, model_validator,
    SerializerFunctionWrapHandler, SerializationInfo, StringConstraints)
from pydantic.dataclasses import dataclass
from pydantic_core import core_schema, PydanticUseDefault


if sys.version_info >= (3, 13):
    # `typing.TypeVar` only supports `default` from Python 3.13
    from typing import TypeVar
else:
    from typing_extensions import TypeVar

if sys.version_info < (3, 15):
    from typing_extensions import sentinel


PARAMETER_NAME_MAX_LENGTH: int = 24

T = TypeVar("T", bound=Enum)
# Covariant so that a model parametrized with a sub-TypedDict of its parent's dict
#  remains a subtype of its parent model
DictT = TypeVar("DictT", covariant=True)


def safe_enum_from_name(enum: Type[T], name: str | T) -> T:
    """Return the enum member whose name is 'name'

    :param enum: An enum that should contain an element named 'name'
    :param name: The name of an enum element, or an element of the enum
    :return: An enum element
    """
    if isinstance(name, enum):
        return name
    try:
        return getattr(enum, name)  # type: ignore
    except AttributeError:
        raise ValueError(f"'{name}' is not a valid {enum} name")


def safe_enum_from_value(enum: Type[T], value: str | T) -> T:
    """Return the enum member whose value is 'value'

    :param enum: An enum that should contain an element with the value 'value'
    :param value: The value of an enum element, or an element of the enum
    :return: An enum element
    """
    try:
        return enum(value)
    except ValueError:
        raise ValueError(f"'{value}' is not a valid {enum} value")


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


class LaxBaseModel(_BaseModel, Generic[DictT]):
    model_config = ConfigDict(
        from_attributes=True,
        populate_by_name=True,
    )

    if TYPE_CHECKING:
        def model_dump(self, **kwargs) -> DictT: ... # ty: ignore[incompatible-method-override]


class BaseModel(_BaseModel, Generic[DictT]):
    model_config = ConfigDict(
        extra="forbid",
        from_attributes=True,
        populate_by_name=True,
    )

    if TYPE_CHECKING:
        def model_dump(self, **kwargs) -> DictT: ...  # ty: ignore[incompatible-method-override]


DEFAULT_TOKEN = "<DEFAULT>"


class DefaultValue:
    """Sentinel meaning "use the default value". Serialized as `<DEFAULT>`.

    Used by Gaia and Ouranos.
    """

    _instance = None

    def __new__(cls):
        if not cls._instance:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return DEFAULT_TOKEN

    @classmethod
    def __get_pydantic_core_schema__(
        cls,
        source_type: Any,
        _: GetCoreSchemaHandler,
    ) -> core_schema.CoreSchema:
        # Only the exact token is accepted, and only on fields typed with DefaultValue
        from_token = core_schema.no_info_after_validator_function(
            lambda _: DEFAULT,
            core_schema.literal_schema([DEFAULT_TOKEN]),
        )
        return core_schema.json_or_python_schema(
            json_schema=from_token,
            python_schema=core_schema.union_schema([
                core_schema.is_instance_schema(cls),
                from_token,
            ]),
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda v: DEFAULT_TOKEN if v is DEFAULT else v,
                when_used="json"
            ),
        )


DEFAULT = DefaultValue()
EMPTY = sentinel("EMPTY")
MISSING = MISSING

DefaultableField = Annotated[DefaultValue | str | None, Field(union_mode="left_to_right")]


@dataclass(frozen=True)
class IDs:
    """A Gaia ecosystem id

    Gaia ecosystems have a name, that can be shared between multiple Gaia
    instances in the case of an ecosystem managed by multiple Raspberry Pi's
    and a unique uid.

    Used by Gaia and Ouranos.
    """
    uid: str
    name: str

    def __iter__(self):
        return iter((self.uid, self.name))


EcosystemIDs = IDs


class PeriodOfDay(Enum):
    day = auto()
    night = auto()


# Crud actions
class CrudAction(StrEnum):
    """Possible crud actions.

    Used by Gaia and Ouranos.
    """
    create = "create"
    get = "get"  # Don't like "read"
    update = "update"
    delete = "delete"


# Warnings
class WarningLevel(IntEnum):
    low = 0
    moderate = 1
    high = 2
    severe = 3
    critical = 4


class Position(Enum):
    under = -1
    none = 0
    above = 1


# Config
class BaseInfoConfigDict(TypedDict):
    """Cf. related BaseModel."""
    engine_uid: str
    uid: str
    name: str
    status: bool


class BaseInfoConfig(BaseModel[BaseInfoConfigDict]):
    """Minimum info about a Gaia ecosystem needed for Ouranos to register it.

    Used by Gaia and Ouranos.
    """
    engine_uid: str
    uid: str
    name: str
    status: bool = False


# Management
class ManagementFlags(IntFlag):
    """Short form of a Gaia ecosystem subroutine management info.

    Used by Ouranos to save the info in the database while allowing to add new
    subroutines in the future.
    """
    # Basal managements
    sensors = 1
    light = 2
    camera = 4
    database = 8
    weather = 16
    # available basal management = 32
    # available basal management = 64
    # available basal management = 128

    # Managements with dependencies
    alarms = 256
    climate = 512
    watering = 1024
    health = 2048
    pictures = 4096

    # Checks for managements with dependencies
    alarms_enabled = sensors | alarms
    climate_enabled = sensors | climate
    watering_enabled = sensors | watering
    health_enabled = camera | health
    pictures_enabled = camera | pictures


class ManagementConfigDict(TypedDict):
    """Cf. related BaseModel."""
    sensors: bool
    light: bool
    camera: bool
    database: bool
    weather: bool

    alarms: bool
    climate: bool
    watering: bool
    health: bool
    pictures: bool


class ManagementConfig(BaseModel[ManagementConfigDict]):
    """Long form of a Gaia ecosystem subroutine management info.

    Used by Gaia in the ecosystems configuration file.
    """
    sensors: bool = False
    light: bool = False
    camera: bool = False
    database: bool = False
    weather: bool = False

    alarms: bool = False
    climate: bool = False
    watering: bool = False
    health: bool = False
    pictures: bool = False

    def to_flag(self) -> int:
        flag = 0
        for management, value in self.__dict__.items():
            if not value:
                continue
            try:
                flag += safe_enum_from_name(ManagementFlags, management)
            except ValueError:
                pass
        return flag

    @classmethod
    def from_flag(cls, flag: int | ManagementFlags) -> Self:
        if isinstance(flag, int):
            flag = ManagementFlags(flag)
        payload = {management.name: True for management in flag}
        return cls(**payload)


# Actuator
class ActuatorMode(StrEnum):
    """Actuator management mode.

    If `automatic`, the actuator is managed by the climate or light subroutine.
    If `scheduled`, the actuator is currently in use by the weather or the health
    subroutine.
    If `manual`, the actuator status has been overridden manually (via a request
    coming from Ouranos).
    The order of precedence is `manual` > `scheduled` > `automatic`.

    Used by Gaia and Ouranos.
    """
    automatic = "automatic"
    scheduled = "scheduled"
    manual = "manual"


class ActuatorStatus(StrEnum):
    """Actuator status.

    Used by Gaia and Ouranos.
    """
    on = "on"
    off = "off"


class ActuatorModePayload(StrEnum):
    """Instruction on how to change actuator state.

    If 'on' or 'off' is used, the actuator mode will be changed to 'manual' and
    its status will be set to 'on' or 'off'.
    If 'automatic' is used, the actuator mode will be changed to 'automatic' and
    its status will be managed by one or more ecosystem subroutines.

    Used by Gaia and Ouranos.
    """
    on = "on"
    off = "off"
    automatic = "automatic"
    auto = automatic


# Light
class NycthemeralSpanMethod(IntFlag):
    """Lighting hours span.

    If 'fixed', 'LightingHours.morning_start' and 'LightingHours.evening_end'
    will be set to 'DayConfig.day' and 'DayConfig.night', respectively.
    If 'mimic', 'LightingHours.morning_start' and 'LightingHours.evening_end'
    will be computed based on the sunrise and sunset times of a place specified
    by 'environment.nycthemeral_cycle.target'

    Used by Gaia and Ouranos.
    """
    fixed = 0
    mimic = 2


class LightingMethod(IntFlag):
    """Lighting method.

    If 'fixed', lights will be on between 'LightingHours.morning_start' and
    'LightingHours.evening_end'.
    If 'elongate', lights will be on between 'LightingHours.morning_start' and
    'LightingHours.morning_end', and 'LightingHours.evening_start' and
    'LightingHours.evening_end' (if possible).

    Used by Gaia and Ouranos.
    """
    fixed = 0
    elongate = 1


LightMethod = LightingMethod


# Climate
class ChaosConfigDict(TypedDict):
    """Cf. related BaseModel."""
    frequency: int
    duration: int
    intensity: float


_ChaosConfigDictT = TypeVar(
    "_ChaosConfigDictT",
    bound=ChaosConfigDict, default=ChaosConfigDict, covariant=True,
)


class ChaosConfig(BaseModel[_ChaosConfigDictT]):
    """Chaos parameters.

    :arg frequency: the average delay between two chaotic events. If set to 0,
                    no chaotic event will occur.
    :arg duration: the duration in day of one chaotic event.
    :arg intensity: the intensity of a chaotic event, as a percentage. It influences
                    the climatic variables.

    Used by Gaia ecosystems configuration file.
    """
    frequency: int = Field(default=0, ge=0)
    duration: int = Field(default=1, ge=1)
    intensity: float = Field(default=0.0, ge=0.0, le=1.0)


class TimeWindowDict(TypedDict):
    beginning: datetime | None
    end: datetime | None


class TimeWindow(BaseModel[TimeWindowDict]):
    beginning: datetime | None = None
    end: datetime | None = None

    @field_validator("beginning", "end", mode="before")
    @classmethod
    def parse_time(cls, value):
        if isinstance(value, str):
            dt = datetime.fromisoformat(value)
            return dt.astimezone(timezone.utc)
        return value


class ChaosParametersDict(ChaosConfigDict):
    time_window: TimeWindow | TimeWindowDict


class ChaosParameters(ChaosConfig[ChaosParametersDict]):
    time_window: TimeWindow = Field(default_factory=TimeWindow)


class NycthemeralSpanConfigDict(TypedDict):
    """Cf. related BaseModel."""
    day: time
    night: time


_NycthemeralSpanConfigDictT = TypeVar(
    "_NycthemeralSpanConfigDictT",
    bound=NycthemeralSpanConfigDict, default=NycthemeralSpanConfigDict, covariant=True,
)


class NycthemeralSpanConfig(BaseModel[_NycthemeralSpanConfigDictT]):
    """Info about the day and night times.

    Used by Gaia ecosystems configuration file.

    Rem: if the environment light method used is `LightMethod.elongate` or
    `LightMethod.mimic`, the times given will be overriden.
    """
    day: time = time(8)
    night: time = time(20)

    @field_validator("day", "night", mode="before")
    @classmethod
    def parse_day(cls, value: str | time | None):
        if value is None or isinstance(value, time):
            return value
        try:
            return time.fromisoformat(value)
        except ValueError:
            if "h" not in value.lower():
                raise ValueError(
                    "Wrong time format. It should either be written in a valid"
                    "ISO format or as 'hours'H'minutes'"
                )
            hours, minutes = value.replace('H', 'h').split("h")
            if minutes == "":
                minutes = "0"
            return time(int(hours), int(minutes))


class NycthemeralCycleConfigDict(TypedDict):
    """Cf. related BaseModel."""
    span: NycthemeralSpanMethod
    lighting: LightingMethod
    target: str | None
    day:  time
    night:  time


SkyConfigDict = NycthemeralCycleConfigDict


_NycthemeralCycleConfigDictT = TypeVar(
    "_NycthemeralCycleConfigDictT",
    bound=NycthemeralCycleConfigDict, default=NycthemeralCycleConfigDict, covariant=True,
)


class NycthemeralCycleConfig(NycthemeralSpanConfig[_NycthemeralCycleConfigDictT]):
    """An augmented version of `DayConfig` with the light method added.

    Used by Gaia ecosystems configuration file.
    """
    span: NycthemeralSpanMethod = NycthemeralSpanMethod.fixed
    lighting: LightingMethod = LightingMethod.fixed
    target: str | None = None

    @field_validator("span", mode="before")
    @classmethod
    def parse_span(cls, value):
        if isinstance(value, int):
            return NycthemeralSpanMethod(value)
        return safe_enum_from_name(NycthemeralSpanMethod, value)

    @field_validator("lighting", mode="before")
    @classmethod
    def parse_lighting(cls, value):
        if isinstance(value, int):
            return LightingMethod(value)
        return safe_enum_from_name(LightingMethod, value)


SkyConfig = NycthemeralCycleConfig


def _format_parameter_name(value: Any) -> Any:
    if isinstance(value, str):
        value = value.lower()
        value = value.replace(" ", "_")
    return value


EnvironmentParameter = Annotated[
    str,
    BeforeValidator(_format_parameter_name),
    StringConstraints(
        pattern=r"^[a-z][a-z0-9_]*$",
        min_length=2,
        max_length=PARAMETER_NAME_MAX_LENGTH,
    ),
]
"""The name of a climate or a weather parameter.

Only the format is checked. Whether an ecosystem can sense and act on it is for 
Gaia to define.


"""


ClimateParameter: TypeAlias = EnvironmentParameter
"""Climate parameters that can be controlled by Gaia ecosystem subroutines.
Climate parameters allow to control the environment of a Gaia ecosystem on
the long-term scale.
    
Used by Gaia and Ouranos.
"""


class AnonymousClimateConfigDict(TypedDict):
    """Cf. related BaseModel."""
    day: float
    night: float
    hysteresis: NotRequired[float]
    alarm: NotRequired[float | None]
    linked_actuator_group_decrease: NotRequired[DefaultableField]
    linked_actuator_group_increase: NotRequired[DefaultableField]
    linked_sensor_group: NotRequired[DefaultableField]
    linked_measure: NotRequired[DefaultValue | str]


_AnonymousClimateConfigDictT = TypeVar(
    "_AnonymousClimateConfigDictT",
    bound=AnonymousClimateConfigDict, default=AnonymousClimateConfigDict, covariant=True,
)


class AnonymousClimateConfig(BaseModel[_AnonymousClimateConfigDictT]):
    """Configuration for controlling one climatic parameter.

    Used by Gaia in the ecosystems configuration file.

    Rem: AnonymousClimateConfig does not store the parameter name and should
    only be used when its named is linked to the config (for ex: in a dict)

    linked_actuator_group_increase and linked_actuator_group_decrease are the
    groups of the actuators used to raise and to lower the parameter. `DEFAULT`
    means the default group Gaia has for this parameter and direction, if any,
    and `None` no actuator, in which case the parameter is not regulated in this
    direction.

    linked_sensor_group is the group of the sensors regulating the parameter.
    `DEFAULT` means any sensor taking the linked measure, and `None` no sensor,
    in which case the parameter is not regulated.
    """
    day: float
    night: float
    hysteresis: float = 0.0
    alarm: float | None = None
    linked_actuator_group_decrease: DefaultableField = DEFAULT
    linked_actuator_group_increase: DefaultableField = DEFAULT
    linked_sensor_group: DefaultableField = DEFAULT
    linked_measure: DefaultValue | str = DEFAULT

    @model_validator(mode="before")
    @classmethod
    def flatten_linked_actuators(cls, data: Any) -> Any:
        # Legacy format: `linked_actuators: {increase: ..., decrease: ...}`
        if isinstance(data, dict) and "linked_actuators" in data:
            data = dict(data)  # don't mutate the caller's dict
            couple = data.pop("linked_actuators") or {}
            for direction in ("increase", "decrease"):
                if direction in couple:
                    key = f"linked_actuator_group_{direction}"
                    if key in data:
                        raise ValueError(f"Got both 'linked_actuators' and '{key}'")
                    data[key] = couple[direction]
        return data

    @field_validator("linked_measure", mode="before")
    @classmethod
    def parse_linked_measure(cls, value):
        if value is None:
            return DEFAULT
        return value


class ClimateConfigDict(AnonymousClimateConfigDict):
    """Cf. related BaseModel."""
    parameter: ClimateParameter


class ClimateConfig(AnonymousClimateConfig[ClimateConfigDict]):
    """Configuration info for a single climate parameter.

    Used by Ouranos.
    """
    parameter: ClimateParameter


WeatherParameter: TypeAlias = EnvironmentParameter
"""Weather parameters that can be controlled by Gaia ecosystem subroutines.

Weather parameters allow to control the environment of a Gaia ecosystem on
the short-term scale. They are typically used to simulate short-term
disturbing events.

Used by Gaia and Ouranos.
"""


class AnonymousWeatherConfigDict(TypedDict):
    """Cf. related BaseModel."""
    pattern: str
    duration: float
    level: NotRequired[float]
    linked_actuator_group: NotRequired[DefaultableField]


_AnonymousWeatherConfigDictT = TypeVar(
    "_AnonymousWeatherConfigDictT",
    bound=AnonymousWeatherConfigDict, default=AnonymousWeatherConfigDict, covariant=True,
)


class AnonymousWeatherConfig(BaseModel[_AnonymousWeatherConfigDictT]):
    """Configuration for controlling one weather parameter.

    Used by Gaia in the ecosystems configuration file.

    Rem: AnonymousWeatherConfig does not store the parameter name and should
    only be used when its named is linked to the config (for ex: in a dict)

    pattern is a Cron-like string
    """
    pattern: str = Field(pattern=r"^(((\d+,)+\d+|(\d+(\/|-)\d+)|\d+|\*(\/\d+)?) ?){5}$")
    duration: float = Field(gt=0.0)
    level: float = Field(default=100.0, ge=0.0, le=100.0)
    linked_actuator_group: DefaultableField = DEFAULT

    @model_validator(mode="before")
    @classmethod
    def rename_linked_actuator(cls, data: Any) -> Any:
        # Legacy format: `linked_actuator: ...`, where None meant "default"
        if isinstance(data, dict) and "linked_actuator" in data:
            if "linked_actuator_group" in data:
                raise ValueError("Got both 'linked_actuator' and 'linked_actuator_group'")
            data = dict(data)  # don't mutate the caller's dict
            linked_actuator = data.pop("linked_actuator")
            data["linked_actuator_group"] = DEFAULT if linked_actuator is None else linked_actuator
        return data


class WeatherConfigDict(AnonymousWeatherConfigDict):
    """Cf. related BaseModel."""
    parameter: WeatherParameter


class WeatherConfig(AnonymousWeatherConfig[WeatherConfigDict]):
    """Configuration info for a single weather parameter.

    Used by Ouranos.
    """
    parameter: WeatherParameter


# Hardware
class HardwareLevel(StrEnum):
    """Level at which the hardware operates."""
    ecosystem = "ecosystem"
    environment = "environment"
    plants = "plants"


class HardwareType(IntFlag):
    """Types of hardware possible"""
    sensor = auto()
    light = auto()
    heater = auto()
    cooler = auto()
    humidifier = auto()
    dehumidifier = auto()
    fan = auto()
    camera = auto()
    actuator = light | heater | cooler | humidifier | dehumidifier | fan
    temperature_actuator = heater | cooler
    humidity_actuator = humidifier | dehumidifier
    climate_actuator = temperature_actuator | humidity_actuator


class MeasureDict(TypedDict):
    name: str
    unit: str | None


class Measure(BaseModel[MeasureDict]):
    name: str
    unit: str | None = None


class SerializableMeasure(Measure):
    @model_serializer
    def serialize_model(self) -> str:
        return f"{self.name}|{self.unit if self.unit is not None else ''}"


class AnonymousHardwareConfigDict(TypedDict):
    """Cf. related BaseModel."""
    name: str
    active: NotRequired[bool]
    address: str
    type: HardwareType
    level: HardwareLevel
    groups: NotRequired[list[str]]
    model: str
    measures: NotRequired[list[MeasureDict]]
    plants: NotRequired[list[str]]
    multiplexer_model: NotRequired[str | None]


_AnonymousHardwareConfigDictT = TypeVar(
    "_AnonymousHardwareConfigDictT",
    bound=AnonymousHardwareConfigDict, default=AnonymousHardwareConfigDict, covariant=True,
)


class AnonymousHardwareConfig(BaseModel[_AnonymousHardwareConfigDictT]):
    """Configuration info for a single unidentified piece of hardware.

    Used by Gaia in the ecosystems configuration file.

    Rem: HardwareConfig does not store the hardware uid and should only be used
    when its id is linked to the config (for ex: in a dict)
    """
    name: str
    active: bool = True
    address: str
    type: HardwareType
    level: HardwareLevel
    groups: list[str] = Field(default_factory=lambda data: [data["type"].name])
    model: str
    measures: list[Measure] = Field(default_factory=list, validation_alias="measure")
    plants: list[str] = Field(default_factory=list, validation_alias="plant")
    multiplexer_model: str | None = Field(default=None, validation_alias="multiplexer")

    @field_validator("type", mode="before")
    @classmethod
    def parse_type(cls, value):
        if isinstance(value, int):
            return HardwareType(value)
        return safe_enum_from_name(HardwareType, value)

    @field_validator("level", mode="before")
    @classmethod
    def parse_level(cls, value):
        return safe_enum_from_name(HardwareLevel, value)

    @field_validator("groups", mode="before")
    @classmethod
    def parse_groups(cls, value: str | list[str]):
        if value is None:
            raise PydanticUseDefault
        if isinstance(value, str):
            return [value]
        elif isinstance(value, (Sequence, set)):
            rv = [*{*value}]
            rv.sort()
            return rv
        else:
            raise ValueError(f"Value of type {type(value)} is not supported")

    @field_serializer("groups")
    def serialize_groups(self, value: list[str]):
        rv = [*{*value}]
        rv.sort()
        return rv

    @field_validator("measures", mode="before")
    @classmethod
    def parse_measures(cls, value: str | list[str] | list[dict[str, str | None]] | None):
        if value is None:
            raise PydanticUseDefault
        if isinstance(value, str):
            value = [value]
        rv = []
        for v in value:
            if isinstance(v, str):
                v_split = v.split("|")
                name = v_split[0]
                unit = v_split[1] if len(v_split) > 1 else None
                rv.append({"name": name, "unit": unit})
            else:
                rv.append(v)
        return rv

    @field_validator("plants", mode="before")
    @classmethod
    def parse_plants(cls, value: str | list[str] | None):
        if value is None:
            raise PydanticUseDefault
        if isinstance(value, str):
            return [value]
        elif isinstance(value, (Sequence, set)):
            rv = [*{*value}]
            rv.sort()
            return rv
        else:
            raise ValueError(f"Value of type {type(value)} is not supported")

    @model_serializer(mode="wrap")
    def serialize_model(
            self,
            handler: SerializerFunctionWrapHandler,
            info: SerializationInfo,
    ) -> dict[str, object]:
        serialized  = handler(self)
        if info.exclude_defaults and self.groups == [self.type.name]:
            serialized.pop("groups")
        return serialized


class HardwareConfigDict(AnonymousHardwareConfigDict):
    """Cf. related BaseModel."""
    uid: str


class HardwareConfig(AnonymousHardwareConfig[HardwareConfigDict]):
    """Configuration info for a single piece of hardware.

    Used by Ouranos.
    """
    uid: str


# Plants
class AnonymousPlantConfigDict(TypedDict):
    name: str
    species: NotRequired[str | None]
    sowing_date: NotRequired[datetime | None]
    hardware: NotRequired[list[str]]


_AnonymousPlantConfigDictT = TypeVar(
    "_AnonymousPlantConfigDictT",
    bound=AnonymousPlantConfigDict, default=AnonymousPlantConfigDict, covariant=True,
)


class AnonymousPlantConfig(BaseModel[_AnonymousPlantConfigDictT]):
    name: str
    species: str | None = None
    sowing_date: datetime | None = None
    hardware: list[str] = Field(default_factory=list)

    @field_validator("sowing_date", mode="before")
    @classmethod
    def parse_sowing_date(cls, value: str | datetime | None):
        if isinstance(value, str):
            return datetime.fromisoformat(value)
        return value

    @field_validator("hardware", mode="before")
    @classmethod
    def parse_hardware(cls, value: str | list[str] | None):
        if value is None:
            raise PydanticUseDefault
        if isinstance(value, str):
            return [value]
        return value


class PlantConfigDict(AnonymousPlantConfigDict):
    uid: str


class PlantConfig(AnonymousPlantConfig[PlantConfigDict]):
    uid: str


# Data, records and warnings
class MeasureAverage(NamedTuple):
    """Averaged sensor data for a measure

    :arg measure: the name of the measure taken.
    :arg value: the average value of the measurement taken by all the sensors.
    :arg timestamp: the timestamp of when the measurement was done. If None,
                     the timestamp is the one given by the 'SensorsData'
                     containing this 'MeasureAverage'

    Used by Gaia sensors subroutine and as part of a payload sent between Gaia
    and Ouranos.
    """
    measure: str
    value: float
    timestamp: datetime | None = None


class SensorRecord(NamedTuple):
    """Sensor data for single measurement

    :arg sensor_uid: the uid of the sensor that took the measurement.
    :arg measure: the name of the measure taken.
    :arg value: the value of the sensor's measurement.
    :arg timestamp: the timestamp of when the measurement was done. If None,
                     the timestamp is the one given by the 'SensorsData'
                     containing this 'SensorRecord'

    Used by Gaia sensors subroutine and as part of a payload sent between Gaia
    and Ouranos.
    """
    sensor_uid: str
    measure: str
    value: float
    timestamp: datetime | None = None


class SensorAlarm(NamedTuple):
    """A warning created by Gaia when an ecosystem encounters an issue.

    Used by Gaia and Ouranos.
    """
    sensor_uid: str
    measure: str
    position: Position
    delta: float
    level: WarningLevel


class SensorsDataDict(TypedDict):
    """Cf. related BaseModel."""
    timestamp: datetime | str
    records: list[SensorRecord]
    average: list[MeasureAverage]
    alarms: list[SensorAlarm]


class SensorsData(BaseModel[SensorsDataDict]):
    """A collection of all the sensor measurements for one ecosystem at one time
    point.

    For the detail of the various attributes, see the related models.

    Used by Gaia sensors subroutine and as part of a payload sent between Gaia
    and Ouranos."""
    timestamp: datetime = Field(default_factory=_now)
    records: list[SensorRecord] = Field(default_factory=list)
    average: list[MeasureAverage] = Field(default_factory=list)
    alarms: list[SensorAlarm] = Field(default_factory=list)


HealthRecord = SensorRecord


class HealthDataDict(TypedDict):
    """Cf. related BaseModel."""
    timestamp: datetime | str
    records: list[HealthRecord]


class HealthData(BaseModel[HealthDataDict]):
    """A collection of all the health measurements for one ecosystem at one time
    point.

    For the detail of the various attributes, see the related models.

    Used by Gaia sensors subroutine and as part of a payload sent between Gaia
    and Ouranos."""
    timestamp: datetime = Field(default_factory=_now)
    records: list[HealthRecord] = Field(default_factory=list)


class LightingHoursDict(TypedDict):
    """Cf. related BaseModel."""
    morning_start: time | str
    morning_end: time | None | str
    evening_start: time | None | str
    evening_end: time | str


_LightingHoursDictT = TypeVar(
    "_LightingHoursDictT",
    bound=LightingHoursDict, default=LightingHoursDict, covariant=True,
)


class LightingHours(BaseModel[_LightingHoursDictT]):
    """Information about the lighting hours.

    :arg morning_start: time at which the lighting starts in the morning.
    :arg morning_end: time at which the lighting stops in the morning. If None,
                       evening_start should also be None and lighting will
                       be from 'morning_start' until 'evening_end'.
    :arg evening_start: time at which the lighting starts in the
                         evening/afternoon. If None, morning_end should also be
                         None and lighting will be from 'morning_start' until
                         'evening_end'.
    :arg evening_end: time at which the lighting stops in the evening/afternoon.

    Used by Gaia.

    Rem: Lighting hours depend on 'LightMethod', 'DayConfig' and sunrise and
    sunset data available.
    """
    morning_start: time = time(8)
    morning_end: time | None = None
    evening_start: time | None = None
    evening_end: time = time(20)


class LightDataDict(LightingHoursDict):
    """Cf. related BaseModel."""
    method: LightMethod


class LightData(LightingHours[LightDataDict]):
    """An augmented version of `LightingHours` with the light method added.

    Used by Gaia.
    """
    method: LightMethod = LightMethod.fixed

    @classmethod
    def from_lighting_hours(
            cls,
            lighting_hours: LightingHours,
            method: LightMethod
    ) -> Self:
        return cls(
            morning_start=lighting_hours.morning_start,
            morning_end=lighting_hours.morning_end,
            evening_start=lighting_hours.evening_start,
            evening_end=lighting_hours.evening_end,
            method=method,
        )


class NycthemeralCycleInfoDict(NycthemeralCycleConfigDict, LightingHoursDict):
    """Cf. related BaseModel."""


class NycthemeralCycleInfo(
        LightingHours[NycthemeralCycleInfoDict],
        NycthemeralCycleConfig[NycthemeralCycleInfoDict],
):
    """An augmented version of `NycthemeralCycleConfig` with the `LightingHours`
    added.

    Used by Gaia.
    """


# Actuators data
class ActuatorStateDict(TypedDict):
    """Cf. related BaseModel."""
    active: bool
    status: bool
    level: float | None
    mode: ActuatorMode


class ActuatorState(BaseModel[ActuatorStateDict]):
    """The state of one (type of) actuator.

    Used by Gaia and Ouranos api.
    """
    active: bool = False
    status: bool = False
    level: float | None = None
    mode: ActuatorMode = ActuatorMode.automatic

    @field_validator("mode", mode="before")
    @classmethod
    def parse_mode(cls, value):
        return safe_enum_from_name(ActuatorMode, value)


class ActuatorStateRecord(NamedTuple):
    """Actuator state at a given time.

    :arg type: the hardware type that changed state.
    :arg active: the new actuator activity status.
    :arg mode: the new actuator mode.
    :arg status: the new actuator status.
    :arg timestamp: the timestamp when the status changed.

    Used by Gaia events and as part of a payload sent between Gaia and Ouranos.
    """
    type: HardwareType
    group: str
    active: bool
    mode: ActuatorMode
    status: bool
    level: float | None
    timestamp: datetime


# Places
class Coordinates(NamedTuple):
    latitude: float
    longitude: float


class PlaceDict(TypedDict):
    name: str
    coordinates: Coordinates


class Place(BaseModel[PlaceDict]):
    name: str
    coordinates: Coordinates


# Sun times
class SunTimesDict(TypedDict):
    """Cf. related BaseModel."""
    datestamp: date | None
    astronomical_dawn: time | None
    nautical_dawn: time | None
    civil_dawn: time | None
    sunrise: time | None
    solar_noon: time | None
    sunset: time | None
    civil_dusk: time | None
    nautical_dusk: time | None
    astronomical_dusk: time | None


class SunTimes(LaxBaseModel[SunTimesDict]):
    """Information about sunrise and sunset events for a given place.

    Used by Gaia and Ouranos.
    """
    datestamp: date | None = None
    astronomical_dawn: time | None = None
    nautical_dawn: time | None = None
    civil_dawn: time | None = None
    sunrise: time | None = None
    solar_noon: time | None = None
    sunset: time | None = None
    civil_dusk: time | None = None
    nautical_dusk: time | None = None
    astronomical_dusk: time | None = None

    @property
    def twilight_duration(self) -> timedelta:
        if self.sunrise is not None and self.civil_dawn is not None:
            return (
                    datetime.combine(date.today(), self.sunrise, tzinfo=timezone.utc)
                    - datetime.combine(date.today(), self.civil_dawn, tzinfo=timezone.utc)
            )
        return timedelta(0)
