# Changelog

---

## Unreleased

### Added
- `ActuatorMode.scheduled`, for the actuators in use by the weather or the health subroutine.
  The order of precedence is `manual` > `scheduled` > `automatic` (#64)
- `linked_sensor_group` field in `{Anonymous}ClimateConfig`: the group of the sensors
  regulating the parameter. `DEFAULT` (the default) means any sensor taking the linked
  measure, and `None` no sensor (#65)

---

## 0.15.0 — 2026-12-26

### Added
- `gv.DEFAULT` sentinel, meaning "use the default value". It is serialized as `<DEFAULT>` in
  JSON, and this token is parsed back to `gv.DEFAULT` (#59)

### Changed
- **`ClimateConfig.linked_actuators` is flattened** into `linked_actuator_group_increase` and
  `linked_actuator_group_decrease`, and **`WeatherConfig.linked_actuator` is renamed**
  `linked_actuator_group`. Each one takes a group name, `None` for no actuator, or `DEFAULT`
  (the default) for the parameter's default group. The old keys are still accepted as input,
  a weather `linked_actuator: None` becoming `DEFAULT` (#60)
- `ClimateConfig.linked_measure` defaults to `DEFAULT` rather than `None`. A `None` is still
  accepted, and becomes `DEFAULT` (#61, #62)
- **"No data" and "missing value" are now PEP 661 sentinels**, to be checked by identity:
  `gv.empty` is renamed `gv.EMPTY`, and `gv.missing` is replaced by `gv.MISSING`, which is
  `pydantic`'s own sentinel (#58)

### Removed
- `Empty`, `MissingValue`, `is_empty()` and `is_missing()`, superseded by the sentinels (#58)
- `ActuatorCouple` and `ActuatorCoupleDict` (#60)

### Fixed
- Spaces in climate and weather parameter names are now replaced by underscores, as intended
  since 0.13.0, instead of having the name refused (#63)

### Development
- `typing_extensions` 4.16 or later is now required (#58)

---

## 0.14.0 — 2026-12-03

### Changed
- `pydantic` bumped to 2.14, which is now the only minor version supported (#55)
- Models that are subclassed are now generic over their `TypedDict`, so type checkers resolve
  the inherited fields and the type of `model_dump()` in their subclasses.
  `typing_extensions` becomes an explicit dependency (#56)

### Development
- `ty` and `ruff` added to the GitHub Actions workflows (#56)

---

## 0.13.1 — 2026-11-30

### Changed
- `TurnActuatorPayload`'s `group` field is now required, and its `actuator` one optional (#53)

---

## 0.13.0 — 2026-11-15

### Changed
- **`ClimateParameter` and `WeatherParameter` are no longer enums** but aliases of
  `EnvironmentParameter`, a `str` of which only the format is checked: 2 to 24 lowercase
  letters, digits and `_`, starting with a letter. Which parameters an ecosystem supports is
  now for Gaia to define (#50)
- The base module is split into `models` and `payloads`. Everything remains available from
  `gaia_validators` (#51)

---

## 0.12.0 — 2026-11-02

### Changed
- `ChaosConfig.intensity` is now limited to 1.0, and `duration` is at least (and defaults to)
  1 day (#47)
- The project is now under the MIT License (#48)

---

## 0.11.3 — 2026-09-06

### Changed
- `SerializableImage.deserialize()` and `SerializableImagePayload.deserialize()` also accept
  a `bytearray` (#44)

### Development
- Test that `ManagementConfig` and `ManagementFlags` remain in sync (#45)

---

## 0.11.2 — 2026-09-05

### Fixed
- `PlacesPayloadDict`'s `data` is typed as a `list[PlaceDict]`, like the other payload
  dicts (#42)

---

## 0.11.1 — 2026-08-13

### Fixed
- Computation error in `get_sun_times()`: the hour angle, hence the sun times, was wrong as
  the latitude was multiplied by the sun declination inside the sine (#40)

---

## 0.11.0 — 2026-07-19

### Added
- Contract version shared between Gaia and Ouranos at registration:
  `EnginePayload.contract_version` and the `EngineRegistrationAck` payload (#38)

---

## 0.10.0 — 2026-03-06

### Added
- `is_empty()` and `is_missing()`, for type narrowing (#32, #34)

### Changed
- `BaseModel` is now generic and `model_dump()` is typed for all the models: `{Model}Dict` is
  the type of `{Model}.model_dump()` (#28, #29)
- `CrudPayload.data` renamed `CrudPayload.kwargs` (#35)
- `TypedDict` value types narrowed down to what the models really output (#30, #31, #33)

### Removed
- `__all__`, which was not kept up to date (#22)

### Fixed
- `to_anonymous()` no longer mutates its input (#24)
- `TimeWindow` properly uses the UTC timezone when parsing times (#25)
- `SerializableImage.compute_mse()` properly compares to the other image (#27)
- Missing `@classmethod` on field validators (#26), `ActuatorCouple.__iter__()` type hint
  (#36) and docstrings of the buffered actuator payloads (#23)

---

## 0.9.1 — 2026-01-11

### Added
- `to_identified()` and `to_anonymous()` utility functions, to convert configs while keeping
  them typed (#20)

---

## 0.9.0 — 2025-12-29

### Added
- `WeatherConfig` and its related models, and `weather` as a management (#5, #6)
- `ActuatorCouple`, and the `linked_actuators` and `linked_measure` fields in
  `ClimateConfig` (#3, #4)
- `groups` field in `HardwareConfig`, defaulting to the hardware type (#11, #12)
- `active` field in `HardwareConfig` (#10)
- `group` field in `ActuatorStateRecord` and `TurnActuatorPayload`, and `level` field in
  `TurnActuatorPayload` (#14)
- `generate_json_schemas()`, to generate the schemas of the models involved in the
  communications between Gaia and Ouranos (#9)

### Changed
- Stricter validation: range of the numeric fields of `ChaosConfig`, `WeatherConfig` and
  `TurnActuatorPayload` (#17), and format of `WeatherConfig.pattern` (#18)
- `Empty` is now a singleton (#8)
- `ManagementConfig` made uniform with `ManagementFlags` (#7)
- `HardwareConfig` validation simplified (#13), and optional keys marked as such in the
  config dicts (#15)

### Removed
- `EnvironmentConfig`, its payload and their related dicts, an implementation detail of Gaia

### Development
- First tests, on climate, hardware and weather config validation, with their GitHub Actions
  workflow (#16)

---

## 0.8.0 — 2025-08-04

### Added
- `PlantConfig` and its related models and typed dicts
- `image` extra, with the dependencies required by the `image` module
- `Anonymous{Hardware,Plant}ConfigDict` accept `MissingValue`, for partial updates

### Changed
- Python 3.9 and 3.10 support dropped

### Fixed
- Redundant checks in `safe_enum_from_name()` and `safe_enum_from_value()`

### Development
- `mypy` used on the whole code base

---

## 0.7.0 — 2025-07-06

### Added
- `EnginePingPayload` and `EcosystemPingData`, for the ping sent by Gaia to Ouranos
- `NycthemeralCycleInfo`, which merges `NycthemeralCycleConfig` and `LightingHours`
- `MissingValue`, a singleton sentinel to mark missing values
- `HardwareLevel.ecosystem`
- `ActuatorModePayload.auto`, an alias of `ActuatorModePayload.automatic`
- Images can be resized by a given ratio

### Changed
- `EnvironmentConfigPayload` is superseded by the more focused `ChaosParametersPayload`,
  `NycthemeralCycleConfigPayload` and `ClimateConfigPayload`

---

## 0.6.0 — 2024-11-20

### Added
- `SerializableImage.compress()`, and `SerializableImage.format` to store the compression used
- `BufferedHealthRecordPayload`
- `datestamp` field in `SunTimes`

### Changed
- **Serialization order of `SerializableImage` changed**, and its format is now included.
  Images serialized by previous versions can't be read
- `SerializableImage` and `SerializableImagePayload` serialization made faster
- `HealthRecord` is now an alias of `SensorRecord`
- More checks in `SerializableImage.apply_rgb_formula()`

### Fixed
- Images whose data contained the separation characters could not be deserialized

---

## 0.5.0 — 2024-11-09

### Added
- Sensor alarm models, to send alarms from Gaia to Ouranos
- `ActuatorStateRecord` and the models to transfer buffered actuator records
- `HealthData` and its payload
- `PeriodOfDay` enum
- `utils` module, for the functions common to Gaia and Ouranos, starting with
  `get_sun_times()`
- `empty`, the instance of `Empty` to use in `is` comparisons
- `SerializableImage` utility methods, among which `apply_rgb_formula()`

### Changed
- `image` module overhauled: `SerializableImage` is based on a `numpy` array, and uses
  `opencv` rather than `PIL`
- Nycthemeral (day/night) parameters separated from the lighting ones, with
  `NycthemeralSpanMethod` and `NycthemeralCycleConfig`
- `HealthRecord` made closer to `SensorRecord`
- **`ManagementFlags` values changed**: managements with dependencies are now separated from
  the basal ones, and have an `{...}_enabled` flag which includes what they depend on
- `pydantic` version requirement loosened to any 2.x from 2.4

### Removed
- `ActuatorsData`, which made adding actuators difficult
- The `*Names` `Literal`s, replaced by enums

---

## 0.4.0 — 2024-04-03

### Added
- `TimeWindow`, `ChaosParameters` and its payload
- `Coordinates`, `Place` and `PlacesPayload`
- `target` field in `SkyConfig`, the place whose lighting is mimicked
- `LightData.from_lighting_hours()`
- `climate_actuator` hardware type, and `fan` in `ActuatorsData`

### Changed
- **`sunrise_begin` and `sunrise_end` renamed `civil_dawn` and `civil_dusk`**
- `HardwareConfig.measures` is now a list of `Measure`, with a name and a unit
- `HardwareType` can be parsed from its value or its name

### Fixed
- Measures and plants given as strings are correctly parsed in `AnonymousHardwareConfig`
- `OverflowError` on 32-bit Python when parsing a time

---

## 0.3.0 — 2024-01-18

### Added
- `fan` and `camera` hardware types
- `level` field in `ActuatorState`, for the PWM level

### Changed
- `HardwareType` is now an `IntFlag`
- `SunTimes` adapted to the web API its data comes from
- `pydantic` 2.4 required: the pydantic v1 compatibility patch is no longer needed

---

## 0.2.1 — 2023-09-07

### Added
- Models to transfer images, with methods to save and open them
- Models to transfer buffered sensor data, replacing `SynchronisationPayload`
- `AnonymousHardwareConfig`: a `HardwareConfig` without its uid
- Compatibility patch for pydantic v1, as v2 can't be installed on the Raspberry Pi Zero

### Changed
- `SensorRecord` is now a `NamedTuple` which includes the measure; the former `MeasureRecord`
  becomes `MeasureAverage`
- `CrudResult` renamed `RequestResult`
- Python 3.9 is supported
- Docstrings added to all the enums and models

---

## 0.2.0 — 2023-07-13

### Added
- CRUD enums and models: `CrudPayload`, identified by a uuid, and `CrudResult` (#1, #2)
- `SynchronisationPayload`, to synchronise sensor data between Gaia and Ouranos (#1)
- `DayConfigDict`
- `__all__`, to avoid side imports with `import *`

### Changed
- **`pydantic` upgraded to v2**
- Enums are now `StrEnum`s

### Removed
- Actuator specific data from `LightData`

---

## 0.1.2 — 2023-06-12

### Added
- `TurnActuatorPayload` and the `ActuatorModePayload` enum
- `ActuatorState`, `ActuatorsData` and its payload

### Changed
- Sensor and environmental parameter values are all `float`s
- Models can be created from objects (`orm_mode`)

---

## 0.1.1 — 2023-05-08

### Added
- `ActuatorStatus` enum
- `multiplexer_model` field in `HardwareConfig`

### Changed
- Configs, data and payloads are now validated by pydantic models
- Ecosystem payloads separated from the engine ones, used for registration
- `LightMode` renamed `ActuatorMode`
- `HardwareConfig` uses `measures` and `plants`, the singular forms being aliases

---

## 0.1.0 — 2023-03-18

Initial version: the data types shared between Gaia and Ouranos.
