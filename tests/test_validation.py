from typing import Any
from unittest import TestCase

from pydantic_core import ValidationError

import gaia_validators as gv


class TestManagement(TestCase):
    def test_flags_config_sync(self):
        management_config_dict = gv.ManagementConfig().model_dump()

        for management in gv.ManagementFlags:
            assert management.name in management_config_dict

        for management in management_config_dict.keys():
            assert gv.ManagementFlags[management]


class TestHardware(TestCase):
    def _get_hardware_cfg(self) -> gv.HardwareConfigDict:
        return {
            "uid": "super_uid",
            "name": "test",
            "active": False,
            "address": "address",
            "type": "actuator",
            "level": "ecosystem",
            "groups": ["riser", "actuator"],
            "model": "super_actuator",
            "measures": ["temperature|°C"],
            "plants": ["baobab", "adenium"],
            "multiplexer_model": "super_multiplexer",
        }

    def test_base(self):
        hardware = gv.HardwareConfig(**self._get_hardware_cfg())

        self.assertEqual(hardware.uid, "super_uid")
        self.assertEqual(hardware.name, "test")
        self.assertEqual(hardware.active, False)
        self.assertEqual(hardware.address, "address")
        self.assertIs(hardware.type, gv.HardwareType.actuator)
        self.assertIs(hardware.level, gv.HardwareLevel.ecosystem)
        self.assertEqual(hardware.groups, ["actuator", "riser"])  # Ordered alphabetically
        self.assertEqual(hardware.model, "super_actuator")
        self.assertEqual(hardware.measures, [gv.Measure(name="temperature", unit="°C")])
        self.assertEqual(hardware.plants, ["adenium", "baobab"])  # Ordered alphabetically
        self.assertEqual(hardware.multiplexer_model, "super_multiplexer")

    def test_nones(self):
        hardware_cfg = self._get_hardware_cfg()

        hardware_cfg["groups"] = None
        hardware_cfg["measures"] = None
        hardware_cfg["plants"] = None
        hardware_cfg["multiplexer_model"] = None

        hardware = gv.HardwareConfig(**hardware_cfg)

        self.assertEqual(hardware.groups, ["actuator"])
        self.assertEqual(hardware.measures, [])
        self.assertEqual(hardware.plants, [])
        self.assertEqual(hardware.multiplexer_model, None)

    def test_missing_values(self):
        hardware_cfg = self._get_hardware_cfg()
        hardware_cfg.pop("active")
        hardware_cfg.pop("groups")
        hardware_cfg.pop("measures")
        hardware_cfg.pop("plants")
        hardware_cfg.pop("multiplexer_model")

        hardware = gv.HardwareConfig(**hardware_cfg)

        self.assertIs(hardware.active, True)
        self.assertEqual(hardware.groups, ["actuator"])
        self.assertEqual(hardware.measures, [])
        self.assertEqual(hardware.plants, [])
        self.assertEqual(hardware.multiplexer_model, None)


class TestClimate(TestCase):
    def _get_climate_cfg(self) -> gv.ClimateConfigDict:
        return {
            "parameter": "temperature",
            "day": 25.0,
            "night": 20.0,
            "hysteresis": 2.0,
            "alarm": 5.0,
            "linked_actuator_group_decrease": "decrease_uid",
            "linked_actuator_group_increase": "increase_uid",
            "linked_measure": "°C",
        }

    def test_base(self):
        climate = gv.ClimateConfig(**self._get_climate_cfg())

        self.assertEqual(climate.parameter, "temperature")
        self.assertIs(type(climate.parameter), str)
        self.assertEqual(climate.day, 25.0)
        self.assertEqual(climate.night, 20.0)
        self.assertEqual(climate.hysteresis, 2.0)
        self.assertEqual(climate.alarm, 5.0)
        self.assertEqual(climate.linked_actuator_group_decrease, "decrease_uid")
        self.assertEqual(climate.linked_actuator_group_increase, "increase_uid")
        self.assertEqual(climate.linked_measure, "°C")

    def test_missing_values(self):
        climate_cfg = self._get_climate_cfg()
        climate_cfg.pop("hysteresis")
        climate_cfg.pop("alarm")
        climate_cfg.pop("linked_actuator_group_decrease")
        climate_cfg.pop("linked_measure")

        climate = gv.ClimateConfig(**climate_cfg)

        self.assertEqual(climate.hysteresis, 0.0)
        self.assertEqual(climate.alarm, None)
        self.assertEqual(climate.linked_actuator_group_decrease, gv.DEFAULT)
        self.assertEqual(climate.linked_actuator_group_increase, "increase_uid")  # independent of decrease
        self.assertEqual(climate.linked_measure, gv.DEFAULT)

    def test_legacy_linked_actuators(self):
        climate_cfg = self._get_climate_cfg()
        climate_cfg.pop("linked_actuator_group_decrease")
        climate_cfg.pop("linked_actuator_group_increase")

        # The old nested couple is flattened, a None inside it still means "no group"
        climate_cfg["linked_actuators"] = {"increase": "heater", "decrease": None}
        climate = gv.ClimateConfig.model_validate(climate_cfg)
        self.assertEqual(climate.linked_actuator_group_increase, "heater")
        self.assertEqual(climate.linked_actuator_group_decrease, None)
        self.assertNotIn("linked_actuators", climate.model_dump())

        # A direction missing from the couple gets the default group
        climate_cfg["linked_actuators"] = {"decrease": "fan"}
        climate = gv.ClimateConfig.model_validate(climate_cfg)
        self.assertEqual(climate.linked_actuator_group_increase, gv.DEFAULT)
        self.assertEqual(climate.linked_actuator_group_decrease, "fan")

        # A None couple used to mean "default groups", not "no group"
        climate_cfg["linked_actuators"] = None
        climate = gv.ClimateConfig.model_validate(climate_cfg)
        self.assertEqual(climate.linked_actuator_group_increase, gv.DEFAULT)
        self.assertEqual(climate.linked_actuator_group_decrease, gv.DEFAULT)

        # Both formats for the same direction are ambiguous
        climate_cfg["linked_actuators"] = {"increase": "heater"}
        climate_cfg["linked_actuator_group_increase"] = "heater"
        with self.assertRaises(ValidationError):
            gv.ClimateConfig.model_validate(climate_cfg)

    def test_parameter_name(self):
        climate_cfg = self._get_climate_cfg()

        # Climate parameters can now be any str
        climate_cfg["parameter"] = "water_temperature"
        self.assertEqual(gv.ClimateConfig(**climate_cfg).parameter, "water_temperature")

        # Names are lowercased, so "pH" and "ph" are the same parameter
        climate_cfg["parameter"] = "pH"
        self.assertEqual(gv.ClimateConfig(**climate_cfg).parameter, "ph")

        # Spaces are replaced by underscores
        climate_cfg["parameter"] = "water temperature"
        self.assertEqual(gv.ClimateConfig(**climate_cfg).parameter, "water_temperature")

        too_long = "a" * (gv.PARAMETER_NAME_MAX_LENGTH + 1)
        too_short = "a"
        for invalid_name in ("", "water-temperature", "2nd_probe", "_ph", too_short, too_long):
            climate_cfg["parameter"] = invalid_name
            with self.assertRaises(ValidationError, msg=invalid_name):
                gv.ClimateConfig(**climate_cfg)

        climate_cfg["parameter"] = "a" * gv.PARAMETER_NAME_MAX_LENGTH
        gv.ClimateConfig(**climate_cfg)


class TestWeather(TestCase):
    def _get_weather_cfg(self) -> gv.WeatherConfigDict:
        return {
            "parameter": "rain",
            "pattern": "* * * * *",
            "duration": 300.0,
            "level": 75.0,
            "linked_actuator_group": "increase_uid",
        }

    def test_base(self):
        weather = gv.WeatherConfig(**self._get_weather_cfg())

        self.assertEqual(weather.parameter, "rain")
        self.assertIs(type(weather.parameter), str)
        self.assertEqual(weather.pattern, "* * * * *")
        self.assertEqual(weather.duration, 300.0)
        self.assertEqual(weather.level, 75.0)
        self.assertEqual(weather.linked_actuator_group, "increase_uid")

    def test_missing_values(self):
        weather_cfg = self._get_weather_cfg()

        weather_cfg.pop("level")
        weather_cfg.pop("linked_actuator_group")

        weather = gv.WeatherConfig(**weather_cfg)

        self.assertEqual(weather.level, 100.0)
        self.assertEqual(weather.linked_actuator_group, gv.DEFAULT)

    def test_legacy_linked_actuator(self):
        weather_cfg = self._get_weather_cfg()
        weather_cfg.pop("linked_actuator_group")

        # The old key is renamed
        weather_cfg["linked_actuator"] = "fan"
        weather = gv.WeatherConfig.model_validate(weather_cfg)
        self.assertEqual(weather.linked_actuator_group, "fan")
        self.assertNotIn("linked_actuator", weather.model_dump())

        # An old None meant "default group", while a new None means "no group"
        weather_cfg["linked_actuator"] = None
        weather = gv.WeatherConfig.model_validate(weather_cfg)
        self.assertEqual(weather.linked_actuator_group, gv.DEFAULT)

        # Both keys are ambiguous
        weather_cfg["linked_actuator"] = "fan"
        weather_cfg["linked_actuator_group"] = "fan"
        with self.assertRaises(ValidationError):
            gv.WeatherConfig.model_validate(weather_cfg)

    def test_regex(self):
        weather_cfg = self._get_weather_cfg()

        # The 5 groups are checked with the same rules
        weather_cfg["pattern"] = "*/8 * * * *"
        gv.WeatherConfig(**weather_cfg)

        weather_cfg["pattern"] = "* 1,2,3,5,8,13,21 * * *"
        gv.WeatherConfig(**weather_cfg)

        weather_cfg["pattern"] = "* * 2-4 * *"
        gv.WeatherConfig(**weather_cfg)

        weather_cfg["pattern"] = "*-8 * * * *"
        with self.assertRaises(ValidationError):
            gv.WeatherConfig(**weather_cfg)

    def test_parameter_name(self):
        weather_cfg = self._get_weather_cfg()

        # Weather parameters can now be any str
        weather_cfg["parameter"] = "Feeding"
        self.assertEqual(gv.WeatherConfig(**weather_cfg).parameter, "feeding")

        # Spaces are replaced by underscores
        weather_cfg["parameter"] = "wind gust"
        self.assertEqual(gv.WeatherConfig(**weather_cfg).parameter, "wind_gust")

        weather_cfg["parameter"] = "wind-gust"
        with self.assertRaises(ValidationError):
            gv.WeatherConfig(**weather_cfg)


class TestClamps(TestCase):
    def test_chaos(self):
        with self.assertRaises(ValidationError):
            gv.ChaosConfig(
                frequency=-1,
            )

        with self.assertRaises(ValidationError):
            gv.ChaosConfig(
                duration=-1,
            )

        with self.assertRaises(ValidationError):
            gv.ChaosConfig(
                intensity=-1.0,
            )

    def test_turn_actuator(self):
        # Valid baseline: the failures below must come from the bad field only
        gv.TurnActuatorPayload(
            ecosystem_uid="ecosystem_uid",
            actuator="actuator",
            group="group",
        )

        with self.assertRaises(ValidationError):
            gv.TurnActuatorPayload(
                ecosystem_uid="ecosystem_uid",
                actuator="actuator",
                group="group",
                level=-1.0,
            )

        with self.assertRaises(ValidationError):
            gv.TurnActuatorPayload(
                ecosystem_uid="ecosystem_uid",
                actuator="actuator",
                group="group",
                level=101.0,
            )

        with self.assertRaises(ValidationError):
            gv.TurnActuatorPayload(
                ecosystem_uid="ecosystem_uid",
                actuator="actuator",
                group="group",
                countdown=-1.0,
            )

    def test_weather(self):
        with self.assertRaises(ValidationError):
            gv.WeatherConfig(
                parameter="rain",
                pattern="* * * * *",
                duration=0.0,
            )

        with self.assertRaises(ValidationError):
            gv.WeatherConfig(
                parameter="rain",
                pattern="* * * * *",
                duration=1,
                level=-1.0,
            )

        with self.assertRaises(ValidationError):
            gv.WeatherConfig(
                parameter="rain",
                pattern="* * * * *",
                duration=1,
                level=101.0,
            )
