"""Every setting a scenario or site file can hold: its meaning, unit, default, limits and source.

Built by task rp3-2, then owned by the coordinator. The setup page (`rf-prop ui`, task rp3-3) is
built from this list, and `rf-prop params` prints it. The loaders stay the authority on what a file
may contain; tests/test_parameters.py fails when this list and the loaders disagree.

- PARAMETERS has one Parameter per setting. `path` is the setting's dotted path inside its own
  file, with [] for "each item of this list": `transmitters[].cover.canopy_height_m`. `file` says
  which file, "scenario" or "site". Both files have a `name`, so a setting is identified by
  (file, path) together.
- SECTIONS has one Section per mapping, or list of mappings, that holds settings: whether the
  file must have it, and which true/false settings must be on for it to have any effect.

Every value here is a copy for people to read. No model reads this module, so changing a number
here changes no result.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, fields
from typing import Any

from .scenario import (
    ELEVATION_TYPES,
    IMAGERY_TYPES,
    PATTERN_NAMES,
    SURFACE_KINDS,
    TERRAIN_MODELS,
    VERTICAL_DATUMS,
)
from .tworay import GROUND_TYPES
from .types import CLUTTER_CLASSES

KINDS = ("number", "integer", "text", "choice", "switch", "list", "file path")

# What `source` may say about where a setting's value comes from.
SOURCES = {
    "standard": "a published model or ITU recommendation fixes it",
    "fitted": "fitted to field data; the detail names the fit",
    "chosen": "picked by the project, not fitted",
    "user": "yours to set: it describes your site, equipment or run",
    "unknown": "no good value exists yet",
}

# In the order a page or table shows them. Each group's settings all come from one file.
GROUPS = (
    "Scenario",
    "Transmitters",
    "Polarization",
    "Cover over the transmitter",
    "Receiver and antenna",
    "Propagation",
    "Fading and shadowing",
    "Transmitter pattern",
    "Site and terrain",
    "Elevation data",
    "Ground and air",
    "Clutter on the path",
    "Background pictures",
)

# Name suffix to unit (docs/INTERFACES.md section 1). The longest matching suffix wins. The last
# three are used by keys the loaders accept but are not in section 1's table.
UNIT_SUFFIXES = {
    "_m": "m",
    "_deg": "deg",
    "_hz": "Hz",
    "_s": "s",
    "_db": "dB",
    "_dbi": "dBi",
    "_dbm": "dBm",
    "_dbm_per_hz": "dBm/Hz",
    "_pct": "%",
    "_s_per_m": "S/m",
    "_db_per_m": "dB/m",
    "_n_units": "N-units",
    "_n_units_per_km": "N-units/km",
}


@dataclass(frozen=True)
class Section:
    """A mapping in a file, or (path ending in []) a list of mappings, that holds settings.

    required: the enclosing section must have it. switches: paths, in the scenario file, of the
    true/false settings that must all be true for the section to have an effect; empty when
    there is none, and then an optional section takes effect by being present.
    """

    file: str
    path: str
    label: str
    description: str
    required: bool
    switches: tuple[str, ...] = ()

    @property
    def repeats(self) -> bool:
        """True for a list of mappings, one per item."""
        return self.path.endswith("[]")


@dataclass(frozen=True)
class Parameter:
    """One setting.

    kind: one of KINDS. choices: the values a "choice" takes; accepts_file: a file path is
      accepted in place of a choice.
    minimum, maximum: limits, included unless minimum_exclusive or maximum_exclusive.
    advisory: which of "minimum", "maximum" and "choices" the loaders do not enforce;
      limits_note then says what happens outside them.
    special_values: accepted values outside the ordinary numbers, as written in YAML, with meanings.
    default: what the loader uses when the setting is left out. None when it has no fixed default;
      default_note then says what happens, if anything does.
    required: must be given whenever its section is present and on. required_when: a condition,
      in words, for a setting that is required only sometimes.
    source: a key of SOURCES; source_detail: the reference, fit or decision, in words.
    suggested, suggested_range, suggested_source: a value to start from where there is no default,
      the 95% range where a fit gave one, and where they come from.
    has_effect: False for a setting that is read but changes no computed result.
    """

    file: str
    path: str
    group: str
    label: str
    description: str
    kind: str
    source: str
    source_detail: str
    required: bool = False
    required_when: str = ""
    default: Any = None
    default_note: str = ""
    choices: tuple[str, ...] = ()
    accepts_file: bool = False
    minimum: float | None = None
    maximum: float | None = None
    minimum_exclusive: bool = False
    maximum_exclusive: bool = False
    advisory: tuple[str, ...] = ()
    limits_note: str = ""
    special_values: tuple[tuple[str, str], ...] = ()
    suggested: Any = None
    suggested_range: tuple[float, float] | None = None
    suggested_source: str = ""
    has_effect: bool = True

    @property
    def key(self) -> str:
        """The setting's own name, the last part of its path."""
        return self.path.rsplit(".", 1)[-1]

    @property
    def unit(self) -> str:
        """The unit its name's suffix gives; "" for a dimensionless number or a non-number."""
        if self.kind not in ("number", "integer"):
            return ""
        matches = [s for s in UNIT_SUFFIXES if self.key.endswith(s)]
        return UNIT_SUFFIXES[max(matches, key=len)] if matches else ""

    @property
    def section(self) -> str:
        """Path of the Section that holds it; "" at the top of the file."""
        return self.path.rsplit(".", 1)[0] if "." in self.path else ""

    @property
    def switches(self) -> tuple[str, ...]:
        """Paths, in the scenario file, of the true/false settings that must be on for this one to
        have an effect."""
        inherited = section(self.section, self.file).switches if self.section else ()
        return tuple(s for s in inherited if s != self.path)

    def as_dict(self) -> dict:
        """Everything above as plain JSON values."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["special_values"] = dict(self.special_values)
        out.update(key=self.key, unit=self.unit, section=self.section, switches=self.switches)
        return out


SECTIONS: tuple[Section, ...] = (
    Section("scenario", "transmitters[]", "Transmitters", "The transmitters, at least one, each near the ground.", True),
    Section("scenario", "transmitters[].cover", "Cover", "Vegetation over one transmitter. Leave the section out for a transmitter in the open.", False),
    Section("scenario", "transmitters[].clutter", "Clutter at the transmitter (old)", "An older way to describe vegetation at a transmitter. It is still read, but no model uses it; use the cover section.", False),
    Section("scenario", "transmitters[].pattern", "This transmitter's pattern", "One transmitter's own values for the transmitter pattern, in place of the scenario's. It does nothing unless the scenario's transmitter pattern is on.", False,
            ("transmitter_pattern.enabled", "transmitters[].pattern.enabled")),
    Section("scenario", "transmitters[].pattern.measured[]", "Measured pattern", "A measured pattern for one transmitter, used in place of a random one: up to four waves around the compass, added together.", False,
            ("transmitter_pattern.enabled", "transmitters[].pattern.enabled")),
    Section("scenario", "receiver", "Receiver", "The receiver on the airborne platform.", True),
    Section("scenario", "receiver.antenna", "Receiving antenna", "The receiver's antenna and how it is mounted.", True),
    Section("scenario", "propagation", "Propagation", "How the loss between transmitter and receiver is computed. Every setting has a default.", False),
    Section("scenario", "fading", "Fading and shadowing", "Random variation of the signal with the platform's position, added to the median.", False, ("fading.enabled",)),
    Section("scenario", "transmitter_pattern", "Transmitter pattern", "Random variation of the signal with direction from each transmitter, added to the median.", False, ("transmitter_pattern.enabled",)),
    Section("site", "reference", "Reference point", "The site's origin: positions on maps are measured east and north from here.", True),
    Section("site", "bounds", "Bounds", "The rectangle for which elevation data is read, plus about 1 km on every side.", True),
    Section("site", "elevation_sources[]", "Elevation sources", "Every elevation dataset available for the site, at least one.", True),
    Section("site", "ground", "Ground constants", "The ground's electrical properties, given directly instead of a ground type.", False),
    Section("site", "clutter", "Clutter", "One typical vegetation or building height for the whole site, used only when path clutter is on.", False, ("propagation.path_clutter",)),
    Section("site", "refractivity", "Refractivity", "How strongly the air bends radio waves at the site. Without it, the ITU's global reference values are used.", False),
    Section("site", "imagery_sources[]", "Background pictures", "Pictures drawn behind the maps in the viewer. Nothing computed depends on them.", False),
)


# Phrases used by several entries.
_YOURS = "Yours to set."
_NOT_CHECKED = "The loader does not check this limit."
_W41 = (
    "Task w4-1 in uavrt_sim (2026-12-16): fitted to 3,019 pulses from three survey flights at Graythwaite, "
    "Cumbria. An upper bound, because the fit also absorbs direction effects and position errors."
)
_BLEND_SOURCE = (
    "Chosen 2026-12-06, not fitted. How the two models should be joined is an open question, and results beyond "
    "500 m are not validated (contract section 9, gap 8)."
)
_BAND_SOURCE = (
    "Chosen 2026-12-21 (contract section 15), not fitted. The one transmitter with evidence, Cumbria tag B, "
    "showed the effect above 60 degrees and little below; a band of about 55 to 80 degrees would imitate it."
)
_BAND_NOTE = "The top of the band plus the fade-out may not pass 90 degrees, nor the bottom minus it pass -90, and the bottom may not be above the top."
_REFRACTIVITY_NOTE = "The loader does not check this limit; the terrain model stops with an error outside it, the range of the ITU's maps."


def _tx(name: str, *args, group: str = "Transmitters", **kw) -> Parameter:
    return Parameter("scenario", f"transmitters[].{name}", group, *args, **kw)


def _own_pattern(name: str, label: str, description: str, kind: str, source: str, detail: str, **kw) -> Parameter:
    """A transmitter's own value for a setting of the transmitter_pattern section."""
    return _tx(f"pattern.{name}", f"{label}, this transmitter", f"{description} For this transmitter only.", kind, source, detail,
               group="Transmitter pattern", default_note="the value given for the whole scenario", **kw)


PARAMETERS: tuple[Parameter, ...] = (
    # --- scenario file: the run itself ------------------------------------------------------------
    Parameter("scenario", "name", "Scenario", "Scenario name", "A short name for this case. Results are saved in a folder of this name.",
              "text", "user", _YOURS, required=True),
    Parameter("scenario", "seed", "Scenario", "Random seed", "The starting number for every random draw. The same seed gives the same fading and patterns again; another seed gives another equally likely case.",
              "integer", "user", "Yours to set; any whole number from zero up does.", required=True, minimum=0),
    Parameter("scenario", "site", "Scenario", "Site file", "The file describing the place: its terrain, ground and elevation data. A relative path starts from the scenario file's folder.",
              "file path", "user", _YOURS, required=True),
    # --- transmitters -----------------------------------------------------------------------------
    _tx("id", "Name", "A short name for this transmitter, different from every other in the scenario. Its random pattern depends on this name, so renaming it changes the pattern.",
        "text", "user", _YOURS, required=True),
    _tx("lat_deg", "Latitude", "The transmitter's latitude (WGS84), north positive.",
        "number", "user", "Yours to set, from a measured or assumed position.", required=True, minimum=-90, maximum=90,
        advisory=("minimum", "maximum"), limits_note=_NOT_CHECKED + " A position outside the site's elevation data stops the run."),
    _tx("lon_deg", "Longitude", "The transmitter's longitude (WGS84), east positive.",
        "number", "user", "Yours to set, from a measured or assumed position.", required=True, minimum=-180, maximum=180,
        advisory=("minimum", "maximum"), limits_note=_NOT_CHECKED + " A position outside the site's elevation data stops the run."),
    _tx("height_agl_m", "Height above ground", "How high the transmitter is above the ground. Very low transmitters are much weaker, and the model probably makes them weaker than they are because it leaves out the wave that travels along the ground.",
        "number", "user", "Yours to set. The Cumbria example uses 0.05 m, a guess for a tag lying on the ground.", required=True, minimum=0),
    _tx("frequency_hz", "Frequency", "The transmitter's carrier frequency, in hertz: 150 MHz is 150e6.",
        "number", "user", "Yours to set, from the transmitter. The limits are those of ITU-R P.1812-8, Table 1.", required=True, minimum=30e6, maximum=6e9,
        advisory=("minimum", "maximum"), limits_note="The loader does not check these limits. The terrain model still runs outside them and marks the result as out of range; zero or less stops the run."),
    _tx("eirp_dbm", "Radiated power (EIRP)", "The transmitter's power plus its antenna gain, as if it radiated equally in every direction. Raising it by 10 dB raises every received level by 10 dB.",
        "number", "user", "Yours to set. The examples' -20 dBm is a guess. Task w5-1 in uavrt_sim matched the two Cumbria tags with -31.5 and -22.8 dBm, values that also absorb every loss not modeled.", required=True),
    _tx("polarization", "Polarization", "The direction the transmitter's electric field points, used for the reflection from the ground. Use horizontal for a transmitter lying on the ground.",
        "choice", "user", "Yours to set, from how the transmitter lies. One label for all directions is a simplification (contract section 9, gap 5).",
        group="Polarization", default="vertical", choices=("vertical", "horizontal")),
    _tx("polarization_loss_max_db", "Polarization mismatch loss", "The loss because the transmitter's and receiver's antennas point in different directions. The whole amount is subtracted everywhere.",
        "number", "unknown", "Never measured. The example files use 10 dB, a guess. It cannot be told apart from the transmitter's power in field data.",
        group="Polarization", default=0.0, minimum=0, advisory=("minimum",), limits_note=_NOT_CHECKED + " A negative value would add signal."),
    _tx("cover.canopy_height_m", "Height of the vegetation", "Height of the top of the vegetation above the ground at the transmitter.",
        "number", "user", "Yours to set, from the site. Give a transmitter cover only where a measurement there supports it: at Cumbria no cover improved the fit (task w2-6 in uavrt_sim).",
        group="Cover over the transmitter", required=True, minimum=0),
    _tx("cover.extent_m", "Reach of the vegetation", "How far the vegetation extends from the transmitter horizontally. A bush is a few meters.",
        "number", "user", "Yours to set, from the site.", group="Cover over the transmitter", minimum=0, default_note="no limit, as in a wide forest"),
    _tx("cover.specific_attenuation_db_per_m", "Loss per meter of vegetation", "How much signal each meter of vegetation takes away, for short paths.",
        "number", "standard", "ITU-R P.833-10, Table 1: the entry for 105.9 MHz, horizontal polarization, the only one near these frequencies. Used as is, it made the Cumbria fit worse (task w2-6 in uavrt_sim).",
        group="Cover over the transmitter", default=0.04, minimum=0),
    _tx("cover.max_attenuation_db", "Largest vegetation loss", "The most the vegetation can take away, however long the path through it.",
        "number", "standard", "ITU-R P.833-10, equation (2), the fit for parks in St. Petersburg. Used as is, it made the Cumbria fit worse (task w2-6 in uavrt_sim).",
        group="Cover over the transmitter", minimum=0, default_note="1.37 f^0.42 dB, f in MHz: about 11 dB at 150 MHz"),
    _tx("clutter.clutter_class", "Clutter type (unused)", "The kind of ground cover at the transmitter. No model reads it; describe vegetation with the cover settings.",
        "choice", "user", "Yours to set, but it changes nothing (contract section 6, rule 9).", group="Cover over the transmitter", required=True,
        choices=CLUTTER_CLASSES, has_effect=False),
    _tx("clutter.height_m", "Clutter height (unused)", "The height of the ground cover at the transmitter. No model reads it; describe vegetation with the cover settings.",
        "number", "user", "Yours to set, but it changes nothing (contract section 6, rule 9).", group="Cover over the transmitter", required=True,
        minimum=0, advisory=("minimum",), limits_note=_NOT_CHECKED, has_effect=False),
    # --- receiver ---------------------------------------------------------------------------------
    Parameter("scenario", "receiver.type", "Receiver and antenna", "Receiver name", "A label for the receiver, such as airspy_mini. It is kept for the record and changes no result.",
              "text", "user", _YOURS, required=True, has_effect=False),
    Parameter("scenario", "receiver.noise_floor_dbm_per_hz", "Receiver and antenna", "Noise floor", "The receiver's background noise in each hertz of bandwidth. It sets how far the signal stands above the noise, not the received power.",
              "number", "user", "Yours to set, from a measurement of your receiver where it will be used.", required=True, suggested=-158.0,
              suggested_source="Measured, not fitted: the median over 3,247 pulses heard by an Airspy Mini at Graythwaite, Cumbria, was -158.3 dBm/Hz. Single flights had medians from -161.2 to -157.0 (task w5-1 in uavrt_sim)."),
    Parameter("scenario", "receiver.cable_loss_db", "Receiver and antenna", "Cable loss", "The loss in the cable between the antenna and the receiver.",
              "number", "user", "Yours to set, from the cable's data sheet or a measurement. The examples' 1 dB for 4.6 m of RG-316 is a guess.", default=0.0,
              minimum=0, advisory=("minimum",), limits_note=_NOT_CHECKED + " A negative value would add signal."),
    Parameter("scenario", "receiver.antenna.pattern", "Receiver and antenna", "Antenna pattern", "How strongly the antenna receives from each direction: one of three ideal antennas, or a file with a measured or computed pattern. An ideal dipole hanging straight down hears nothing directly below it.",
              "choice", "chosen", "Chosen 2026-12-06 for the hanging whip, which with its cable acts roughly as a half-wave dipole. The formulas are textbook ones (Balanis, Antenna Theory, 4th edition).",
              required=True, choices=PATTERN_NAMES, accepts_file=True, advisory=("choices",),
              limits_note="The loader takes any other value as the path of a pattern file, from the scenario file's folder, so a misspelled name fails only when the run starts.",
              suggested="half_wave_dipole", suggested_source="The project's choice for a whip hanging on its cable; not yet replaced by a measured or computed pattern."),
    Parameter("scenario", "receiver.antenna.mount", "Receiver and antenna", "Antenna mount", "Whether the antenna hangs and stays vertical, or is fixed to the platform and tilts with it.",
              "choice", "user", "Yours to set, from how the antenna is attached.", required=True, choices=("hanging", "body_fixed")),
    Parameter("scenario", "receiver.antenna.height_below_platform_m", "Receiver and antenna", "Antenna distance below the platform", "How far the antenna is below the position the platform reports.",
              "number", "user", "Yours to set, by measuring. The examples use 4.6 m, 15 ft of cable.", default=0.0, minimum=0, advisory=("minimum",),
              limits_note=_NOT_CHECKED + " A negative value puts the antenna above the platform."),
    # --- propagation ------------------------------------------------------------------------------
    Parameter("scenario", "propagation.elevation", "Propagation", "Elevation data to use", "Which of the site's elevation datasets to use, best first. Each point takes its height from the first one that covers it.",
              "list", "user", "Yours to set, for example to compare lidar against global data.", default_note="the site's default elevation order"),
    Parameter("scenario", "propagation.terrain_model", "Propagation", "Far model", "The model used at long range, where hills matter.",
              "choice", "standard", "ITU-R P.1812-8 (p1812), which reproduces the ITU's 63 published examples (task w1-3 in uavrt_sim). The other name, itm, is accepted by the loader, but that model is not built and the run stops.",
              default="p1812", choices=TERRAIN_MODELS),
    Parameter("scenario", "propagation.blend_start_m", "Propagation", "Blend start", "Ground distance at which the far model starts to count. Closer in, only the near model (the direct ray and its ground reflection) is used.",
              "number", "chosen", _BLEND_SOURCE, default=250.0, minimum=0, limits_note="Must be less than the blend end."),
    Parameter("scenario", "propagation.blend_end_m", "Propagation", "Blend end", "Ground distance beyond which only the far model is used. Between start and end the two are mixed gradually.",
              "number", "chosen", _BLEND_SOURCE, default=500.0, minimum=0, minimum_exclusive=True, limits_note="Must be more than the blend start."),
    Parameter("scenario", "propagation.location_pct", "Propagation", "Share of locations", "The far model gives the loss not exceeded at this share of places. Leave it at 50, the median: the shadowing settings already cover variation between places.",
              "number", "chosen", "Fixed at the median by the project so that variation is not counted twice (contract section 5). The limits are those of ITU-R P.1812-8, Table 1.",
              default=50.0, minimum=1, maximum=99, advisory=("minimum", "maximum"),
              limits_note="The loader does not check these limits. The far model marks results outside them as out of range, and stops at 0 or 100."),
    Parameter("scenario", "propagation.time_pct", "Propagation", "Share of time", "The far model gives the loss not exceeded for this share of the time, as the weather changes. 50 is the median.",
              "number", "chosen", "The project uses the median. The limits are those of ITU-R P.1812-8, Table 1.", default=50.0, minimum=1, maximum=50,
              advisory=("minimum", "maximum"), limits_note="The loader does not check these limits; the far model stops with an error outside them."),
    Parameter("scenario", "propagation.path_clutter", "Propagation", "Clutter on the path", "Whether the far model adds the site's vegetation or building height along the whole path.",
              "switch", "chosen", "Off since 2026-12-07: with a 15 m forest layer, the far model predicted 20 to 40 dB too little signal at Graythwaite (contract section 6, rule 3).", default=False),
    # --- fading and shadowing ---------------------------------------------------------------------
    Parameter("scenario", "fading.enabled", "Fading and shadowing", "Fading and shadowing on", "Adds random variation with position to the median signal. Off, only the median is computed.",
              "switch", "chosen", "Off by default, so results are the median unless asked otherwise (contract section 13).", default=False),
    Parameter("scenario", "fading.k_factor_db", "Fading and shadowing", "Steady to scattered ratio (K-factor)", "How much stronger the direct signal is than the scattered copies that arrive with it. A lower value gives deeper and more frequent fades over a meter or two.",
              "number", "fitted", _W41, required=True, special_values=(("-.inf", "no direct signal, only scattered copies (Rayleigh fading)"), (".inf", "no scattered copies, so no fast fading")),
              suggested=0.0, suggested_range=(-3.0, 2.0), suggested_source="Task w4-1's best fit and 95% range."),
    Parameter("scenario", "fading.shadowing_sigma_db", "Fading and shadowing", "Shadowing strength", "Typical size (standard deviation) of the slow variation that terrain and vegetation cause over tens of meters.",
              "number", "fitted", _W41, required=True, minimum=0, suggested=3.6, suggested_range=(2.9, 4.4), suggested_source="Task w4-1's best fit and 95% range."),
    Parameter("scenario", "fading.shadowing_corr_distance_m", "Fading and shadowing", "Shadowing distance", "How far the platform moves before the slow variation has mostly changed. A larger value gives wider strong and weak areas.",
              "number", "fitted", _W41 + " This is the least certain of the three values.", required=True, minimum=0, minimum_exclusive=True,
              suggested=80.0, suggested_range=(28.0, 160.0), suggested_source="Task w4-1's best fit and 95% range."),
    Parameter("scenario", "fading.fast_fading_waves", "Fading and shadowing", "Waves in the fast fading", "How many scattered copies are added up to make the fast fading. More is closer to the theory and slower.",
              "integer", "chosen", "Chosen 2026-12-16 (contract section 13): a numerical setting, not a physical one.", default=64, minimum=1),
    Parameter("scenario", "fading.shadowing_waves", "Fading and shadowing", "Waves in the shadowing", "How many waves are added up to make the shadowing. More is closer to the theory and slower.",
              "integer", "chosen", "Chosen 2026-12-16 (contract section 13): 200 waves matched the intended correlation within 0.017 when averaged over 4,000 seeds.", default=200, minimum=1),
    # --- transmitter pattern, whole scenario ------------------------------------------------------
    Parameter("scenario", "transmitter_pattern.enabled", "Transmitter pattern", "Transmitter pattern on", "Makes each transmitter stronger in some compass directions than others. This is the one switch for all transmitters.",
              "switch", "chosen", "Off by default, so results are the median unless asked otherwise (contract section 15).", default=False),
    Parameter("scenario", "transmitter_pattern.peak_to_peak_db", "Transmitter pattern", "Strongest to weakest", "The difference in signal between a transmitter's strongest and weakest compass directions.",
              "number", "unknown", "Not fitted. The only evidence is one transmitter, Cumbria tag B, about 10 dB at steep angles (contract section 15); tag A showed nothing that could be fitted.",
              minimum=0, required_when="a transmitter's pattern is on and it has neither its own value nor a measured pattern",
              suggested=10.0, suggested_source="Cumbria tag B, one transmitter at steep angles. A value to try, not a fit."),
    Parameter("scenario", "transmitter_pattern.harmonics", "Transmitter pattern", "Detail of the pattern", "How finely the pattern can vary around the compass: 1 gives one strong and one weak side, 4 gives up to four of each.",
              "integer", "chosen", "Chosen 2026-12-21 (contract section 15). A radiator about a meter in size supports two to four at these frequencies (Harrington 1960).", default=2, minimum=1, maximum=4),
    Parameter("scenario", "transmitter_pattern.elevation_low_deg", "Transmitter pattern", "Bottom of the elevation band", "Lowest angle above the horizon, seen from the transmitter, at which the pattern has its full effect.",
              "number", "chosen", _BAND_SOURCE, default=0.0, minimum=-90, maximum=90, minimum_exclusive=True, maximum_exclusive=True, limits_note=_BAND_NOTE),
    Parameter("scenario", "transmitter_pattern.elevation_high_deg", "Transmitter pattern", "Top of the elevation band", "Highest angle above the horizon, seen from the transmitter, at which the pattern has its full effect.",
              "number", "chosen", _BAND_SOURCE, default=80.0, minimum=-90, maximum=90, minimum_exclusive=True, maximum_exclusive=True, limits_note=_BAND_NOTE),
    Parameter("scenario", "transmitter_pattern.taper_deg", "Transmitter pattern", "Fade-out outside the band", "Over how many degrees the pattern fades to nothing above and below the band. It must be gone straight overhead, where compass direction has no meaning.",
              "number", "chosen", "Chosen 2026-12-21 (contract section 15), not fitted.", default=10.0, minimum=0, maximum=90, minimum_exclusive=True, limits_note=_BAND_NOTE),
    # --- transmitter pattern, one transmitter -----------------------------------------------------
    _tx("pattern.enabled", "Pattern on, this transmitter", "Turns the pattern off for this transmitter alone. It cannot turn it on while the scenario's switch is off.",
        "switch", "chosen", "On by default, so the scenario's switch covers every transmitter (contract section 15).", group="Transmitter pattern", default=True),
    _own_pattern("peak_to_peak_db", "Strongest to weakest", "The difference in signal between the strongest and weakest compass directions.", "number", "unknown",
                 "Not fitted. The only evidence is Cumbria tag B, about 10 dB at steep angles (contract section 15).", minimum=0,
                 required_when="this transmitter's pattern is on and there is neither a value for the whole scenario nor a measured pattern",
                 suggested=10.0, suggested_source="Cumbria tag B, one transmitter at steep angles. A value to try, not a fit."),
    _own_pattern("harmonics", "Detail of the pattern", "How finely the pattern can vary around the compass.", "integer", "chosen",
                 "Chosen 2026-12-21 (contract section 15); a radiator about a meter in size supports two to four (Harrington 1960).", minimum=1, maximum=4),
    _own_pattern("elevation_low_deg", "Bottom of the elevation band", "Lowest angle above the horizon at which the pattern has its full effect.", "number", "chosen",
                 _BAND_SOURCE, minimum=-90, maximum=90, minimum_exclusive=True, maximum_exclusive=True, limits_note=_BAND_NOTE),
    _own_pattern("elevation_high_deg", "Top of the elevation band", "Highest angle above the horizon at which the pattern has its full effect.", "number", "chosen",
                 _BAND_SOURCE, minimum=-90, maximum=90, minimum_exclusive=True, maximum_exclusive=True, limits_note=_BAND_NOTE),
    _own_pattern("taper_deg", "Fade-out outside the band", "Over how many degrees the pattern fades to nothing above and below the band.", "number", "chosen",
                 "Chosen 2026-12-21 (contract section 15), not fitted.", minimum=0, maximum=90, minimum_exclusive=True, limits_note=_BAND_NOTE),
    _tx("pattern.measured[].order", "Measured pattern: cycles per turn", "How many times this part of the measured pattern rises and falls in one turn around the compass. Each number may be used once.",
        "integer", "user", "Yours to set, from a measurement of this transmitter.", group="Transmitter pattern", required=True, minimum=1, maximum=4),
    _tx("pattern.measured[].amplitude_db", "Measured pattern: size", "How far this part rises above and falls below the average; strongest to weakest is twice this.",
        "number", "user", "Yours to set, from a measurement of this transmitter.", group="Transmitter pattern", required=True, minimum=0),
    _tx("pattern.measured[].strongest_azimuth_deg", "Measured pattern: strongest direction", "A compass direction, clockwise from true north, in which this part is strongest.",
        "number", "user", "Yours to set, from a measurement of this transmitter.", group="Transmitter pattern", required=True, minimum=0, maximum=360,
        advisory=("minimum", "maximum"), limits_note="Any finite angle is accepted; angles a full turn apart mean the same direction."),
    # --- site file --------------------------------------------------------------------------------
    Parameter("site", "name", "Site and terrain", "Site name", "A short name for the site. Its large files are kept in a folder of this name in the shared data folder, so renaming the site loses track of them.",
              "text", "user", _YOURS, required=True),
    Parameter("site", "reference.lat_deg", "Site and terrain", "Reference latitude", "Latitude (WGS84) of the site's reference point, from which map distances are measured. Moving it also changes the random fading.",
              "number", "user", _YOURS, required=True, minimum=-90, maximum=90, advisory=("minimum", "maximum"), limits_note=_NOT_CHECKED),
    Parameter("site", "reference.lon_deg", "Site and terrain", "Reference longitude", "Longitude (WGS84) of the site's reference point, from which map distances are measured. Moving it also changes the random fading.",
              "number", "user", _YOURS, required=True, minimum=-180, maximum=180, advisory=("minimum", "maximum"), limits_note=_NOT_CHECKED),
    Parameter("site", "bounds.south_deg", "Site and terrain", "South edge", "Latitude of the site's southern edge.",
              "number", "user", _YOURS, required=True, minimum=-90, maximum=90, advisory=("minimum", "maximum"), limits_note=_NOT_CHECKED + " It does check that south is below north."),
    Parameter("site", "bounds.north_deg", "Site and terrain", "North edge", "Latitude of the site's northern edge.",
              "number", "user", _YOURS, required=True, minimum=-90, maximum=90, advisory=("minimum", "maximum"), limits_note=_NOT_CHECKED + " It does check that north is above south."),
    Parameter("site", "bounds.west_deg", "Site and terrain", "West edge", "Longitude of the site's western edge.",
              "number", "user", _YOURS, required=True, minimum=-180, maximum=180, advisory=("minimum", "maximum"), limits_note=_NOT_CHECKED + " It does check that west is below east."),
    Parameter("site", "bounds.east_deg", "Site and terrain", "East edge", "Longitude of the site's eastern edge.",
              "number", "user", _YOURS, required=True, minimum=-180, maximum=180, advisory=("minimum", "maximum"), limits_note=_NOT_CHECKED + " It does check that east is above west."),
    Parameter("site", "elevation_sources[].name", "Elevation data", "Dataset name", "A short name for this elevation dataset, different from the site's others. Scenarios pick datasets by this name.",
              "text", "user", _YOURS, required=True),
    Parameter("site", "elevation_sources[].type", "Elevation data", "Dataset type", "Where the data comes from: the global Copernicus 30 m model, downloaded when needed, or files you supply.",
              "choice", "user", _YOURS, required=True, choices=ELEVATION_TYPES),
    Parameter("site", "elevation_sources[].path", "Elevation data", "Dataset files", "The elevation file, or a pattern such as lidar/*.tif for many. A relative path starts from the site's folder in the shared data folder.",
              "file path", "user", _YOURS, required_when="the dataset type is file (and not allowed otherwise)"),
    Parameter("site", "elevation_sources[].vertical_datum", "Elevation data", "Height reference", "The zero level the dataset's heights are measured from. Heights are converted to one common reference (EGM2008).",
              "choice", "user", "Yours to set, from the dataset's documentation; Copernicus GLO-30 is egm2008.", required=True, choices=VERTICAL_DATUMS),
    Parameter("site", "elevation_sources[].surface", "Elevation data", "Surface or bare earth", "Whether the heights include trees and buildings (surface) or only the ground (bare_earth). A surface model puts a transmitter in a forest on top of the trees.",
              "choice", "user", "Yours to set, from the dataset's documentation; Copernicus GLO-30 is a surface model.", required=True, choices=SURFACE_KINDS),
    Parameter("site", "default_elevation", "Elevation data", "Default elevation order", "The datasets to use, best first, when a scenario does not choose.",
              "list", "user", "Yours to set. The project's practice is bare-earth lidar first and global data to fill the gaps (contract section 9, gap 4).", required=True),
    Parameter("site", "ground_type", "Ground and air", "Ground type", "The kind of ground, which sets how strongly it reflects the signal.",
              "choice", "standard", "The electrical constants for each type come from ITU-R P.527-6. Which type fits your site is yours to say; it is a guess at every site in this repository.",
              required_when="the ground constants are not given (give one or the other, not both)", choices=GROUND_TYPES, advisory=("choices",),
              limits_note="The loader does not check the name; an unknown one stops the run."),
    Parameter("site", "ground.relative_permittivity", "Ground and air", "Ground permittivity", "How strongly the ground responds to an electric field compared with empty space. Wetter ground has a higher value.",
              "number", "user", "Yours to set, from a measurement; otherwise use a ground type.", required=True, minimum=1, advisory=("minimum",),
              limits_note="The loader does not check this limit; the near model stops with an error below it."),
    Parameter("site", "ground.conductivity_s_per_m", "Ground and air", "Ground conductivity", "How well the ground conducts electricity. Wetter and saltier ground has a higher value.",
              "number", "user", "Yours to set, from a measurement; otherwise use a ground type.", required=True, minimum=0, advisory=("minimum",),
              limits_note="The loader does not check this limit; the near model stops with an error below it."),
    Parameter("site", "refractivity.lapse_n_units_per_km", "Ground and air", "Refractivity change with height", "How fast the air's bending of radio waves weakens with height, over the lowest kilometer.",
              "number", "standard", "The ITU-R P.1812-8 map value at the site (called dN there), to be looked up per site.", required=True, minimum=24.5, maximum=79.9,
              default_note="with no refractivity section, the ITU's global reference, about 40.1", advisory=("minimum", "maximum"), limits_note=_REFRACTIVITY_NOTE),
    Parameter("site", "refractivity.sea_level_n_units", "Ground and air", "Refractivity at sea level", "How strongly the air bends radio waves at sea level.",
              "number", "standard", "The ITU-R P.1812-8 map value at the site (called N0 there), to be looked up per site.", required=True, minimum=294.2, maximum=389.2,
              default_note="with no refractivity section, the ITU's global reference, 315", advisory=("minimum", "maximum"), limits_note=_REFRACTIVITY_NOTE),
    Parameter("site", "clutter.clutter_class", "Clutter on the path", "Clutter type", "The site's typical ground cover. It is a label only: the far model uses the height beside it, which must be given.",
              "choice", "user", "Yours to set, from the site.", required=True, choices=CLUTTER_CLASSES, has_effect=False),
    Parameter("site", "clutter.height_m", "Clutter on the path", "Clutter height", "The typical height of the vegetation or buildings along paths at the site.",
              "number", "user", "Yours to set, from the site. ITU-R P.1812-8, Table 2, suggests 15 m for forest and 10 m for suburbs; the heights in this repository's site files are guesses.", required=True,
              minimum=0, advisory=("minimum",), limits_note="The loader does not check this limit; with path clutter on, the far model stops with an error below it."),
    Parameter("site", "imagery_sources[].name", "Background pictures", "Picture name", "A short name for this picture source, different from the site's others. The names hillshade and none are taken by the viewer.",
              "text", "user", _YOURS, required=True, has_effect=False),
    Parameter("site", "imagery_sources[].type", "Background pictures", "Picture type", "Map tiles downloaded from a server, or a picture file you supply.",
              "choice", "user", _YOURS, required=True, choices=IMAGERY_TYPES, has_effect=False),
    Parameter("site", "imagery_sources[].license", "Background pictures", "License", "The license the pictures come under. Use only pictures whose license allows keeping copies offline.",
              "text", "user", "Yours to set, from the provider's terms.", required=True, has_effect=False),
    Parameter("site", "imagery_sources[].attribution", "Background pictures", "Credit line", "The credit the provider asks for, shown on every page that uses the pictures.",
              "text", "user", "Yours to set, from the provider's terms.", required=True, has_effect=False),
    Parameter("site", "imagery_sources[].url", "Background pictures", "Tile address", "The web address of the map tiles, with {z}, {x} and {y} where the tile numbers go, and {api_key} if the server needs a key.",
              "text", "user", "Yours to set, from the provider's documentation.", required_when="the picture type is xyz_tiles (and not allowed otherwise)", has_effect=False),
    Parameter("site", "imagery_sources[].max_zoom", "Background pictures", "Finest zoom level", "The most detailed zoom level to download. Each level up has four times as many tiles.",
              "integer", "user", "Yours to set, from the provider's documentation.", required_when="the picture type is xyz_tiles (and not allowed otherwise)", minimum=0, maximum=24, has_effect=False),
    Parameter("site", "imagery_sources[].api_key_env", "Background pictures", "Name of the key's environment variable", "The name of the environment variable that holds the server's access key. Never put the key itself in the file.",
              "text", "user", _YOURS, required_when="the tile address contains {api_key} (and not allowed otherwise)", has_effect=False),
    Parameter("site", "imagery_sources[].path", "Background pictures", "Picture file", "The picture, a GeoTIFF with map coordinates, or a pattern such as photos/*.tif. A relative path starts from the site's folder in the shared data folder.",
              "file path", "user", _YOURS, required_when="the picture type is file (and not allowed otherwise)", has_effect=False),
)


def parameter(path: str, file: str = "scenario") -> Parameter:
    """The entry for one setting. Raises KeyError when the list has none."""
    for p in PARAMETERS:
        if (p.file, p.path) == (file, path):
            return p
    raise KeyError(f"no setting {path!r} in the {file} file")


def section(path: str, file: str = "scenario") -> Section:
    """The entry for one section. Raises KeyError when the list has none."""
    for s in SECTIONS:
        if (s.file, s.path) == (file, path):
            return s
    raise KeyError(f"no section {path!r} in the {file} file")


def as_dict() -> dict:
    """The whole list as plain JSON values: groups, sources, sections and parameters."""
    return {
        "groups": list(GROUPS),
        "sources": dict(SOURCES),
        "sections": [{**{f.name: getattr(s, f.name) for f in fields(s)}, "repeats": s.repeats} for s in SECTIONS],
        "parameters": [p.as_dict() for p in PARAMETERS],
    }


def _text(v: Any) -> str:
    """A value as YAML would show it."""
    if isinstance(v, bool):
        return "true" if v else "false"
    return f"{v:g}" if isinstance(v, float) else str(v)


def _start_value(p: Parameter) -> str:
    """The table's "Default or suggested value" cell."""
    if p.default is not None:
        return _text(p.default)
    parts = []
    if p.required:
        parts.append("required")
    elif p.required_when:
        parts.append(f"required when {p.required_when}")
    if p.default_note:
        parts.append(p.default_note if p.required else f"if left out: {p.default_note}")
    if p.suggested is not None:
        r = p.suggested_range
        parts.append(f"suggested {_text(p.suggested)}" + (f" (95% range {_text(r[0])} to {_text(r[1])})" if r else ""))
    return "; ".join(parts) or "none"


def markdown() -> str:
    """The list as Markdown, one table per group."""
    lines = ["Every setting a scenario or site file can hold. \"The contract\" is rf_prop's `docs/INTERFACES.md`. "
             "`[]` stands for each item of a list. A required setting is required only when its section is present and on.", ""]
    for group in GROUPS:
        members = [p for p in PARAMETERS if p.group == group]
        lines += [f"## {group} ({members[0].file} file)", "",
                  "| Setting | Meaning | Unit | Default or suggested value | Source |", "|---|---|---|---|---|"]
        for p in members:
            cells = (f"`{p.path}`", p.label, p.unit, _start_value(p), f"{p.source}: {p.source_detail}")
            lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None, *, prog: str = "rf-prop") -> int:
    """The `params` subcommand; argv includes the subcommand's name, as rf_prop/cli.py passes it."""
    parser = argparse.ArgumentParser(prog=f"{prog} params", description="Print every scenario and site setting, with its unit, default and where its value comes from.")
    parser.add_argument("--json", action="store_true", help="print the whole list as JSON, with descriptions, limits and sections")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv)[1:])
    print(json.dumps(as_dict(), indent=2, allow_nan=False) if args.json else markdown())
    return 0
