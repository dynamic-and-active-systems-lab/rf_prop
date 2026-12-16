# Changelog

What changed in each release, and whether any result changed for the same inputs. uavrt_sim's
validation against field data is checked against this code's output, so a changed result is always
listed. Dates are when the change reached `main`.

## Unreleased

- **Fading and shadowing** (2026-12-16, contract section 13): `rf_prop.fading.FadingField`,
  `Link.faded_power`, and the `LinkResult` fields `shadowing_db`, `fading_db` and the property
  `faded_power_dbm`. Off unless a scenario's `fading` section sets `enabled: true`.
  Results changed for the same inputs: none (checked bit for bit on 300 positions, task rp1-1).
  New dependency: `scipy`.
- The example scenario's `fading` section now uses section 13's keys.

## 0.1.0 (2026-12-15)

The split from uavrt_sim: generic names (transmitter, receiver, platform), `scenario_from_dict`, the
command hooks, the contract. The tag `v0.1.0` sits on a commit whose package version still read
`0.1.0.dev0`; any later commit and release reports its true version.
