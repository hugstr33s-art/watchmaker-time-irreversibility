# Repository map

## Current release

The latest published Watchmaker release is **v9.2.0**. Start with
[`watchmaker_v92_core.py`](watchmaker_v92_core.py) for the engine and
[`Watchmaker_v92_USER_MANUAL.md`](Watchmaker_v92_USER_MANUAL.md) for its API and
usage guidance.

## Where to look

| Path | Role |
| --- | --- |
| `watchmaker_v92_core.py`, `watchmaker_v60_core.py`, `watchmaker_v52_core.py`, `gap_clock_tools.py` | Current engine and its compatibility/support modules |
| `test_my_data.py`, `watchmaker_ai_monitor.py` | User-facing command-line tools |
| `research/` | Domain-specific research prototypes; each subproject has its own README |
| `benchmarks/` | Reproduction scripts and benchmark tracks |
| `legacy/` | Preserved earlier core versions; not the default engine |
| `docs/legacy/` | Historical manuals |
| `figures/` | Figures used by the documentation |

## Version cues

- The top-level `watchmaker_v92_core.py` is the current engine; `watchmaker_v52_core.py`
  and `watchmaker_v60_core.py` remain top-level because current code imports them.
- `legacy/` contains the older v5.3, v7.0, v8.0, and v9.0 cores.
- Research tool versions (for example, Night-Watch v0.3 and Heart-Watch v0.1)
  are independent of the Watchmaker engine version.
