# Dataset schema (proposed, not yet implemented)

## Mandatory run metadata

Every simulator run should carry:

- `run_id` — unique ID for the whole simulation run.
- `simulator_name`, `simulator_version` — source of traces.
- `seed` — simulation random seed.
- `topology_id` — network arrangement.
- `parameters` — serializable simulator and protocol settings, including delay and memory settings.
- `time_bin_start` / `time_bin_end` — exact bin boundaries and units.

## Candidate observed columns

Request arrivals, queue length, stored/occupied memories, currently available entangled pairs, memory ages, and successful/failed heralded attempts — **only** if the simulator can expose them consistently and they are known by forecast origin.

## Candidate targets

Future queue length, occupied memory fraction, number of newly completed end-to-end pairs, request completion by horizon, and conditional fidelity where defined.

**TODO:** Finalize column names, time units, null conventions, and completion definitions *after inspecting real SeQUeNCe output.* Do not fabricate missing fields. Preserve raw traces separately from processed data.
