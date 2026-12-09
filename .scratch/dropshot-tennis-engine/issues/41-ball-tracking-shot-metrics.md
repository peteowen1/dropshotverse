# 41 — Ball-tracking shot metrics (speed, spin, net clearance, depth): who has them, can we get them?

Type: research
Status: resolved (desk research; one local check left for Pete, below)

Raised by Pete 2026-11-29 (issue #42) after "Anatomy of a forehand" by @mattracquet
(ATP top-10 average rally forehand: contact point, speed, spin, net clearance, depth;
credited "TDI, TennisViz & Courtside Advantage").

## Answer

**No source found gives per-shot speed, spin, net clearance, depth or contact point on a
public, self-service or open-licence basis. Park as licensed-data-only; do not build.**
The desk research was done in an inthegame-blog session; sources are linked in issue #42.
Nothing here was re-fetched overnight (web access was not part of that run).

| Source | Public? | Shot metrics? |
|---|---|---|
| TDI (ATP + ATP Media JV; Hawk-Eye/FlightScope tracking) | No, commercial licence | Yes, not accessible |
| TennisViz (Ellipse Data; analytics engine on TDI data) | No, B2B | Yes, not accessible |
| Courtside Advantage (TennisViz platform on TDI data) | No, access granted to individual analysts | Yes, not accessible |
| ATP/Infosys Insights, Beyond The Numbers | Editorial articles only | Quoted in prose, no bulk data |
| Hawk-Eye Innovations | No API; bespoke partner feeds | Yes, not accessible |
| Match Charting Project | Open | **No** speed/spin/clearance/contact fields; hand-charted |
| courtspeed.com (@mattracquet) | Open sheet | Court pace only, not shot level |
| Slam match centres (IBM / Infosys) | UI only, no documented API | See "What we already hold" |

Courtside Advantage = TennisViz front end on TDI data (Gill Gross quote); that the
mattracquet chart came from analyst access to it is an inference, not confirmed.

## What we already hold (repo evidence, not in the issue)

- Ticket 16: the US Open IBM `history` feed has 57 fields per point, including the
  Hawk-Eye-derived `ServeWidth`, `ServeDepth`, `ReturnDepth`, `KickHeight`,
  `P1DistanceRun`/`P2DistanceRun`, plus `Speed_MPH` (serve speed) and `RallyCount`.
  All the Hawk-Eye ones were empty in the doubles sample; **singles never checked**.
- Even if they populate, they are **serve/return-only**: nothing for groundstroke
  speed, spin, net clearance or contact point, which is what the chart shows.
- `capture_usopen.py` keeps raw tapes verbatim; `build_point_table.py` `KEEP` drops
  these columns, so only the raw tapes can answer it.
- Map (out of scope): live shot-by-shot data "verified unobtainable outside a
  broadcast/tour deal"; ticket 15 covered Hawk-Eye academic access (one-off grants only).

## Left for Pete

1. On the laptop: `python dropshotdata/tune_scratch/check_hawkeye_fields.py usopen 2026`
   (new, read-only; prints fill rate per field for singles vs other). Records the answer
   ticket 16 left open. Singles detection assumes match ids start MS/WS; check against a
   real id. If serve depth/width fill on singles, that is the only shot-level data in reach.
2. Optional: one email to TDI or TennisViz asking what a non-broadcast analytics project needs.
3. Not done, and ToS-sensitive: inspecting the Infosys (RG/AO) client payloads. Ticket 16
   found RG nothing on the IBM path shape and AO a soft 404.

## Not checked

Courtside Advantage's access programme; whether `@Tennis_Insights` posts shot-quality
numbers on a schedule; how mattracquet got the data; any feed terms of use.
