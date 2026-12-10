---
doc_id: SOP-THERM-04
title: Overloading, Overheating and Phase Unbalance Management
authority: Sample DISCOM SOP based on IEEE C57.91 transformer loading guidance
---
## Thermal limits and overload assessment
fault_tags: THERMAL_OVERLOAD
kva: 0-2500
safety_lockout: false
spares: Clamp-on tester; Infrared thermometer
IEEE C57.91 relates insulation ageing to winding hot-spot temperature; ageing doubles roughly for every
6-7 C above 110 C. Normal life-expectancy loading keeps hot-spot near 110-120 C; sustained operation above
130 C consumes insulation life rapidly. Repeated evening-peak overload is the main driver of failures.
steps:
- Measure R, Y, B and neutral currents at evening peak with a clamp-on tester and compute loading as a percentage of rated kVA
- Measure top-oil and tank-surface temperature with an infrared thermometer and compare with the nameplate limit
- If peak loading exceeds 100 percent of rating, raise a load-augmentation proposal (additional DT or higher kVA) in the work order
- Check radiator fins for blockage, paint peeling or damage that reduces cooling, and clean them
- Verify the LT MCCB trip setting matches the transformer rating; never bypass or up-rate protection to stop tripping

## Phase unbalance correction
fault_tags: THERMAL_OVERLOAD
kva: 0-2500
safety_lockout: false
spares: 4-core LT piercing connectors; Service cable; PG clamps
Current unbalance between phases overheats the heavily loaded winding and the neutral; an unbalance
index above about 0.2 (max minus min over mean) needs correction.
steps:
- Identify single-phase service connections on the heaviest phase from the LT distribution board and pole tapping
- Shift selected consumer connections from the heaviest phase to the lightest phase until currents are within about 10 percent
- Inspect the neutral connection at the transformer and at the LT board; replace burnt or loose neutral lugs
- Record before and after phase currents in the work order

## Neutral and LT terminal overheating
fault_tags: THERMAL_OVERLOAD
kva: 0-2500
safety_lockout: false
spares: Heavy-duty neutral lug; Copper flexible earthing braid; Al/Cu cable lugs
steps:
- Inspect LT and neutral bushing terminals for burnt lugs, melted insulation or discolouration
- Replace burnt lugs, re-crimp cables with the correct die size and tighten connections
- Verify neutral-to-earth continuity at the transformer neutral earth pit
