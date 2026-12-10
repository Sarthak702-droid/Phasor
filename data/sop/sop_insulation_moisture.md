---
doc_id: SOP-INS-05
title: Moisture Ingress, Breather, Insulation Resistance and Earthing
authority: Sample DISCOM SOP based on standard distribution transformer O&M practice
---
## Silica gel breather maintenance
fault_tags: INSULATION_STRESS
kva: 0-2500
safety_lockout: false
spares: 1 kg silica gel (blue/orange indicating); Breather oil-cup seal; Breather glass
Saturated (pink) silica gel lets moist air into the conservator, lowering oil BDV and insulation strength.
steps:
- Inspect the breather; if more than half of the silica gel has changed colour to pink, replace it
- Replace the silica gel with fresh indicating gel and refill the breather oil cup to the marked level
- Check the breather pipe and conservator joint for cracks that admit moisture

## Insulation resistance (IR) test
fault_tags: INSULATION_STRESS
kva: 0-2500
safety_lockout: false
spares: 2.5 kV insulation resistance tester
steps:
- With the transformer isolated and terminals disconnected, measure IR HV-to-earth, LV-to-earth and HV-to-LV with a 2.5 kV tester for one minute
- Record the readings with oil temperature; compare with previous readings for the same transformer
- A large fall in IR compared with earlier values, or a polarisation index below about 1.5, indicates moisture: plan oil filtration and drying

## Earthing system check
fault_tags: INSULATION_STRESS, ALL
kva: 0-2500
safety_lockout: false
spares: GI earthing strip and clamps; Earth resistance tester; Salt-charcoal pit treatment mix
steps:
- Measure earth pit resistance for body earth, neutral earth and lightning arrester earth with an earth tester
- Tighten or replace corroded earth strips and clamps; ensure neutral and body are earthed at separate pits
- Treat dry earth pits with water and approved backfill if resistance exceeds the utility limit
