---
doc_id: SOP-FUSE-06
title: HT/LT Fuse Operation and Protection Tripping Investigation
authority: Sample DISCOM SOP based on standard distribution transformer O&M practice
---
## DO fuse / HG fuse replacement
fault_tags: FUSE_TRIP
kva: 0-2500
safety_lockout: false
spares: 11 kV DO fuse element set of correct rating; DO fuse carrier; Fuse wire chart for kVA rating
A DO fuse operation always has a cause. Replacing the fuse without finding the cause leads to repeat
operation and eventually transformer failure.
steps:
- Before replacing, inspect the transformer, bushings, LA and LT side for signs of flashover, burnt jumpers or animal contact
- Measure IR of the transformer if the fuse operated without an obvious external cause
- Replace the blown element with a fuse of the rating specified for the transformer kVA; never use oversized or wire-wrapped fuses
- Check DO fuse carrier contacts and the AB switch for pitting and alignment

## Repeated fuse operation escalation
fault_tags: FUSE_TRIP
kva: 0-2500
safety_lockout: false
spares: none
Three or more fuse operations within 30 days indicate a developing internal fault, persistent overload or
an LT-side fault and must be escalated.
steps:
- If the fuse has operated three or more times in 30 days, escalate to the sub-division engineer for internal inspection before re-energising
- Check LT feeder for line-to-line or line-to-earth faults and tree contact along the LT network
- Compare peak loading with the transformer rating and record findings for the risk model feedback
