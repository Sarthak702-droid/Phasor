# PHASOR SOP Knowledge Base (sample corpus)

These manuals are **sample standard operating procedures written for the PHASOR demo**, based on
generally accepted distribution-transformer maintenance practice (CEA safety regulations, IEEE C57.91
loading guidance, IS 1866 oil maintenance, typical DISCOM O&M manuals). They are *not* verbatim copies
of any regulation. Replace or extend them with your DISCOM's approved manuals before field use.

Format (parsed by `app/modules/knowledge/sop_store.py`):

```
---
doc_id: <stable id>
title: <document title>
authority: <source / basis>
---
## <Section title>            <- one retrievable chunk
fault_tags: OIL_LEAK, ALL      <- PHASOR taxonomy tags (ALL = applies to every fault)
kva: 0-500                     <- applicable rated-kVA range
safety_lockout: true|false     <- mandatory isolation step, always prepended to checklists
spares: item one; item two
<free text>
steps:
- step one
- step two
```

Re-index after editing: `POST /api/v1/knowledge/sop/ingest` or `python -m app.modules.knowledge.sop_store`.
