"""Engine v2, minimum version: known behaviours + residual (docs/specs/engine.md, #481).

Expected detections in a look = (known layers + residual) x exposure x p_detect. Known layers are learned from
AIS-labelled boats; the residual starts from one prior that is the same everywhere. Every stage passes on a
likelihood or a probability, never a rank.

Stages: looks -> regions -> layers (joint fit) -> maps + evidence. Each function raises NotImplementedError until
its fill issue lands; its known-answer test in engine/tests/ is xfail(strict) until then.
"""

from core.split import Split


def run(split: Split) -> None:
    """Build engine/looks, engine/regions, engine/maps and engine/evidence for this split. Fill issue: see #481."""
    raise NotImplementedError(
        "engine.run: wire looks -> regions -> layers -> maps, evidence (#481)"
    )
