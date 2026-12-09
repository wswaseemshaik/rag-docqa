# Annotation Guidelines v3

These rules apply to the fire/smoke dataset annotated in CVAT.

## Labels

Three labels: `fire`, `smoke`, `ignore`.

- **fire**: visible flame. Only annotate flames you can clearly identify as combustion. Reflected light or orange-tinted lamps are NOT fire.
- **smoke**: visible plume with movement direction and defined boundary. Steam from a kettle is NOT smoke.
- **ignore**: used to mark ambiguous regions the model should not learn from. Common uses: motion-blurred frames, heavy rain, reflections.

## Bounding Box Rules

1. Tightest box that fully contains the relevant pixels.
2. One box per distinct flame or plume. If two flames touch, use one box.
3. Do not extend the box to cover expected future spread.
4. For smoke, include the plume from base to approximately 80% of its visible extent; above that the boundary is unclear.

## Edge Cases

Candles, lighters, and controlled burners (gas stovetop) should be labeled `fire` only if the confidence check applies to that site. For general-purpose training, prefer `ignore`.

Welding sparks are `ignore` by default.

Sunsets through windows are `ignore`.

## Quality Checks

Each annotator's work is spot-checked at 10% sampling. The QA lead reviews labels against the above rules and issues a disagreement score. A disagreement rate above 5% triggers a re-training session.
