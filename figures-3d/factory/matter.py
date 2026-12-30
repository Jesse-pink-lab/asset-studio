"""What things are made of. Weight in kg per cubic metre of solid stuff; `rough` 0 mirror, 1 chalk; `grip` friction; `bounce` 0 to 1;
`breaks` the push in newtons per kilogram that shatters it; `sound` the knock it gives; `smooth` how many rounds of grain are taken off the solid.
`tone` the colour (CIELAB) of a small part of it on something made of another stuff: a spindle came out as wood and straw as dark as the floor under it.
`least` how much light it gets at least, because light falls through it."""
MATTER = {
    "oak":     dict(weight=720, rough=0.80, sheen=0.12, smooth=4, grip=0.55, bounce=0.15, sound="wood"),
    "ash":     dict(weight=680, rough=0.72, sheen=0.12, smooth=4, grip=0.50, bounce=0.18, sound="wood"),
    "wicker":  dict(weight=600, rough=0.85, sheen=0.10, smooth=2, grip=0.65, bounce=0.20, sound="soft"),
    "straw":   dict(weight=120, tone=(76, 4, 36), least=.72, rough=0.95, sheen=0.05, smooth=2, grip=0.80, bounce=0.05, sound="soft"),
    "bronze":  dict(weight=8700, rough=0.46, sheen=0.25, metal=0.9, smooth=10, grip=0.35, bounce=0.25, sound="metal"),
    "iron":    dict(weight=7800, tone=(33, 0, 1), rough=0.55, sheen=0.25, metal=0.8, smooth=6, grip=0.40, bounce=0.20, sound="metal"),
    "clay":    dict(weight=1900, rough=0.72, sheen=0.15, smooth=8, grip=0.55, bounce=0.05, breaks=95, sound="crock"),
    "stone":   dict(weight=2500, rough=0.90, sheen=0.10, smooth=3, grip=0.70, bounce=0.05, sound="stone"),
    "leather": dict(weight=950, rough=0.62, sheen=0.22, smooth=8, grip=0.65, bounce=0.08, sound="soft"),
    "wool":    dict(weight=250, rough=0.95, sheen=0.05, smooth=8, grip=0.80, bounce=0.02, sound="soft"),
    "linen":   dict(weight=300, tone=(68, 3, 18), least=.45, rough=0.92, sheen=0.06, smooth=8, grip=0.75, bounce=0.02, sound="soft"),
    "grain":   dict(weight=760, rough=0.92, sheen=0.06, smooth=8, grip=0.80, bounce=0.02, sound="soft"),      # a sack full of it
    "fruit":   dict(weight=820, rough=0.62, sheen=0.20, smooth=4, grip=0.55, bounce=0.12, sound="soft"),
    "hay":     dict(weight=110, rough=0.96, sheen=0.05, smooth=3, grip=0.85, bounce=0.02, sound="soft"),
    "plant":   dict(weight=600, rough=0.75, sheen=0.12, smooth=3, grip=0.60, bounce=0.05, sound="soft"),
    "bread":   dict(weight=350, rough=0.90, sheen=0.10, smooth=6, grip=0.70, bounce=0.05, sound="soft"),
    "meat":    dict(weight=1050, rough=0.60, sheen=0.25, smooth=8, grip=0.60, bounce=0.05, sound="soft"),
    "cheese":  dict(weight=1080, rough=0.70, sheen=0.15, smooth=8, grip=0.60, bounce=0.05, sound="soft"),
    "wax":     dict(weight=950, rough=0.50, sheen=0.15, smooth=8, grip=0.50, bounce=0.05, sound="soft"),
    "bone":    dict(weight=1800, rough=0.55, sheen=0.15, smooth=6, grip=0.45, bounce=0.20, sound="wood"),
    "fur":     dict(weight=1000, rough=0.92, sheen=0.06, smooth=26, grip=0.70, bounce=0.02, sound="soft", relief=(6.0, 2.0)),
    "feather": dict(weight=700, tone=(42, 14, 24), least=.72, rough=0.88, sheen=0.08, smooth=20, grip=0.60, bounce=0.02, sound="soft", relief=(6.0, 2.0)),
}
