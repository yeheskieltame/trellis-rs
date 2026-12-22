# A ranger from text and drawings

Rowan Vale, a mountain ranger, made without any image to 3D model: Codex drew him, Claude described his
shape in text, and Rust tools did the rest on the CPU. `cargo xtask ranger` rebuilds him in about 10 seconds.

| Step | Who | Files |
|---|---|---|
| 1. Draw the character from the front, side and back, and his head up close | Codex (image generation) | `views/` |
| 2. Measure the drawings and model clothes, belt, trousers and boots | Claude with Sculta | `clothes.sculta`, `legs.sculta` |
| 3. Model head, hair and gloves as soft shapes that melt into each other | Claude with `trellis sculpt` | `head.json`, `gloves.json` |
| 4. Project the drawings onto the model: colour, roughness, normal map | `trellis paint` | `paint.json` |
| 5. Skeleton from the shape, skin weights, walk and idle | `trellis rig` (idle: BoneDry) | |
| 6. Film | `trellis film` (Jolteon draws, ffmpeg joins) | |

`ranger.glb` is the version for games and the web: 30,000 triangles, 2K textures, 19 bones, two clips.

```sh
trellis edit out/ranger.glb -o game.glb --faces 30000 --texture-size 2048 --normal-map --smooth-angle 60
trellis rig game.glb -o ranger.glb
```

The full version from `cargo xtask ranger` has 105,000 triangles, a 4K texture for the outfit and a 2K one for the head.

What to know before you copy the recipe: the drawings of the different sides must show the same figure in the same
pose, with parallel lines as in a blueprint. Surfaces no drawing shows (under the arms, inside the collar) get
the usual colour of their material. The shading in the drawings stays in the colour.
