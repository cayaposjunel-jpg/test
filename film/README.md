# What happens if you swallow chewing gum

A 60-second 3D film (1080x1920, 24 fps), built entirely in code and rendered with Blender on GitHub Actions.

Push a change to `film/job.json` on the `gum-film` branch to render: `"mode": "smoke"` for a timing check,
`"mode": "full"` for the film. The result is pushed to the `gum-film-out` branch.

The human model is built from the CC0 assets of MakeHuman / MPFB (github.com/makehumancommunity/mpfb2).
The sound track is synthesized by `audio.py`.
