# What happens if your body reaches 42°C?

A 75 second, 9:16 (1080x1920, 30 fps) pixel-art medical documentary, drawn and scored entirely in
code. Every frame is painted at 540x960 and scaled up 2x, and every sound is synthesised. No AI
video, stock footage or samples, and no voices.

| Time | Scene | File | Sound |
|------|-------|------|-------|
| 0-10 s | Desert walk, temperature climbing | `scenes/s1_desert.py` | Hot wind, insects, breathing, heartbeat, crackle |
| 10-22 s | Brain, neurons, confusion | `scenes/s2_brain.py` | Ringing, distorted heartbeat, deep pulses |
| 22-35 s | Heart, blood vessels, skin | `scenes/s3_heart.py` | Racing heart, rushing blood, whooshes |
| 35-50 s | Organs, cells, kidney, muscle | `scenes/s4_organs.py` | Organ rumble, bubbling, impacts |
| 50-65 s | Whole body, emergency cooling | `scenes/s5_emergency.py` | Monitor beeps, pouring water, equipment |
| 65-75 s | Final message | `scenes/s6_final.py` | Heartbeat, rumble, bass hit, silence |

Each scene also has its own music. `timeline.py` holds the timings that picture and sound share,
`audio.py` is the sound track and `engine/` the drawing code.

## Run it

Needs Python 3.13 and ffmpeg.

```sh
cd heatstroke
pip install -r requirements.txt
python render.py still 0 12.7 58   # quick preview frames in out/
python render.py all               # out/heatstroke.mp4, a few minutes
```

On GitHub, the "Render heatstroke video" workflow renders it on every pull request that touches
these files (download it from the run's artifacts). After a merge to `main`, or a manual run from
`main`, it also publishes the video as a release.

## Content notes

General education, not medical advice. Heatstroke is an emergency: call emergency services and
start cooling the person at once. Recovery is not guaranteed. The 42°C timeline is compressed for
the video; real illness varies from person to person, and damage can start below that temperature.

Background reading:

- [Heat-related illnesses (CDC NIOSH)](https://www.cdc.gov/niosh/heat-stress/about/illnesses.html)
- [Management of heatstroke and heat exhaustion (AAFP)](https://www.aafp.org/afp/2011/0601/p1325.html)
- [Heat stroke (MyHealth Alberta)](https://myhealth.alberta.ca/health/Pages/conditions.aspx?hwid=tw3250spec)
