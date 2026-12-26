# What happens to your body when you get hit by a car?

A 60 second, 9:16 (1080x1920, 30 fps) pixel-art explainer, drawn and scored entirely in code.
Every frame is painted at 360x640 and scaled up 3x, and every sound is synthesised. No AI video,
stock footage or samples.

| Time | Scene | File |
|------|-------|------|
| 0-8 s | The crossing and the impact | `scenes/s1_accident.py` |
| 8-18 s | Skeleton and bones | `scenes/s2_skeleton.py` |
| 18-29 s | Muscles, organs, internal bleeding | `scenes/s3_organs.py` |
| 29-40 s | Brain, neurons, nervous system | `scenes/s4_brain.py` |
| 40-51 s | Emergency response and hospital | `scenes/s5_response.py` |
| 51-60 s | Final message | `scenes/s6_final.py` |

`timeline.py` holds the timings that picture and sound share. `audio.py` is the sound track and
`engine/` the drawing code.

## Run it

Needs Python 3.13 and ffmpeg.

```sh
cd car-impact
pip install -r requirements.txt
python render.py still 0 12.7 31.4   # quick preview frames in out/
python render.py all                 # out/car_impact.mp4, a few minutes
```

On GitHub, the "Render car-impact video" workflow renders it on every pull request that touches
these files (download it from the run's artifacts). After a merge to `main`, or a manual run
from `main`, it also publishes the video as a release. Runs on other branches only upload the artifact.

## Content notes

This is general education, not medical advice. It shows no gore, and the pedestrian is crossing
with the walk signal. Real injuries depend on speed, vehicle shape, age and much else.

Background reading:

- [Pedestrian injury patterns (PMC7975992)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7975992)
- [Bumper, hood and leg injuries (NHTSA ESV paper)](https://www-nrd.nhtsa.dot.gov/pdf/esv/esv17/Proceed/00025.pdf)
- [Head injury after an accident (UF Health)](https://central-florida-er.ufhealth.org/about/blog/head-injury-after-an-accident-and-when-to-seek-care/)
