"""One clock for picture and sound. All times are in seconds from the start."""

FPS = 30
DURATION = 60.0

# (module name, start, end)
SCENES = [
    ("s1_accident", 0.0, 8.0),
    ("s2_skeleton", 8.0, 18.0),
    ("s3_organs", 18.0, 29.0),
    ("s4_brain", 29.0, 40.0),
    ("s5_response", 40.0, 51.0),
    ("s6_final", 51.0, 60.0),
]

# Scene 1 beats
CLOSEUP_START = 3.2   # cut to the face, tyres start to screech
SIDE_START = 4.3      # cut to the side view
IMPACT = 5.0          # bumper contact: music stops here
GLASS_LANDS = 5.95    # second burst of glass
LANDED = 7.4          # body on the road

# Scene 2 beats
FRACTURE = 12.4

# Scene 3 beats
JOLT = 22.6
BLEED = 25.0

# Scene 4 beats
BRAIN_HITS = (31.3, 32.3, 33.5, 34.4)   # front, back, front, back
NEURON_VIEW = 35.0
DISRUPTION = 36.2
NERVE_VIEW = 37.5

# Scene 5 beats
AMBULANCE_STOPS = 41.8
MASK_ON = 44.6
MONITOR_START = 44.0  # first monitor beep
HR_STREET = 118       # beats per minute on screen and in the beeps
HR_ER = 112
DOORS_CLOSE = 48.8
ER_OPEN = 49.3

# Scene 6 beats
FIRST_BEEP = 51.6     # then once a second
FINAL_HIT = 56.4
