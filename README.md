# emo recognize

simple opencv app for fun (there also mediapipe version but not finished cuz im lazy af)

## setup

1.
```bash
pip install -r requirements.txt
```

## start

```bash
python emotion_detector.py
```

or (idk if its work)

```bash
python emotion_detector_mediapipe.py
```

## instruction

- `q` - exit
- `s` - save screenshot

## structure

```
opencvrofl/
├── emotion_detector.py              # main
├── requirements.txt                 # dependencies
├── images/                          # emo folder
│   ├── neutral.png
│   ├── tongue.png
│   └── hand.png
└── README.md                        # this file
```

## how is it working

1. **face detect**: uses haar cascade for recognize
2. **emo analyze**: based on:
   - **Neutral**: neutral face (def)
   - **Tongue**: opened mouth with tongue (form and gradient analyze)
   - **Hand**: hand near the chin (edge and contrast)
3. **view**: split screen

## requirements

- Python 3.7+
- camera
- OpenCV
- NumPy
- mediapipe (if u want)

## notes

- works in real time
- make sure you have good light
- uses mac camera

have fun